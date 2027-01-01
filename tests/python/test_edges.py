import json
import os
import resource
import subprocess
import sys
import tempfile

import pytest

from cuproof import CauseNode, Suggestion, TriggerEvent
from cuproof.gpu.ablation import apply_weight_mask, evaluate_model_gate, verify_weight_mask
from cuproof.analyzers.host_bubble import detect_gpu_idle_gaps
from cuproof.gpu.calibrate import detect_outliers_mad
from cuproof.core.compiler import compile_predicate
from cuproof.distributed import attribute_nccl_straggler, calibrate_fleet, diff_ranks
from cuproof.integrations.mcp_server import handle_request
from cuproof.gpu.numerical import CheckpointManager, fp32_intervention, trace_backward_taint
from cuproof.analysis.provenance import diff_provenance, parse_xla_hlo
from cuproof.gpu.verify import verify_code_diff, verify_replay
from cuproof.worker import RuleRunner
from helpers import ROOT, cli

NAN, INF = float("nan"), float("inf")


def _rep(times, **kw):
    return {"p50_ns": times[0], "times_ns": times, "has_ref": True, "max_abs_err": 0.0, "has_nan": False, **kw}


@pytest.mark.parametrize("where", ["duration_ns == 5", "duration_ns > -1", "duration_ns > 1; x", "x > 5", "duration_ns >", " "])
def test_bad_predicates_rejected(where):
    with pytest.raises(ValueError):
        compile_predicate(1, "*", where)


@pytest.mark.parametrize(
    "base,cand",
    [([], []), ([[1.0]], []), ([[]], [[]]), ([[1.0, 2.0]], [[1.0]]), ([[1.0, 2.0]], [[2.0, 1.0]]), ([[1.0, 2.0]], [[NAN, NAN]]), ([[1.0, 2.0]], [[INF, 1.0]])],
)
def test_model_gate_rejects(base, cand):
    assert evaluate_model_gate(base, cand)[0] is False


def test_mask_never_mutates_and_handles_slices():
    w = {"a": [[1.0, 2.0], [3.0, 4.0]], "b": [1.0, 2.0, 3.0]}
    snap = json.dumps(w)
    assert apply_weight_mask(w, Suggestion.mask_weights("a", slice(0, 2)))["a"] == [[0.0, 0.0], [0.0, 0.0]]
    assert apply_weight_mask(w, Suggestion.mask_weights("b", -1, 9.0))["b"] == [1.0, 2.0, 9.0]
    assert json.dumps(w) == snap
    assert verify_weight_mask(w, [Suggestion.mask_weights("a", 0)]).status == "UNVERIFIED_NO_EVAL"


def test_taint_inplace_unsorted_and_missing():
    ev = lambda i, inp, out, nan: {"event_id": i, "inputs": inp, "outputs": out, "has_nan": nan}
    chain = [ev(i, [7], [7], i >= 500) for i in range(5000)]
    r = trace_backward_taint(chain[::-1], 4999)
    assert r["patient_zero"]["event_id"] == 500 and len(r["chain"]) == 4500
    assert trace_backward_taint(chain, 9999) is None
    two = [ev(1, [], [1], True), ev(2, [], [2], True), ev(3, [1, 2], [3], True)]
    assert trace_backward_taint(two, 3)["patient_zero"]["event_id"] == 1


def test_checkpoint_edges(tmp_path):
    c = CheckpointManager(str(tmp_path), max_keep=2)
    assert c.latest_before(5) is None and c.replay_to_bad_kernel(5, None, None) is None
    for s in (1, 5, 9):
        c.save(s, {"v": s})
    assert c.latest_before(4) is None and c.latest_before(5)[0] == 5 and c.latest_before(99)[0] == 9
    assert c.replay_to_bad_kernel(9, lambda s, _: s, lambda _: False) is None
    assert c.replay_to_bad_kernel(9, lambda s, _: s, lambda _: True)["bad_step"] == 9


def test_fp32_intervention_outcomes():
    cause = CauseNode("n", "s")
    assert fp32_intervention(lambda x: [1.0, {"a": INF}], lambda x: (NAN,), 0, cause).status == "ALGORITHMIC_NAN"
    assert fp32_intervention(lambda x: 1.0, lambda x: 1.0, 0, cause).status == "NOT_REPRODUCED"
    assert cause.confidence == "SUSPECTED"


def test_verify_replay_guards():
    fast = [900.0 + i for i in range(20)]
    base = _rep([1000.0 + i for i in range(20)])
    for kw, want in (({"has_nan": True}, "REJECTED_ACCURACY"), ({"max_abs_err": 1.0}, "REJECTED_ACCURACY"), ({"redacted": True}, "UNVERIFIED_NO_REF"), ({"has_ref": False}, "UNVERIFIED_NO_REF")):
        assert verify_replay(base, _rep(fast, **kw)).status == want
    assert verify_replay(base, base).status == "NO_EFFECT" and verify_replay(_rep(fast), base).status == "NO_EFFECT"


@pytest.mark.parametrize("n", [1, 2])
def test_verify_needs_enough_trials(n):
    assert verify_replay(_rep([1000.0] * n), _rep([900.0] * n)).status != "CONFIRMED"


def test_code_diff_bad_patch_leaves_repo_and_tmp_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "b.py").write_text("print('{}')\n")
    bench = [sys.executable, "b.py"]
    with pytest.raises(RuntimeError):
        verify_code_diff(str(repo), "--- a/b.py\n+++ b/b.py\n@@ -1 +1 @@\n-nope\n+x\n", bench_cmd=bench)
    with pytest.raises(ValueError):
        verify_code_diff(str(repo), "", bench_cmd=[])
    assert [p.name for p in tmp_path.iterdir()] == ["repo"] and (repo / "b.py").read_text() == "print('{}')\n"


def test_straggler_edges():
    ev = lambda ms, **k: {"name": "ncclX", "start_ns": int(ms * 1e6), "duration_ns": 1, **k}
    assert attribute_nccl_straggler({}) == [] and attribute_nccl_straggler({0: [ev(0)]}) == []
    assert attribute_nccl_straggler({0: [ev(0)], 1: [ev(0.5)], 2: [ev(0)]}) == []
    reps = attribute_nccl_straggler({r: [ev(0), ev(100 + 30 * (r == 2)), ev(0, comm_id="b"), {"name": "gemm", "start_ns": 0}] for r in range(4)})
    assert [(r.comm_id, r.collective_seq, r.straggler_rank) for r in reps] == [("default", 1, 2)]
    assert reps[0].cause.confidence == "SUSPECTED"


def test_fleet_and_outlier_edges():
    assert calibrate_fleet([])["status"] == "PASS" and detect_outliers_mad([1.0, 100.0]) == []
    assert detect_outliers_mad([0.0, 0.0, 5.0, 5.0, 5.0]) == []
    only_rank0 = {r: {"kernels": {"log": {"p50_ns": 9e9}} if r == 0 else {}} for r in range(8)}
    assert diff_ranks(only_rank0)["status"] == "INCONCLUSIVE" and diff_ranks({})["status"] == "INCONCLUSIVE"


def test_gaps_overlap_and_provenance():
    ev = lambda s, d: {"start_ns": int(s * 1e6), "duration_ns": int(d * 1e6)}
    assert detect_gpu_idle_gaps([]) == [] and detect_gpu_idle_gaps([ev(0, 50), ev(1, 1), ev(40, 1)]) == []
    assert [g["gap_ms"] for g in detect_gpu_idle_gaps([ev(30, 1), ev(0, 20), ev(5, 1)])] == [10.0]
    assert detect_gpu_idle_gaps(iter([ev(0, 1), *[ev(20, 1)] * 5000, ev(2, 17)])) == []
    assert diff_provenance({"a": 1}, {"a": 1}) is None and parse_xla_hlo("garbage\n%x = add()") == []


def _runner(tmp_path, body, timeout=1.0, **kw):
    f = tmp_path / "r.py"
    f.write_text("import os, time, cuproof\n@cuproof.rule(when=cuproof.kernel_end('*'))\ndef r(e, ctx):\n" + body)
    return RuleRunner(str(f), timeout, **kw)


def test_rule_crash_restarts_and_queue_is_bounded(tmp_path):
    r = _runner(tmp_path, "    os._exit(3) if e.event_id == 1 else ctx.emit_report(i=e.event_id)\n", timeout=10.0, max_queue=2)
    for i in (1, 2, 3):
        r.submit(TriggerEvent(i, 1, "k", 1, 1))
    reps, errs = [], []
    r.flush_and_close(reps, errs, max_wait_s=10.0)
    assert r.dropped_triggers == 1 and [e["error"] for e in errs] == ["CRASHED(exit=3)"] and reps == [{"i": 2}]


def test_slow_capture_callback_outlives_rule_timeout(tmp_path):
    r = _runner(tmp_path, "    ctx.arm_capture_next('*', on_capture=lambda c: (time.sleep(1.5), ctx.emit_report(s=c.status)))\n")
    reps, errs, caps = [], [], []
    r.submit(TriggerEvent(1, 1, "k", 1, 1))
    while not caps and not errs:
        r.poll(reps, errs, caps)
    r.submit_capture_done(caps[0]["id"], "TIMEOUT", None)
    r.flush_and_close(reps, errs, max_wait_s=10.0)
    assert not errs and reps == [{"s": "TIMEOUT"}]


def test_mcp_errors_and_garbage_input():
    call = lambda **p: handle_request({"jsonrpc": "2.0", "id": 0, "method": "tools/call", "params": p})
    assert handle_request({"jsonrpc": "2.0", "id": 0, "method": "nope"})["error"]["code"] == -32601
    assert "error" in call(name="nope") and "error" in call(name="read_summary", arguments={}) and call()["id"] == 0
    r = cli("mcp", stdin='{bad json\n[]\n\n{"jsonrpc":"2.0","id":7,"method":"tools/list"}\n', timeout=10)
    assert json.loads(r.stdout.splitlines()[-1])["id"] == 7, r.stderr[-300:]


@pytest.mark.parametrize("cmd", [["/nonexistent/app"], []])
def test_unlaunchable_command_exits_cleanly(tmp_path, cmd):
    r = cli("run", "--out", tmp_path / "x.cplog", "--", *cmd, timeout=8)
    assert r.returncode != 0 and not r.leaked_shm


def test_exit_code_and_argument_checks(tmp_path):
    out = tmp_path / "x.cplog"
    assert cli("run", "--out", out, "--", "sh", "-c", "exit 7").returncode == 7
    for bad in (["--sample", "0"], ["--sample", "101"], ["--capacity", "100"], ["--capture-kernel", "*", "--capture-out", tmp_path]):
        assert cli("run", *bad, "--out", out, "--", "true").returncode == 2


def test_corrupt_cplog_never_crashes_reader(tmp_path):
    good = tmp_path / "good.cplog"
    assert cli("run", "--out", good, "--", "true").returncode == 0
    code = """
import sys
from cuproof.core.native import read_summary
good = open(sys.argv[1], 'rb').read()
cases = [good[:n] for n in range(0, len(good), 7)] + [good[:i] + b'\\xff' * 4 + good[i + 4:] for i in range(0, len(good) - 3, 4)]
for i, c in enumerate(cases):
    open(sys.argv[2], 'wb').write(c)
    print(i, flush=True)
    try: read_summary(sys.argv[2])
    except (RuntimeError, ValueError): pass
"""
    r = subprocess.run(
        [sys.executable, "-c", code, str(good), str(tmp_path / "bad.cplog")],
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, f"case {r.stdout.split()[-1:]}: rc={r.returncode} {r.stderr[-300:]}"
