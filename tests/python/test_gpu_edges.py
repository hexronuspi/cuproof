import json
from pathlib import Path

import pytest

from cuproof.core.native import read_events, read_summary
from cuproof.gpu.numerical import sdc_check
from cuproof.gpu.verify import run_replay, verify_replay
from helpers import BUILD, FAULT, cli, needs_gpu, run_rules

pytestmark = needs_gpu


def _capture(tmp, mode, n=3, *extra, **env):
    b, log = tmp / "k.cprepro", tmp / "c.cplog"
    r = cli("run", "--out", log, "--capture-kernel", "*_kernel*", "--capture-out", b, *extra, "--", FAULT, mode, n, **env)
    return r, b, read_summary(str(log))


@pytest.mark.parametrize("mode,dtype", [("work", "fp32"), ("accum", "fp32"), ("zero", "fp32"), ("fp8", "fp8"), ("threads", "fp32"), ("addr", "fp32"), ("indirect", "bytes")])
def test_capture_replays_bitwise(tmp_path, mode, dtype):
    r, b, _ = _capture(tmp_path, mode)
    assert r.returncode == 0 and b.exists(), r.stderr
    res = run_replay(str(b), trials=3, dtype=dtype)
    assert res["has_ref"] and res["bitwise_match"] and res["max_abs_err"] == 0.0 and not res["has_nan"]
    assert sdc_check(str(b), repeats=2).status == "CLEAN"


@pytest.mark.parametrize("dtype", ["fp16", "bf16", "fp8"])
def test_cublaslt_capture_replays_bitwise(tmp_path, dtype):
    b = tmp_path / "gemm.cprepro"
    r = cli("run", "--out", tmp_path / "g.cplog", "--capture-kernel", "*", "--capture-out", b, "--", BUILD / "cuproof-gemm", dtype, 256, 256, 256, 2)
    assert r.returncode == 0 and b.exists(), r.stderr
    res = run_replay(str(b), trials=3)
    assert res["has_ref"] and res["bitwise_match"], res


def test_fp8_errors_and_nans_are_rejected(tmp_path):
    _, b, _ = _capture(tmp_path, "fp8")
    base = run_replay(str(b), trials=5, dtype="fp8")
    broken = run_replay(str(b), trials=5, dtype="fp8", override_grid="1,1,1")
    assert broken["max_abs_err"] > 1.0 and verify_replay(base, broken).status == "REJECTED_ACCURACY"
    _, b, _ = _capture(tmp_path, "fp8nan")
    assert run_replay(str(b), trials=2, dtype="fp8")["has_nan"] is True
    with pytest.raises(RuntimeError):
        run_replay(str(b), dtype="nonsense")


def test_oversized_redacted_and_encrypted(tmp_path):
    r, b, s = _capture(tmp_path, "big", 3, "--max-snapshot-mb", "16")
    assert not b.exists() and s["capture_status"] == 5 and "exceeded" in r.stderr
    _, b, _ = _capture(tmp_path, "work", 3, "--redact-tensors", CUPROOF_BUNDLE_KEY="k")
    with pytest.raises(RuntimeError):
        run_replay(str(b), key="wrong")
    assert run_replay(str(b), key="k", trials=2)["redacted"] and sdc_check(str(b), 2, key="k").status == "UNVERIFIED_NO_OUTPUT"
    assert not list(Path("/dev/shm").glob("cuproof_raw_*")) and not list(tmp_path.glob("*.rawcap"))


def test_rule_captures_the_slow_launch(tmp_path):
    rules = """
        @cuproof.rule(when=cuproof.kernel_end("*", where="duration_ns > 200000"))
        def r(e, ctx):
            if getattr(r, "n", 0) < 2:
                r.n = getattr(r, "n", 0) + 1
                i = r.n
                ctx.arm_capture_next("*work*", min_duration_ns=300000, save=f"{os.environ['CAP']}/{i}.cprepro",
                                     on_capture=lambda c: ctx.emit_report(i=i, status=c.status, path=c.bundle_path))
    """
    _, rep, _ = run_rules(tmp_path, rules, FAULT, "mixed", 3000, CAP=str(tmp_path))
    assert sorted((x["i"], x["status"], Path(x["path"] or "").stem) for x in rep["reports"]) == [(1, "CAPTURED", "1"), (2, "CAPTURED", "2")]
    assert all(run_replay(x["path"], trials=5)["p50_ns"] > 200000 for x in rep["reports"])


def test_unmatched_capture_reports_timeout(tmp_path):
    rules = """
        @cuproof.rule(when=cuproof.kernel_end("*", where="duration_ns > 200000"))
        def r(e, ctx):
            if not hasattr(r, "n"):
                r.n = 1
                for i in range(2):
                    ctx.arm_capture_next("missing", on_capture=lambda c: ctx.emit_report(s=c.status))
    """
    _, rep, _ = run_rules(tmp_path, rules, FAULT, "mixed", 1500)
    assert rep["reports"] == [{"s": "TIMEOUT"}] * 2


def test_idle_gap_and_collective_fire_exactly_once_each(tmp_path):
    rules = """
        @cuproof.rule(when=cuproof.gpu_idle_gap(min_ms=10))
        def idle(e, ctx): ctx.emit_report(k="gap", ms=e.duration_ns / 1e6)
        @cuproof.rule(when=cuproof.collective_stall(min_ms=1))
        def stall(e, ctx): ctx.emit_report(k="stall", name=e.kernel_name)
    """
    _, rep, _ = run_rules(tmp_path, rules, FAULT, "gap", 5)
    assert [x["k"] for x in rep["reports"]] == ["gap"] * 5 and all(19 < x["ms"] < 60 for x in rep["reports"])
    _, rep, _ = run_rules(tmp_path, rules, FAULT, "nccl", 4)
    assert [x["k"] for x in rep["reports"]] == ["stall"] * 4 and all("nccl" in x["name"] for x in rep["reports"])


def test_loss_nan_and_spike(tmp_path):
    rules = """
        @cuproof.rule(when=cuproof.nan_detected())
        def nan(e, ctx): ctx.emit_report(k="nan", step=e.event_id)
        @cuproof.rule(when=cuproof.step_loss_spike(3.0))
        def spike(e, ctx): ctx.emit_report(k="spike", step=e.event_id)
    """
    _, rep, _ = run_rules(tmp_path, rules, FAULT, "loss", 1000)
    assert [(x["k"], x["step"]) for x in rep["reports"]] == [("spike", 4), ("nan", 5), ("nan", 6)]


def test_threads_record_every_launch_and_events_export(tmp_path):
    log, pf = tmp_path / "t.cplog", tmp_path / "t.json"
    assert cli("run", "--mode", "record", "--out", log, "--", FAULT, "threads", 5000).returncode == 0
    s, ev = read_summary(str(log)), read_events(str(log))
    assert s["dropped_events"] == s["cupti_dropped"] == s["cupti_missing_buffers"] == 0
    assert len(ev) == s["event_count"] == sum(k["count"] for k in s["kernels"].values()) == 20000
    assert cli("export", log, "--perfetto", pf).returncode == 0
    t0 = min(e["timestamp_ns"] for e in ev)
    assert [round(e["ts"] * 1000) for e in json.loads(pf.read_text())["traceEvents"]] == [e["timestamp_ns"] - t0 for e in ev]


def test_graph_nodes_keep_the_layer_they_were_built_under(tmp_path):
    log = tmp_path / "g.cplog"
    r = cli("run", "--mode", "record", "--out", log, "--", FAULT, "graph", 5)
    assert r.returncode == 0, r.stderr
    tags = sorted((e["layer"], "accum" in e["kernel"]) for e in read_events(str(log)))
    assert tags == [("layerA", False)] * 5 + [("layerB", True)] * 5


def test_worker_kill_leaves_training_untouched(tmp_path):
    (tmp_path / "rules.py").write_text("import os, cuproof\n@cuproof.rule(when=cuproof.kernel_end('*', where='duration_ns > 200000'))\ndef r(e, ctx): os.kill(os.getppid(), 9)\n")
    r = cli("run", "--rules", tmp_path / "rules.py", "--out", tmp_path / "k.cplog", "--", "sh", "-c", f"{FAULT} mixed 1500 && touch {tmp_path}/done")
    assert (tmp_path / "done").exists() and r.returncode == 2
