import json
import os
from pathlib import Path
import stat

from helpers import BENCH, FAULT, cli, needs_gpu, run_rules
import pytest

import cuproof
from cuproof.cli import main as cli_main
from cuproof.analysis.diff import diff_summaries
from cuproof.distributed import attribute_nccl_straggler, calibrate_fleet, diff_ranks
from cuproof.integrations.mcp_server import handle_request
from cuproof.core.native import find_lib
from cuproof.gpu.numerical import CheckpointManager, sdc_check
from cuproof.torch_hook import TorchTracker
from cuproof.gpu.verify import interleaved_replay_pair, verify_replay


def test_interleaved_verify_preserves_round1_error(monkeypatch):
    calls = {"n": 0}

    def fake_replay(bundle, **kw):
        calls["n"] += 1
        is_cand = kw.get("override_block") is not None
        bad = is_cand and calls["n"] == 2
        return {
            "p50_ns": 500.0 if is_cand else 1000.0,
            "times_ns": [500.0 if is_cand else 1000.0] * 5,
            "has_ref": True,
            "redacted": False,
            "bitwise_match": not bad,
            "max_abs_err": 9.0 if bad else 0.0,
            "has_nan": False,
            "new_nan": False,
        }

    monkeypatch.setattr("cuproof.gpu.verify.run_replay", fake_replay)
    base, cand = interleaved_replay_pair("dummy.cprepro", trials=10, override_block="128,1,1", rounds=2)
    assert cand["max_abs_err"] == 9.0
    assert cand["bitwise_match"] is False
    ver = verify_replay(base, cand, atol=1e-4)
    assert ver.status == "REJECTED_ACCURACY"


def test_two_rank_diff_and_two_gpu_fleet_catch_slow():
    good = {"cupti_status": 1, "kernels": {"k": {"p50_ns": 100_000, "count": 10}}}
    slow = {"cupti_status": 1, "kernels": {"k": {"p50_ns": 1_000_000, "count": 10}}}
    res = diff_ranks({0: good, 1: slow}, min_gap_pct=10.0)
    assert res["status"] == "FAIL" and res["slow_rank_kernels"]["k"][0]["rank"] == 1

    dropped = {"cupti_status": 1, "dropped_events": 5, "kernels": {"k": {"p50_ns": 100_000, "count": 10}}}
    assert diff_ranks({0: good, 1: dropped})["status"] == "INCONCLUSIVE"

    fleet2 = [
        {"node": "n0", "gpus": [{"device": 0, "hbm_gbs": 300.0, "slow_sms": []}], "p2p": []},
        {"node": "n1", "gpus": [{"device": 0, "hbm_gbs": 150.0, "slow_sms": []}], "p2p": []},
    ]
    assert calibrate_fleet(fleet2)["status"] == "FAIL"

    fleet_sm = [
        {"node": "n0", "gpus": [{"device": 0, "hbm_gbs": 300.0, "slow_sms": [{"index": 3, "delta_pct": 12.0}]}], "p2p": []},
        {"node": "n1", "gpus": [{"device": 0, "hbm_gbs": 300.0, "slow_sms": []}], "p2p": []},
    ]
    frep = calibrate_fleet(fleet_sm)
    assert frep["status"] == "FAIL" and len(frep["slow_sms"]) == 1


def test_straggler_clock_skew_and_missing_collective():
    traces_skew = {
        0: [{"kernel": "ncclAllReduce", "timestamp_ns": 10_000_000, "duration_ns": 20_000_000}],
        1: [{"kernel": "ncclAllReduce", "timestamp_ns": 40_000_000, "duration_ns": 20_000_000}],
        2: [{"kernel": "ncclAllReduce", "timestamp_ns": 10_000_000, "duration_ns": 5_000_000}],
    }
    reps = attribute_nccl_straggler(traces_skew, min_gap_ms=2.0)
    assert len(reps) == 1 and reps[0].straggler_rank == 2

    traces_missing = {
        0: [
            {"kernel": "ncclAllReduce", "timestamp_ns": 10_000_000, "duration_ns": 20_000_000},
            {"kernel": "ncclAllReduce", "timestamp_ns": 50_000_000, "duration_ns": 20_000_000},
        ],
        1: [{"kernel": "ncclAllReduce", "timestamp_ns": 10_000_000, "duration_ns": 20_000_000}],
    }
    assert attribute_nccl_straggler(traces_missing, min_gap_ms=2.0) == []


def test_sdc_distinguishes_incomplete_bundle(monkeypatch):
    monkeypatch.setattr(
        "cuproof.gpu.numerical.run_replay",
        lambda *a, **kw: {
            "redacted": False,
            "hashed_bytes": 1024,
            "output_hash": "deadbeef",
            "has_ref": True,
            "bitwise_match": False,
            "max_abs_err": 1.0,
            "has_nan": False,
        },
    )
    assert sdc_check("dummy.cprepro", repeats=3).status == "UNVERIFIED_BUNDLE_MISMATCH"


def test_hist_overflow_makes_diff_inconclusive():
    base = {"cupti_status": 1, "hist_overflow_count": 0, "kernels": {"k": {"p50_ns": 1000, "count": 10}}}
    cand = {"cupti_status": 1, "hist_overflow_count": 12, "kernels": {"k": {"p50_ns": 1000, "count": 10}}}
    res = diff_summaries(base, cand)
    assert res.status == "INCONCLUSIVE" and any("hist_overflow_count" in r for r in res.reasons)
    res_allow = diff_summaries(base, cand, allow_overflow=True)
    assert res_allow.status == "PASS" and any("hist_overflow_count" in w for w in res_allow.warnings)
    cand_name = {"cupti_status": 1, "name_overflow_count": 3, "kernels": {"k": {"p50_ns": 1000, "count": 10}}}
    res_name = diff_summaries(base, cand_name)
    assert res_name.status == "INCONCLUSIVE" and any("name_overflow_count" in r for r in res_name.reasons)


def test_mcp_ping_and_store_list_runs(tmp_path: Path, monkeypatch):
    (tmp_path / "a.cplog").write_bytes(b"")
    (tmp_path / "b.cprepro").write_bytes(b"")
    monkeypatch.setenv("CUPROOF_STORE", str(tmp_path))
    assert handle_request({"jsonrpc": "2.0", "id": 1, "method": "ping"})["result"] == {}
    resp = handle_request(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "list_runs", "arguments": {}}}
    )
    out = json.loads(resp["result"]["content"][0]["text"])
    assert len(out["cplogs"]) == 1 and len(out["bundles"]) == 1


def test_private_0600_permissions_and_rank_recorded(tmp_path: Path, monkeypatch):
    bench = find_lib("bench_cuda")
    log = tmp_path / "r.cplog"
    bundle = tmp_path / "k.cprepro"
    monkeypatch.setenv("RANK", "3")
    rc = cli_main(
        ["run", "--out", str(log), "--capture-kernel", "*", "--capture-out", str(bundle), "--", str(bench), "20"]
    )
    assert rc == 0 and log.exists() and bundle.exists()
    assert stat.S_IMODE(os.stat(log).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(bundle).st_mode) == 0o600
    from cuproof.core.native import read_summary

    assert read_summary(str(log))["rank"] == 3


def test_unknown_analyzer_raises_and_encrypted_rawcap(tmp_path: Path, monkeypatch):
    ctx = cuproof.RuleContext()
    with pytest.raises(KeyError):
        ctx.explain(None, analyzers=["nonexistent_analyzer"])

    bench = find_lib("bench_cuda")
    log = tmp_path / "enc.cplog"
    bundle = tmp_path / "enc.cprepro"
    monkeypatch.setenv("CUPROOF_BUNDLE_KEY", "top-secret-key")
    rc = cli_main(
        ["run", "--out", str(log), "--capture-kernel", "*", "--capture-out", str(bundle), "--", str(bench), "20"]
    )
    assert rc == 0 and bundle.exists()
    from cuproof.gpu.verify import run_replay

    rep = run_replay(str(bundle), key="top-secret-key", trials=3)
    assert rep["bitwise_match"] is True and rep["max_abs_err"] == 0.0


@pytest.mark.parametrize("ranks,labels", [((1, -1, 2), [0, 1, 2]), ((1, 1, 0), [0, 1, 2]), ((2, 0, 1), [0, 1, 2])])
def test_every_rank_log_is_compared(monkeypatch, capsys, ranks, labels):
    logs = {
        str(i): {"cupti_status": 1, "rank": r, "kernels": {"k": {"p50_ns": 900_000 if i == 0 else 100_000, "count": 10}}}
        for i, r in enumerate(ranks)
    }
    monkeypatch.setattr("cuproof.cli.common.read_summary", logs.__getitem__)
    assert cli_main(["diff", "--ci-gate", "--ranks", *logs]) == 1
    cap = capsys.readouterr()
    out = json.loads(cap.out)
    assert out["ranks"] == labels and ("file order" in cap.err) == (sorted(ranks) != labels)
    assert out["slow_rank_kernels"]["k"][0]["rank"] == (ranks[0] if sorted(ranks) == labels else 0)


@needs_gpu
def test_tolerance_needs_dtype_and_nan_is_not_checked_by_default(tmp_path):
    b = tmp_path / "k.cprepro"
    assert cli("run", "--out", tmp_path / "r.cplog", "--capture-kernel", "*fp8nan*", "--capture-out", b, "--", FAULT, "fp8nan", 5).returncode == 0
    r = cli("replay", b, "--override-grid", "1,1,1", "--atol", 2)
    assert r.returncode == 2 and "--dtype" in r.stderr
    assert json.loads(cli("replay", b, "--trials", 2).stdout)["has_nan"] is None
    assert json.loads(cli("replay", b, "--trials", 2, "--dtype", "fp8").stdout)["has_nan"] is True
    base, cand = interleaved_replay_pair(str(b), trials=2, override_grid="1,1,1", rounds=1)
    assert verify_replay(base, cand, atol=2.0).status == "REJECTED_ACCURACY"


@needs_gpu
def test_rule_capture_of_device_variable_warns(tmp_path):
    rules = """
        @cuproof.rule(when=cuproof.kernel_end("*table_kernel*"))
        def r(e, ctx):
            if not hasattr(r, "n"):
                r.n = 1
                ctx.arm_capture_next("*table_kernel*", save=os.environ["CAP"], on_capture=lambda c: ctx.emit_report(s=c.status))
    """
    r, rep, _ = run_rules(tmp_path, rules, FAULT, "table", 5000, CAP=str(tmp_path / "t.cprepro"), CUPROOF_BUNDLE_KEY="k")
    assert rep["reports"] == [{"s": "CAPTURED"}] and "did not match reference output" in r.stderr


@needs_gpu
@pytest.mark.parametrize("cb,calls", [("named", 1), ("lambda c: named(c)", 0)])
def test_capture_callback_after_rule_crash(tmp_path, cb, calls):
    rules = f"""
        def named(c, extra=None):
            open(os.environ["CAP"], "a").write("x")
            raise TypeError("user bug")
        def once(tag):
            try: return os.close(os.open(os.environ["CAP"] + tag, os.O_CREAT | os.O_EXCL)) is None
            except FileExistsError: return False
        @cuproof.rule(when=cuproof.kernel_end("*"))
        def arm(e, ctx):
            if once("a"): ctx.arm_capture_next("missing", on_capture={cb})
        @cuproof.rule(when=cuproof.kernel_end("*"))
        def die(e, ctx):
            if os.path.exists(os.environ["CAP"] + "a") and once("d"): os._exit(1)
    """
    _, rep, _ = run_rules(tmp_path, rules, BENCH, 2000, 100, CAP=str(tmp_path / "c"))
    out = tmp_path / "c"
    assert (len(out.read_text()) if out.exists() else 0) == calls
    assert ("user bug" if calls else "top-level function") in rep["rule_errors"][-1]["error"]


@needs_gpu
def test_old_log_format_is_named(tmp_path):
    log = tmp_path / "r.cplog"
    assert cli("run", "--out", log, "--", BENCH, 20).returncode == 0
    raw = bytearray(log.read_bytes()[:-104])
    raw[8:12] = (5).to_bytes(4, "little")
    log.write_bytes(raw)
    r = cli("diff", log, log)
    assert r.returncode == 2 and "log format 5" in r.stderr


def test_bad_input_prints_error_not_traceback(tmp_path):
    (tmp_path / "bad.json").write_text("{")
    for args in (("nan-trace", "/missing", "--target-event", 1), ("provenance", tmp_path / "bad.json", tmp_path / "bad.json"), ("sdc", "/missing")):
        r = cli(*args)
        assert r.returncode == 2 and r.stderr.startswith("error:") and "Traceback" not in r.stderr


def test_checkpoints_never_unpickle(tmp_path):
    c = CheckpointManager(str(tmp_path))
    (tmp_path / "ckpt_00000009.pkl").write_bytes(b"cos\nabort\n(tR.")
    foreign = tmp_path / "ckpt_best.pt"
    foreign.write_bytes(b"keep")
    with pytest.raises(ValueError):
        c.save(-1, {"x": 1.0})
    c.save(3, {"x": 1.5})
    assert c.latest_before(9) == (3, {"x": 1.5})
    assert foreign.read_bytes() == b"keep"


def test_checkpoint_torch_roundtrip_and_rejection(tmp_path):
    torch = pytest.importorskip("torch")
    from collections import Counter

    c = CheckpointManager(str(tmp_path))
    state = {"w": torch.tensor([1.0, 2.0]), "milestones": Counter([5, 10])}
    c.save(1, state)
    step, loaded = c.latest_before(1)
    assert step == 1 and loaded["milestones"] == Counter([5, 10]) and torch.equal(loaded["w"], state["w"])
    for bad in ({"s": frozenset([1])}, {"m": torch.contiguous_format}):
        with pytest.raises(Exception):
            c.save(2, bad)
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None:
        with pytest.raises(Exception):
            c.save(2, {"a": np.array([1.0])})
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt_00000001.pt"]


def test_verify_warns_when_atol_ignored_for_bytes(monkeypatch):
    res = {"p50_ns": 100.0, "times_ns": [100.0] * 5, "has_ref": True, "redacted": False, "bitwise_match": True, "max_abs_err": 0.0, "has_nan": False, "dtype": "bytes"}
    monkeypatch.setattr("cuproof.gpu.verify.interleaved_replay_pair", lambda *a, **k: (res, res))
    ctx = cuproof.RuleContext()
    sug = cuproof.Suggestion("config", "block", 128)
    with pytest.warns(UserWarning, match="atol is ignored"):
        ctx.verify("bundle.bin", sug, atol=1e-2)


def test_comm_names_nest_and_restore():
    t, seen = TorchTracker(), []
    t._set_comm = seen.append
    with t.comm("world"), t.comm("tp"):
        pass
    assert seen == [b"world", b"tp", b"world", b""]
    empty = [{"kernel": "nccl", "duration_ns": d, "comm_id": ""} for d in (9_000_000, 1_000_000)]
    assert attribute_nccl_straggler({0: empty[:1], 1: empty[1:]})[0].comm_id == "default"
