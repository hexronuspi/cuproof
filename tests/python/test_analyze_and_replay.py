import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

import cuproof
from cuproof import CauseNode, RuleContext, Suggestion, TriggerEvent
from cuproof.gpu.calibrate import detect_outliers_mad, run_calibrate
from cuproof.analysis.diff import EXIT_INCONCLUSIVE
from cuproof.torch_hook import install as install_torch_hook
from cuproof.gpu.verify import run_replay, verify_replay

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
BENCH_CUDA = BUILD / "bench_cuda"


def _cli(*args, extra_env=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, "-m", "cuproof.cli", *args], env=env, capture_output=True, text=True)


class _FakeTensor:
    def __init__(self, ptr, shape):
        self._ptr = ptr
        self.shape = shape
        self.dtype = "torch.float16"

    def data_ptr(self):
        return self._ptr

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self):
        return 2

    def stride(self):
        return (self.shape[-1], 1) if len(self.shape) == 2 else (1,)


class _FakeModule:
    def __init__(self):
        self.pre = []
        self.post = []

    def register_forward_pre_hook(self, fn):
        self.pre.append(fn)
        return type("H", (), {"remove": lambda s: self.pre.clear()})()

    def register_forward_hook(self, fn):
        self.post.append(fn)
        return type("H", (), {"remove": lambda s: self.post.clear()})()

    def named_parameters(self):
        return [("layer.0.attn.q_proj", _FakeTensor(0x10000, (128, 128)))]

    def named_modules(self):
        return [("", self), ("layer.0.attn", self)]


def test_torch_hook_params_and_steps(tmp_path):
    m = _FakeModule()
    tr = install_torch_hook(m, out_dir=str(tmp_path), nvtx=False)
    assert len(tr.params) == 1
    assert tr.lookup_param(0x10040)["name"] == "layer.0.attn.q_proj"
    with tr.step(512, loss=1.23) as s:
        assert s["step"] == 512
    assert (tmp_path / "params.json").exists() and (tmp_path / "steps.jsonl").exists()
    tr.remove_hooks()
    assert not m.pre and not m.post


def test_explain_builtin_and_custom_analyzer():
    @cuproof.analyzer("custom_skew", cost="tier1")
    def custom_skew(target, ctx):
        return CauseNode("custom_skew", "skew detected", "SUSPECTED", suggestions=[Suggestion.config("tile", 128)])

    ctx = RuleContext(
        summary={"env": {"sm_clock_mhz": 1900, "throttle_reasons": 0x8}, "kernels": {"attn": {"count": 200}}},
        baseline={"env": {"sm_clock_mhz": 2400}, "kernels": {"attn": {"count": 100}}},
    )
    ev = TriggerEvent(1, 1, "attn", 50000, 20000)
    nodes = ctx.explain(ev, analyzers=["env", "custom_skew"])
    names = {n.analyzer for n in nodes}
    assert "env" in names and "custom_skew" in names
    assert all(n.confidence == "SUSPECTED" for n in nodes)

    work = {"duration_ns": 10000, "flops": 1e9, "bytes": 1e8}
    for peaks, bound in (({"peak_tflops": 50, "peak_gbs": 300}, "MEMORY_BOUND"), ({}, "UNKNOWN")):
        rf = ctx.explain({**work, **peaks}, analyzers=["roofline"])
        assert len(rf) == 1 and rf[0].evidence["bound"] == bound
    ctx = RuleContext(summary={"kernels": {k: {"count": 1, "p50_ns": 50000} for k in ("gemma_lookup", "convert", "fma")}})
    assert {n.evidence["bound"] for n in ctx.explain(None, analyzers=["roofline"])} == {"NEEDS_COUNTERS"}


def test_mad_catches_one_bad_gpu_in_eight():
    eight_gpus = [300.0, 301.0, 299.5, 300.2, 300.8, 299.8, 300.1, 220.0]
    outliers = detect_outliers_mad(eight_gpus, min_gap_pct=5.0, higher_is_worse=False)
    assert len(outliers) == 1 and outliers[0]["index"] == 7
    faster_gpu = [300.0, 301.0, 299.5, 300.2, 300.8, 299.8, 300.1, 420.0]
    assert detect_outliers_mad(faster_gpu, min_gap_pct=5.0, higher_is_worse=False) == []
    faster_sm = [120000.0] * 7 + [90000.0]
    assert detect_outliers_mad(faster_sm, min_gap_pct=5.0, higher_is_worse=True) == []
    assert detect_outliers_mad([300.0] * 8, min_gap_pct=5.0, higher_is_worse=False) == []


def test_verify_accuracy_gate_and_confirmation():
    cause = CauseNode("env", "slow tile", "SUSPECTED")
    base = {"p50_ns": 10000.0, "times_ns": [10000.0 + i * 10 for i in range(20)], "has_ref": True, "redacted": False, "max_abs_err": 0.0, "has_nan": False}
    fast_good = {"p50_ns": 7500.0, "times_ns": [7500.0 + i * 10 for i in range(20)], "has_ref": True, "redacted": False, "max_abs_err": 1e-6, "has_nan": False}
    fast_bad = {"p50_ns": 7500.0, "times_ns": [7500.0 + i * 10 for i in range(20)], "has_ref": True, "redacted": False, "max_abs_err": 0.5, "has_nan": False}
    fast_noref = {"p50_ns": 100.0, "times_ns": [100.0] * 20, "has_ref": False, "redacted": False, "max_abs_err": 0.0, "has_nan": False}
    assert verify_replay(base, fast_noref, atol=1e-4, cause=cause).status == "UNVERIFIED_NO_REF"
    assert verify_replay(base, fast_bad, atol=1e-4, cause=cause).status == "REJECTED_ACCURACY"
    assert cause.confidence == "SUSPECTED"
    v = verify_replay(base, fast_good, atol=1e-4, cause=cause)
    assert v.status == "CONFIRMED" and v.speedup_pct > 20.0 and cause.confidence == "CONFIRMED"


@pytest.mark.skipif(not (BUILD / "cuproof-replay").exists(), reason="CUDA binaries not built")
def test_live_gpu_replay_gemm_and_calibrate(tmp_path):
    bundle = tmp_path / "vec_scale.cprepro"
    red_bundle = tmp_path / "vec_red.cprepro"
    subprocess.run([str(BUILD / "test_capture_bundle"), str(bundle), str(red_bundle)], check=True)
    res = run_replay(str(bundle), key="secret-passphrase", trials=10)
    assert res["kernel"] == "vec_scale" and res["bitwise_match"] is True and res["max_abs_err"] == 0.0
    assert res["p50_ns"] > 0

    red_res = run_replay(str(red_bundle), trials=5)
    assert red_res["redacted"] is True and red_res["has_ref"] is False
    assert verify_replay(res, red_res).status == "UNVERIFIED_NO_REF"

    assert _cli("replay", str(tmp_path / "missing.cprepro")).returncode == EXIT_INCONCLUSIVE
    assert subprocess.run([str(BUILD / "cuproof-gemm"), "junk"], capture_output=True).returncode == 2

    cap_out = tmp_path / "live_cap.cprepro"
    r_cap = _cli(
        "run",
        "--capture-kernel",
        "*work_kernel*",
        "--capture-out",
        str(cap_out),
        "--out",
        str(tmp_path / "cap_run.cplog"),
        "--",
        str(BENCH_CUDA),
        "200",
        "200",
        extra_env={"CUPROOF_BUNDLE_KEY": "live-key"},
    )
    assert r_cap.returncode == 0 and cap_out.exists()
    live_rep = run_replay(str(cap_out), key="live-key", trials=5)
    assert "work_kernel" in live_rep["kernel"]
    assert live_rep["has_ref"] is True and live_rep["bitwise_match"] is True and live_rep["max_abs_err"] == 0.0

    assert _cli("run", "--capture-kernel", "*x*", "--", "true").returncode == EXIT_INCONCLUSIVE

    step_log = tmp_path / "steps.cplog"
    step_pf = tmp_path / "steps.json"
    r_st = _cli("run", "--mode", "record", "--out", str(step_log), "--", str(BENCH_CUDA), "8", "100000", "--steps")
    assert r_st.returncode == 0 and step_log.exists()
    assert _cli("export", str(step_log), "--perfetto", str(step_pf)).returncode == 0
    evs = json.loads(step_pf.read_text())["traceEvents"]
    assert len(evs) == 8
    assert [e["args"]["step"] for e in evs] == list(range(1, 9))
    assert [e["args"]["layer"] for e in evs] == [f"layer_{i}" for i in range(1, 9)]

    base_json = tmp_path / "base.json"
    base_json.write_text(json.dumps({"env": {"sm_clock_mhz": 9999}, "kernels": {"_Z11work_kernelPfi": {"count": 10, "p50_ns": 100}}}))
    exp_rule = tmp_path / "exp_rule.py"
    exp_rule.write_text(
        textwrap.dedent(
            """
            import cuproof
            @cuproof.rule(when=cuproof.kernel_end("*work_kernel*", where="duration_ns > 1"))
            def check_explain(e, ctx):
                nodes = ctx.explain(e, analyzers=["env"])
                ctx.emit_report(causes=[n.summary for n in nodes])
            """
        )
    )
    rep_json = tmp_path / "exp_rep.json"
    r_exp = _cli(
        "run",
        "--rules",
        str(exp_rule),
        "--baseline",
        str(base_json),
        "--report",
        str(rep_json),
        "--out",
        str(tmp_path / "exp.cplog"),
        "--",
        str(BENCH_CUDA),
        "200",
        "200",
    )
    assert r_exp.returncode in (0, EXIT_INCONCLUSIVE) and rep_json.exists()
    reports = json.loads(rep_json.read_text())["reports"]
    assert reports and any(r.get("causes") for r in reports)

    cal_path = tmp_path / "calibration.json"
    cal = run_calibrate(out_path=str(cal_path), repeats=5)
    assert cal_path.exists() and len(cal["gpus"]) >= 1
    assert cal["gpus"][0]["hbm_gbs"] > 50.0 and len(cal["gpus"][0]["sm_p50_ns"]) == cal["gpus"][0]["sm_count"]
    assert cal["gemm"]["fp16"]["status"] == "OK" and cal["gemm"]["fp16"]["tflops"] > 10.0
    assert cal["gemm"]["fp8"]["status"] == "OK" and cal["gemm"]["fp8"]["tflops"] > 10.0
