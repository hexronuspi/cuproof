import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import pytest

from cuproof import TriggerEvent
from cuproof.core.compiler import METRIC_BASELINE_RATIO, METRIC_DURATION_NS, compile_predicate
from cuproof.analysis.diff import EXIT_INCONCLUSIVE, EXIT_OK, EXIT_REGRESSION, diff_groups, diff_summaries
from cuproof.core.native import read_summary
from cuproof.worker import run_rule_with_watchdog

ROOT = Path(__file__).resolve().parents[2]
BENCH_CUDA = ROOT / "build" / "bench_cuda"


def _summary(
    p50=10000,
    dropped=0,
    cupti_status=1,
    sm_clock=2500,
    mem_clock=11001,
    kernels=None,
    multi=0,
    unclean=0,
    cupti_dropped=0,
    cupti_missing_buffers=0,
    worker_restarted=0,
    throttle=0,
):
    return {
        "mode": 0,
        "cupti_status": cupti_status,
        "multi_process_skipped": multi,
        "unclean_exit": unclean,
        "worker_restarted": worker_restarted,
        "dropped_events": dropped,
        "overwritten_events": 50000,
        "cupti_dropped": cupti_dropped,
        "cupti_missing_buffers": cupti_missing_buffers,
        "dropped_triggers": 0,
        "event_count": 100,
        "env": {
            "gpu_name": "RTX 5060",
            "driver_version": "595.112.07",
            "cuda_version": 13020,
            "sm_clock_mhz": sm_clock,
            "mem_clock_mhz": mem_clock,
            "ecc_errors": 0,
            "throttle_reasons": throttle,
        },
        "kernels": {"flash_attn": {"count": 1000, "p50_ns": p50, "p95_ns": p50 + 500}}
        if kernels is None
        else kernels,
    }


def _cli(*args) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")
    return subprocess.run([sys.executable, "-m", "cuproof.cli", *args], env=env, capture_output=True, text=True)


def test_compile_predicate():
    p1 = compile_predicate(1, "flash_*", "duration_ns > 1.15 * baseline.p50_ns")
    assert p1.metric == METRIC_BASELINE_RATIO and p1.ratio == 1.15
    p2 = compile_predicate(2, "gemm*", "duration_ns >= 50000")
    assert p2.metric == METRIC_DURATION_NS and p2.threshold_ns == 50000


def test_diff_pass_fail_inconclusive_all_causes():
    assert diff_summaries(_summary(10000), _summary(10200)).exit_code == EXIT_OK
    r_fail = diff_summaries(_summary(10000), _summary(12000))
    assert r_fail.exit_code == EXIT_REGRESSION and r_fail.regressions[0]["delta_pct"] == 20.0
    assert diff_summaries(_summary(10000), _summary(10000, dropped=1)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, cupti_status=2)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, cupti_status=3)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, cupti_status=0)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, multi=1)).exit_code == EXIT_INCONCLUSIVE
    r_unc = diff_summaries(_summary(10000), _summary(10000, unclean=1, cupti_missing_buffers=2))
    assert r_unc.exit_code == EXIT_OK and "cand[0]: unclean_exit" in r_unc.warnings
    assert diff_summaries(_summary(10000), _summary(10000, unclean=1, cupti_missing_buffers=3)).exit_code == EXIT_INCONCLUSIVE
    cut = _summary(10000, unclean=1, kernels={"flash_attn": {"count": 100, "p50_ns": 10000, "p95_ns": 10500}})
    assert diff_summaries(_summary(10000), cut).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(cut, _summary(10000)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, worker_restarted=1)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, cupti_dropped=5)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, cupti_missing_buffers=2)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000), _summary(10000, kernels={})).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000, sm_clock=2500), _summary(10000, sm_clock=2000)).exit_code == EXIT_INCONCLUSIVE
    assert diff_summaries(_summary(10000, mem_clock=12001), _summary(10000, mem_clock=11001)).exit_code == EXIT_INCONCLUSIVE
    assert (
        diff_summaries(
            _summary(10000, sm_clock=2500, mem_clock=12001),
            _summary(10000, sm_clock=2000, mem_clock=11001),
            ignore_clock_drift=True,
        ).exit_code
        == EXIT_OK
    )
    noisy_a = [_summary(p, sm_clock=2200 + i * 50) for i, p in enumerate([10000, 10800, 10100, 10900, 10200])]
    noisy_b = [_summary(p, sm_clock=2100 + i * 50) for i, p in enumerate([10100, 10700, 10200, 10850, 10050])]
    slow_b = [_summary(p, sm_clock=2100 + i * 50) for i, p in enumerate([12100, 12400, 12000, 12300, 12200])]
    assert diff_groups(noisy_a[:3], slow_b[:3]).exit_code == EXIT_INCONCLUSIVE
    assert diff_groups(noisy_a[:3], slow_b[:4]).exit_code == EXIT_INCONCLUSIVE
    assert diff_groups(noisy_a, noisy_b).exit_code == EXIT_OK
    r_slow = diff_groups(noisy_a, slow_b)
    assert r_slow.exit_code == EXIT_REGRESSION and r_slow.regressions[0]["p_value"] < 0.05
    r_clk = diff_groups([_summary(10000, sm_clock=2500)] * 5, [_summary(10000, sm_clock=2000)] * 5)
    assert r_clk.exit_code == EXIT_OK and any("CLOCK_SHIFT" in w for w in r_clk.warnings)
    r_pwr = diff_groups([_summary(10000, throttle=0x4)] * 5, [_summary(10000, throttle=0x4)] * 5)
    assert r_pwr.exit_code == EXIT_OK and any("POWER_CAP_THROTTLE" in w for w in r_pwr.warnings)
    r_hw = diff_groups([_summary(10000, throttle=0)] * 5, [_summary(10000, throttle=0x8)] * 5)
    assert r_hw.exit_code == EXIT_INCONCLUSIVE
    s10 = {**_summary(10000), "sample_pct": 10}
    assert diff_summaries(_summary(10000), s10).exit_code == EXIT_INCONCLUSIVE
    r_samp = diff_summaries(s10, s10)
    assert r_samp.exit_code == EXIT_OK and "SAMPLED(10%)" in r_samp.warnings
    capped = {**_summary(10000), "effective_sample_pct": 40.0, "budget_throttled_ms": 600}
    r_cap = diff_summaries(capped, {**capped, "effective_sample_pct": 35.0})
    assert r_cap.exit_code == EXIT_OK and any("BUDGET_THROTTLED(35.0%-40.0%" in w for w in r_cap.warnings)
    r_gap = diff_summaries(_summary(10000), {**capped, "effective_sample_pct": 5.0})
    assert r_gap.exit_code == EXIT_INCONCLUSIVE and "effective_sample_pct_mismatch(5.0 vs 100.0)" in r_gap.reasons


def test_watchdog_isolates_hang_and_crash(tmp_path):
    rules_file = tmp_path / "bad_rules.py"
    rules_file.write_text(
        textwrap.dedent(
            """
            import time, cuproof

            @cuproof.rule(when=cuproof.kernel_end("*"))
            def hang(e, ctx):
                time.sleep(10)

            @cuproof.rule(when=cuproof.kernel_end("*"))
            def crash(e, ctx):
                raise RuntimeError("boom")
            """
        )
    )
    ev1 = TriggerEvent(1, 1, "k", 100, 50)
    ev2 = TriggerEvent(2, 2, "k", 100, 50)
    assert run_rule_with_watchdog(str(rules_file), ev1, timeout_s=0.3)["error"] == "TIMEOUT"
    assert "boom" in run_rule_with_watchdog(str(rules_file), ev2, timeout_s=2.0)["error"]

    from cuproof.worker import RuleRunner

    slow_last = tmp_path / "slow_last.py"
    slow_last.write_text(
        textwrap.dedent(
            """
            import time, cuproof
            @cuproof.rule(when=cuproof.kernel_end("*"))
            def slow_fail(e, ctx):
                time.sleep(0.1)
                if e.event_id == 40:
                    ctx.fail_ci("last")
            """
        )
    )
    runner = RuleRunner(str(slow_last), timeout_s=2.0)
    for i in range(1, 41):
        runner.submit(TriggerEvent(i, 1, "k", 100, 50))
    reps, errs = [], []
    runner.flush_and_close(reps, errs, max_wait_s=0.3)
    assert runner.dropped_triggers > 0


def test_non_cuda_and_killed_app_save_fast(tmp_path):
    out1 = tmp_path / "noncuda.cplog"
    t0 = time.monotonic()
    r1 = _cli("run", "--out", str(out1), "--", "true")
    assert r1.returncode == 0 and out1.exists() and (time.monotonic() - t0) < 3.0
    assert read_summary(str(out1))["cupti_status"] == 0

    out2 = tmp_path / "killed.cplog"
    t0 = time.monotonic()
    r2 = _cli("run", "--out", str(out2), "--", "sh", "-c", "kill -9 $$")
    assert r2.returncode != 0 and out2.exists() and (time.monotonic() - t0) < 3.0
    assert read_summary(str(out2))["unclean_exit"] == 1

    out3 = tmp_path / "sigint.cplog"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python")
    p = subprocess.Popen(
        [sys.executable, "-m", "cuproof.cli", "run", "--out", str(out3), "--", "sleep", "5"],
        env=env,
        start_new_session=True,
    )
    time.sleep(0.4)
    os.killpg(p.pid, 2)
    rc = p.wait(timeout=5)
    assert rc == 130 and out3.exists() and read_summary(str(out3))["unclean_exit"] == 1


def test_bad_rule_exits_inconclusive(tmp_path):
    bad = tmp_path / "syntax_err.py"
    bad.write_text("def broken(:\n")
    out = tmp_path / "never.cplog"
    r = _cli("run", "--rules", str(bad), "--out", str(out), "--", "true")
    assert r.returncode == EXIT_INCONCLUSIVE

    many = tmp_path / "too_many.py"
    many.write_text(
        "import cuproof\n"
        + "\n".join(f"@cuproof.rule(when=cuproof.kernel_end('*'))\ndef r{i}(e, ctx): pass" for i in range(65))
        + "\n"
    )
    assert _cli("run", "--rules", str(many), "--out", str(out), "--", "true").returncode == EXIT_INCONCLUSIVE

    valid_rule = tmp_path / "valid.py"
    valid_rule.write_text("import cuproof\n@cuproof.rule(when=cuproof.kernel_end('*'))\ndef r(e, ctx): ctx.fail_ci()\n")
    out_nocuda = tmp_path / "nocuda_rule.cplog"
    assert _cli("run", "--rules", str(valid_rule), "--out", str(out_nocuda), "--", "true").returncode == EXIT_INCONCLUSIVE
    assert _cli("diff", str(tmp_path / "missing_a.cplog"), str(tmp_path / "missing_b.cplog"), "--ci-gate").returncode == EXIT_INCONCLUSIVE
    assert _cli("run", "--sample", "10", "--rules", str(valid_rule), "--out", str(out_nocuda), "--", "true").returncode == EXIT_INCONCLUSIVE


@pytest.mark.skipif(not BENCH_CUDA.exists(), reason="bench_cuda not built")
def test_live_gpu_edge_cases(tmp_path):
    out64 = tmp_path / "cap64.cplog"
    r64 = _cli("run", "--capacity", "64", "--out", str(out64), "--", str(BENCH_CUDA), "1000", "200")
    assert r64.returncode == 0 and out64.exists()

    fail_rule = tmp_path / "fail_rule.py"
    fail_rule.write_text(
        textwrap.dedent(
            """
            import cuproof
            @cuproof.rule(when=cuproof.kernel_end("*", where="duration_ns > 1"))
            def always_fail(e, ctx):
                ctx.fail_ci("triggered")
            """
        )
    )
    out_rec = tmp_path / "rec_rule.cplog"
    r_rec = _cli("run", "--mode", "record", "--rules", str(fail_rule), "--out", str(out_rec), "--", str(BENCH_CUDA), "2000", "200")
    assert r_rec.returncode in (1, EXIT_INCONCLUSIVE) and out_rec.exists()
    s_rec = read_summary(str(out_rec))
    assert s_rec["dropped_events"] == 0 and s_rec["event_count"] == 2100

    slow_rule = tmp_path / "slow_rule.py"
    slow_rule.write_text(
        textwrap.dedent(
            """
            import time, cuproof
            @cuproof.rule(when=cuproof.kernel_end("*", where="duration_ns > 1"))
            def slow(e, ctx):
                time.sleep(0.05)
            """
        )
    )
    out_drop = tmp_path / "drop_trig.cplog"
    r_drop = _cli("run", "--mode", "flight-recorder", "--rules", str(slow_rule), "--out", str(out_drop), "--", str(BENCH_CUDA), "2000", "200")
    assert r_drop.returncode == EXIT_INCONCLUSIVE and out_drop.exists()

    pf = tmp_path / "trace.json"
    assert _cli("export", str(out_rec), "--perfetto", str(pf)).returncode == 0
    trace = json.loads(pf.read_text())["traceEvents"]
    assert len(trace) == 2100
    assert all(ev["name"] == "work_kernel" for ev in trace)
    assert len({ev["ts"] for ev in trace}) > 1000

    out_mp = tmp_path / "mp.cplog"
    r_mp = _cli("run", "--mode", "record", "--out", str(out_mp), "--", "sh", "-c", f"{BENCH_CUDA} 1000 200 & {BENCH_CUDA} 1000 200 & wait")
    assert r_mp.returncode == 0 and out_mp.exists()
    s_mp = read_summary(str(out_mp))
    assert s_mp["multi_process_skipped"] >= 1
    assert s_mp["kernels"]["_Z11work_kernelPfi"]["count"] == 1100

    noop_rule = tmp_path / "noop_rule.py"
    noop_rule.write_text("import cuproof\n@cuproof.rule(when=cuproof.kernel_end('never_matches'))\ndef r(e, ctx): ctx.fail_ci()\n")
    out_mp_rule = tmp_path / "mp_rule.cplog"
    r_mp_rule = _cli("run", "--rules", str(noop_rule), "--out", str(out_mp_rule), "--", "sh", "-c", f"{BENCH_CUDA} 1000 200 & {BENCH_CUDA} 1000 200 & wait")
    assert r_mp_rule.returncode == EXIT_INCONCLUSIVE

    out_seq_rule = tmp_path / "seq_rule.cplog"
    r_seq_rule = _cli("run", "--rules", str(noop_rule), "--out", str(out_seq_rule), "--", "sh", "-c", f"{BENCH_CUDA} 500 200 && {BENCH_CUDA} 500 200")
    assert r_seq_rule.returncode == EXIT_INCONCLUSIVE
