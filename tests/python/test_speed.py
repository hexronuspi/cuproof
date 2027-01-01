import random
from statistics import median
import subprocess
import time

import pytest

from cuproof.analysis.diff import diff_groups
from cuproof.gpu.numerical import trace_backward_taint
from cuproof.gpu.verify import run_replay
from helpers import BENCH, BUILD, FAULT, cli, needs_gpu, run_rules

pytestmark = pytest.mark.speed


def _us(out):
    return float(out.split("us_per_kernel=")[1].split()[0])


def _report(record_property, **kw):
    print(kw)
    for k, v in kw.items():
        record_property(k, v)


@needs_gpu
@pytest.mark.parametrize("target_us,limit_pct", [(100, 3), (14, 20), (1.5, 75)])
def test_recorder_overhead(tmp_path, record_property, target_us, limit_pct):
    raw = lambda n, it: _us(subprocess.run([BENCH, str(n), str(it)], capture_output=True, text=True, check=True).stdout)
    iters = 200 if target_us < 2 else int(20000 * target_us / raw(2000, 20000))
    n = int(250000 / target_us)
    raw(n, iters)
    pairs = [(raw(n, iters), _us(cli("run", "--out", tmp_path / "o.cplog", "--", BENCH, n, iters).stdout)) for _ in range(7)]
    pct = median((b / a - 1) * 100 for a, b in pairs)
    _report(record_property, base_us=round(median(a for a, _ in pairs), 2), overhead_pct=round(pct, 1))
    assert pct <= limit_pct


def test_fast_path_under_100ns():
    assert min(subprocess.run([str(BUILD / "bench_overhead")]).returncode for _ in range(3)) == 0


@needs_gpu
def test_100k_kernels_per_second_without_drops(tmp_path, record_property):
    from cuproof.core.native import read_summary

    r = cli("run", "--mode", "record", "--out", tmp_path / "d.cplog", "--", BENCH, 500000, 1)
    s = read_summary(str(tmp_path / "d.cplog"))
    _report(record_property, kernels_per_s=int(1e6 / _us(r.stdout)))
    assert 1e6 / _us(r.stdout) > 100000 and s["event_count"] == 500100
    assert s["dropped_events"] == s["cupti_dropped"] == 0


@needs_gpu
def test_replay_timing_is_repeatable(tmp_path, record_property):
    b = tmp_path / "k.cprepro"
    cli("run", "--out", tmp_path / "k.cplog", "--capture-kernel", "*", "--capture-out", b, "--", BENCH, 10, 20000)
    a, c = (run_replay(str(b), trials=40)["p50_ns"] for _ in range(2))
    _report(record_property, p50_a=a, p50_b=c)
    assert abs(a - c) / a < 0.05


@needs_gpu
def test_trigger_reaches_rule_while_app_runs(tmp_path, record_property):
    rules = """
        @cuproof.rule(when=cuproof.kernel_end("*", where="duration_ns > 200000"))
        def r(e, ctx): ctx.emit_report(t=time.time())
    """
    t0 = time.time()
    _, rep, _ = run_rules(tmp_path, rules, FAULT, "mixed", 3000)
    first = rep["reports"][0]["t"] - t0
    _report(record_property, first_report_s=round(first, 2))
    assert first < 2.0


def test_offline_analysis_scales(record_property):
    rng = random.Random(1)
    runs = [{"cupti_status": 1, "env": {}, "kernels": {f"k{i}": {"p50_ns": 1000 + rng.random(), "count": 9} for i in range(2000)}} for _ in range(10)]
    ev = [{"event_id": i, "inputs": [i % 64], "outputs": [(i + 1) % 64], "has_nan": i > 10} for i in range(20000)]
    t0 = time.perf_counter()
    assert diff_groups(runs[:5], runs[5:]).status == "PASS"
    t1 = time.perf_counter()
    assert trace_backward_taint(ev, 19999)["patient_zero"]["event_id"] == 11
    t2 = time.perf_counter()
    _report(record_property, diff_s=round(t1 - t0, 2), taint_20k_s=round(t2 - t1, 2))
    assert t1 - t0 < 5 and t2 - t1 < 2


def test_wrapper_startup(tmp_path, record_property):
    t = []
    for _ in range(3):
        t0 = time.perf_counter()
        assert cli("run", "--out", tmp_path / "s.cplog", "--", "true").returncode == 0
        t.append(time.perf_counter() - t0)
    _report(record_property, startup_s=round(min(t), 2))
    assert min(t) < 1.5
