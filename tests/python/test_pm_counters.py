import json

import pytest

from cuproof import RuleContext
from cuproof.analyzers.roofline import roofline_analyzer
from cuproof.analysis.pm_counters import classify, correlate, describe_error

from helpers import BENCH, cli, needs_gpu

MS = 1_000_000


def kernel(name, start, dur, dev=0):
    return {"kind": 1, "kernel": name, "timestamp_ns": start, "duration_ns": dur, "device_id": dev, "correlation_id": 0, "stream_id": 0}


def sample(metric, start, value, dev=0, width=MS):
    return {"kind": 2, "kernel": f"pm:{metric}", "timestamp_ns": start, "duration_ns": int(value * 1000), "device_id": 0, "correlation_id": start + width, "stream_id": dev}


def windows(start, n, dev=0, **values):
    return [sample(m, start + i * MS, v, dev) for i in range(n) for m, v in values.items()]


@pytest.mark.parametrize(
    "counters, bound",
    [
        ({"sm_pct": 90.0, "dram_pct": 20.0}, "COMPUTE_BOUND"),
        ({"sm_pct": 5.0, "tensor_pct": 80.0, "dram_pct": 40.0}, "COMPUTE_BOUND"),
        ({"sm_pct": 20.0, "dram_pct": 85.0, "l2_hit_pct": 70.0}, "MEMORY_BOUND"),
        ({"sm_pct": 60.0, "dram_pct": 55.0, "l2_hit_pct": 12.0}, "L2_THRASHING"),
        ({"sm_pct": 70.0, "dram_pct": 10.0, "tensor_pct": 12.0}, "TENSOR_CORE_UNDERUTILIZED"),
        ({"sm_pct": 70.0, "dram_pct": 10.0, "tensor_pct": 0.0}, "COMPUTE_BOUND"),
        ({"sm_pct": 2.0, "dram_pct": 1.0}, "UNDERUTILIZED"),
    ],
)
def test_bound_classification(counters, bound):
    assert classify(counters) == bound


def test_samples_go_to_the_kernel_that_ran_in_the_window():
    ev = [kernel("copy", 0, 10 * MS), kernel("matmul", 10 * MS, 10 * MS)]
    ev += windows(0, 10, dram__throughput=90, sm__inst_executed_realtime=10)
    ev += windows(10 * MS, 10, dram__throughput=5, sm__inst_executed_realtime=20, sm__pipe_tensor_cycles_active_realtime=88)
    res = correlate(reversed(ev))
    assert res["samples"] == 20 and res["errors"] == []
    assert res["kernels"]["copy"]["bound"] == "MEMORY_BOUND" and res["kernels"]["copy"]["dram_pct"] == 90
    assert res["kernels"]["matmul"]["bound"] == "COMPUTE_BOUND" and res["kernels"]["matmul"]["samples"] == 10


def test_idle_and_mixed_windows_are_left_out():
    ev = [kernel("tail", 0, MS // 2)] + windows(0, 1, dram__throughput=50)
    ev += [kernel(n, 5 * MS, MS) for n in ("a", "b", "c")] + windows(5 * MS, 1, dram__throughput=50)
    assert correlate(ev)["kernels"] == {}


def test_repeated_short_launches_add_up_and_devices_stay_apart():
    ev = [kernel("tiny", i * MS // 100, MS // 100) for i in range(500)] + [kernel("other", 0, 5 * MS, dev=1)]
    ev += windows(0, 5, dram__throughput=60) + windows(0, 5, dev=1, dram__throughput=20)
    k = correlate(ev)["kernels"]
    assert (k["tiny"]["dram_pct"], k["other"]["dram_pct"]) == (60, 20)
    assert k["tiny"]["samples"] == 5 and k["tiny"]["enough_samples"]


def test_roofline_uses_counters_without_ncu(monkeypatch):
    monkeypatch.setenv("PATH", "")
    pm = correlate([kernel("k", 0, 10 * MS)] + windows(0, 10, dram__throughput=90, sm__throughput=30))["kernels"]
    ctx = RuleContext(summary={"kernels": {"k": {"sum_ns": 10 * MS, "p50_ns": MS, "count": 10}, "unseen": {"sum_ns": MS, "p50_ns": MS, "count": 1}}, "pm_counters": pm}, baseline={})
    hit, miss = roofline_analyzer(None, ctx)
    assert hit.confidence == "CONFIRMED" and hit.evidence["bound"] == "MEMORY_BOUND" and "dram_pct=90.0" in hit.summary
    assert miss.confidence == "SUSPECTED" and miss.evidence["bound"] == "NEEDS_COUNTERS"


def test_errors_are_described():
    ev = {**kernel("pm:error:availability", 0, 35), "kind": 2}
    assert "NVreg_RestrictProfilingToAdminUsers=0" in correlate([ev])["errors"][0]
    assert "12.6" in describe_error("cupti_too_old", 27)


@needs_gpu
def test_run_gives_samples_or_says_why_not(tmp_path):
    log = tmp_path / "t.cplog"
    r = cli("run", "--pm-sampling", "--out", log, "--", BENCH)
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "t.cplog.counters.json").read_text())
    x = cli("explain", log, "--hardware-counters", "--analyzers", "roofline")
    if res["errors"]:
        assert "PM sampling" in r.stderr and "CUPTI error 0" not in r.stderr and x.returncode != 0 and "PM sampling" in x.stderr
    else:
        assert res["samples"] > 0 and res["kernels"] and "CONFIRMED" in x.stdout
    assert cli("run", "--out", log, "--", BENCH).returncode == 0
    assert not (tmp_path / "t.cplog.counters.json").exists()


def test_rate_limits(tmp_path):
    r = cli("run", "--pm-sampling", "--pm-sampling-hz", 9000, "--out", tmp_path / "x", "--", "true")
    assert r.returncode != 0 and "between 1000 and 5000" in r.stderr


@pytest.mark.parametrize("flag", ["--pm-sampling", "--parallelism", "--max-overhead-pct=1", "--nan-probe-every=1", "--host-stacks=off"])
def test_agent_refuses_options_that_only_work_inside_the_app(flag):
    r = cli("agent", flag)
    assert r.returncode == 2 and "unrecognized arguments" in r.stderr
