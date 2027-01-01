import pytest

from cuproof.core.native import read_summary
from helpers import BENCH, cli, needs_gpu

pytestmark = needs_gpu


def _run(tmp, launches, iters, *opts):
    log = tmp / "o.cplog"
    r = cli("run", "--out", log, *opts, "--", BENCH, launches, iters, timeout=60)
    assert r.returncode == 0, r.stderr
    return read_summary(str(log))


def test_busy_app_is_throttled_to_the_budget(tmp_path):
    s = _run(tmp_path, 700000, 1, "--max-overhead-pct", "1")
    seen = sum(k["count"] for k in s["kernels"].values())
    assert s["budget_throttled_ms"] > 500 and 0.5 < s["effective_sample_pct"] < 70
    assert 0 < seen < 0.7 * 700100
    assert s["cupti_dropped"] == s["cupti_missing_buffers"] == s["dropped_events"] == 0


def test_quiet_app_keeps_full_recording(tmp_path):
    s = _run(tmp_path, 2000, 60000, "--max-overhead-pct", "5")
    assert s["budget_throttled_ms"] == 0 and s["effective_sample_pct"] == 100.0
    assert sum(k["count"] for k in s["kernels"].values()) == 2100


def test_no_budget_means_no_throttling(tmp_path):
    s = _run(tmp_path, 20000, 1)
    assert s["budget_throttled_ms"] == 0 and s["effective_sample_pct"] == 100.0


@pytest.mark.parametrize("opts", [("--max-overhead-pct", "-1"), ("--max-overhead-pct", "1", "--sample", "50"), ("--max-overhead-pct", "1", "--rules", "r.py")])
def test_conflicting_options_are_refused(tmp_path, opts):
    r = cli("run", "--out", tmp_path / "x.cplog", *opts, "--", BENCH, 1, 1)
    assert r.returncode == 2 and "--max-overhead-pct" in r.stderr
