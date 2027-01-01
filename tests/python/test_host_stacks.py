import ctypes
import json
import os
import subprocess
import sys
import textwrap
import time

import pytest


from cuproof.analyzers.host_bubble import correlate_host_samples
from cuproof.analysis.host_sampler import _RE_WAIT, _open, pick_tier
from cuproof.core.native import lib
from helpers import ROOT, cli, needs_gpu

MS = 1_000_000


def _sample(at, dur, top, **kw):
    return {"ts_ns": at * MS, "dur_ns": dur * MS, "stack": ["main", top], "top": top, **kw}


def test_gap_becomes_a_weighted_flamegraph():
    gap = {"start_ns": 100 * MS, "end_ns": 120 * MS, "gap_ms": 20.0, "next_kernel": "_Z9flash_fwdv"}
    samples = [
        _sample(90, 24, "DataLoader.__next__", wait="futex", off_cpu=True),
        _sample(114, 4, "tokenizer.encode"),
        _sample(118, 10, "gc"),
        _sample(80, 5, "before"),
        _sample(121, 5, "after"),
    ]
    node = correlate_host_samples([gap], samples)[0]
    assert node.summary == "GPU idle 20.0 ms before flash_fwd: 70% DataLoader.__next__ (futex), 20% tokenizer.encode, 10% gc"
    assert node.evidence["flamegraph"] == {"main;DataLoader.__next__;futex": 70.0, "main;tokenizer.encode": 20.0, "main;gc": 10.0}
    assert "no host samples" in correlate_host_samples([gap], [])[0].summary


@pytest.mark.parametrize("wchan,name", [("futex_do_wait", "futex"), ("do_epoll_wait", "epoll"), ("hrtimer_nanosleep", "hrtimer_nanosleep"), ("pipe_read", "pipe_read"), ("do_poll", "poll")])
def test_wait_names(wchan, name):
    assert _RE_WAIT.match(wchan).group(1) == name


def test_perf_refusal_is_reported_and_auto_falls_back():
    handle, err = _open(os.getpid(), "perf")
    if handle:
        lib().cuproof_host_sampler_close(handle)
        assert pick_tier("auto") == "perf"
        return
    assert err in (1, 13) and pick_tier("auto") == "poll"
    with pytest.raises(PermissionError, match="perf_event_paranoid"):
        pick_tier("perf")


def test_perf_stacks_resolve_native_symbols(tmp_path):
    try:
        pick_tier("perf")
    except PermissionError as exc:
        pytest.skip(str(exc))
    src = tmp_path / "spin.c"
    src.write_text("volatile long x; __attribute__((noinline)) void hot_loop(void){for(;;)x++;}\nint main(){hot_loop();}\n")
    subprocess.run(["cc", "-O1", "-fno-omit-frame-pointer", src, "-o", tmp_path / "spin"], check=True)
    p = subprocess.Popen([tmp_path / "spin"])
    try:
        handle, err = _open(p.pid, "perf")
        assert handle, os.strerror(err)
        time.sleep(0.5)
        ptr = lib().cuproof_host_sampler_drain(handle, 0)
        got = json.loads(ctypes.string_at(ptr))
        lib().cuproof_free_str(ptr)
        lib().cuproof_host_sampler_close(handle)
    finally:
        p.kill()
        p.wait()
    assert len(got) > 20 and sum(s["stack"][-1] == "hot_loop" for s in got) > 0.9 * len(got)


@needs_gpu
@pytest.mark.skipif(sys.version_info < (3, 14), reason="remote unwinding needs 3.14")
def test_idle_gap_names_the_python_function(tmp_path):
    app = tmp_path / "loader.py"
    app.write_text(textwrap.dedent("""
        import threading, time
        import cuda_app
        gpu = cuda_app.Gpu()
        def fetch_batch():
            threading.Event().wait(0.09)
        def tokenize():
            end = time.monotonic() + 0.03
            while time.monotonic() < end:
                pass
        time.sleep(0.5)
        for _ in range(4):
            gpu.scale(); gpu.sync()
            fetch_batch()
            tokenize()
        gpu.scale(); gpu.sync()
    """))
    log = tmp_path / "h.cplog"
    r = cli("run", "--mode", "record", "--out", log, "--", sys.executable, app, PYTHONPATH=f"{ROOT}/python:{ROOT}/tests/python")
    assert r.returncode == 0, r.stderr
    causes = [c for c in json.loads(cli("explain", log, "--analyzers", "host_bubble").stdout)["causes"]]
    assert len(causes) == 4, causes
    for c in causes:
        top = c["evidence"]["top"]
        assert c["summary"].startswith("GPU idle 1") and "before scale_kernel<float>" in c["summary"]
        assert 60 < top["loader.py:fetch_batch (futex)"] < 88 and 12 < sum(v for k, v in top.items() if "tokenize" in k) < 40, top


@needs_gpu
def test_host_stacks_can_be_turned_off(tmp_path):
    log = tmp_path / "o.cplog"
    assert cli("run", "--out", log, "--host-stacks", "off", "--", sys.executable, "-c", "import time; time.sleep(0.2)").returncode == 0
    assert not (tmp_path / "o.cplog.host_samples.json").exists()
