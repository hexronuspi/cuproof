import json
import signal
import sys
import types

import pytest

from cuproof.memory import memory_history, vram
from cuproof.core.events import ALLOC, FREE, TELEMETRY
from cuproof.memory.vram import VramTracker
from helpers import ROOT, cli, needs_gpu

MIB = 1 << 20
NAMES = ["", "mem:driver", "mem:torch", "mem:oom", "mem:allocated", "mem:reserved", "h.0.attn @ m.py:7", "h.1.mlp", "<script>"]


class FakeRing:
    def __init__(self):
        self.rows, self.lost = [], 0

    def add(self, kind, name, corr=0, layer="", index=0, size=0, ts=0, step=1):
        self.rows.append(vram._REC.pack(0, ts, corr, NAMES.index(name), step, NAMES.index(layer), 0, index // 64, 0, 0, 0, kind, 0, size // 64))
        return self

    def cuproof_ring_peek_telemetry(self, _h, _cursor, lost, buf, n):
        lost.value, out, self.rows = self.lost, self.rows[:n], self.rows[n:]
        buf[: len(out) * vram._REC.size] = b"".join(out)
        return len(out)

    def cuproof_ring_name(self, _h, nid, raw, _n):
        raw.value = NAMES[nid].encode()
        return len(NAMES[nid])


def test_driver_blocks_become_a_report_at_the_moment_of_failure():
    ring = FakeRing()
    ring.add(ALLOC, "mem:driver", 1, "h.0.attn @ m.py:7", size=30 * MIB, ts=10).add(ALLOC, "mem:driver", 2, "h.1.mlp", size=50 * MIB, ts=20)
    ring.add(ALLOC, "mem:driver", 3, size=5 * MIB, ts=25).add(FREE, "mem:driver", 3, ts=30).add(FREE, "mem:driver", 99, ts=30)
    ring.add(TELEMETRY, "mem:oom", 40 * MIB, "h.1.mlp", index=20 * MIB, size=110 * MIB, ts=40, step=9)
    ring.add(FREE, "mem:driver", 1, ts=50).add(FREE, "mem:driver", 2, ts=60)
    t = VramTracker(ring, None)
    assert t.poll()
    r = t.report
    assert (r["cause"], r["requested_bytes"], r["layer"], r["step"]) == ("capacity", 40 * MIB, "h.1.mlp", 9)
    assert (r["reserved_bytes"], r["allocated_bytes"], r["outside_process_bytes"], r["live_blocks"]) == (80 * MIB, 80 * MIB, 10 * MIB, 2)
    assert r["top"][1] == {"bytes": 30 * MIB, "layer": "h.0.attn", "source": "m.py:7", "step": 1}
    assert [b for _, b in r["timeline"]["reserved"]] == [30 * MIB, 80 * MIB, 85 * MIB, 80 * MIB]
    assert t.reserved == 0 and not t.live and not r["recovered"]
    ring.add(ALLOC, "mem:driver", 5, size=40 * MIB)
    assert t.poll() and r["recovered"]


def test_tensor_history_exposes_fragmentation():
    ring = FakeRing()
    ring.add(ALLOC, "mem:driver", 1, size=100 * MIB).add(TELEMETRY, "mem:reserved", size=100 * MIB, ts=1).add(TELEMETRY, "mem:allocated", size=60 * MIB, ts=2)
    ring.add(ALLOC, "mem:torch", 7, "h.0.attn @ m.py:7", size=60 * MIB).add(TELEMETRY, "mem:oom", 30 * MIB, index=5 * MIB, size=128 * MIB, ts=3)
    t = VramTracker(ring, None)
    t.poll()
    assert (t.report["cause"], t.report["fragmentation_bytes"], t.report["granularity"]) == ("fragmentation", 40 * MIB, "tensor")
    ring.add(TELEMETRY, "mem:oom", 30 * MIB)
    t.poll()
    assert t.report["oom_count"] == 2 and t.report["granularity"] == "driver"


def test_live_table_and_timeline_stay_bounded(monkeypatch):
    monkeypatch.setattr(vram, "_MAX_LIVE", 100)
    monkeypatch.setattr(vram, "_MAX_SAMPLES", 64)
    ring = FakeRing()
    for i in range(1000):
        ring.add(ALLOC, "mem:driver", i + 1, size=64, ts=i)
    ring.lost = 3
    ring.add(TELEMETRY, "mem:oom", 64)
    t = VramTracker(ring, None)
    t.poll()
    assert len(t.live) == 100 and len(t.timeline) < 64
    assert t.report["untracked_blocks"] == 900 and t.report["partial_history"] and t.report["reserved_bytes"] == 6_400


def test_torch_snapshot_is_tagged_with_layer_and_call_site(monkeypatch):
    sent = []
    monkeypatch.setattr(memory_history, "find_emitter", lambda: lambda kind, name, rows: sent.append((kind, name, rows)))
    monkeypatch.setattr(memory_history, "clock_shift", lambda: 0)
    tr = types.SimpleNamespace(_set_layer_id=None, _cur_step=lambda: 4, _layer_names={0: "", 1: "h.0", 2: "h.1"}, current_layer=lambda: (2, "h.1"))
    h = memory_history.MemoryHistory(tr)
    h._marks.extend([(100, 1, 3), (200, 2, 4)])
    frames = [{"filename": "/x/torch/nn/linear.py", "line": 1, "name": "f"}, {"filename": "model.py", "line": 12, "name": "forward"}]
    block = lambda addr, size, state="active_allocated": {"address": addr, "size": size, "state": state, "frames": frames}
    trace = lambda action, addr, size, us: {"action": action, "addr": addr, "size": size, "time_us": us, "frames": []}
    snap = {
        "segments": [{"device": 0, "total_size": 64 * 100, "blocks": [block(1, 640), block(2, 1280), block(3, 64, "inactive")]}, {"device": 1, "total_size": 9, "blocks": []}],
        "device_traces": [[trace("segment_alloc", 1, 6400, 90), trace("alloc", 1, 640, 150), trace("alloc", 3, 64, 160), trace("free_completed", 3, 64, 170), trace("alloc", 2, 1280, 250)]],
    }
    h.publish(snap, 0, 4096, 1 << 20, 1 << 10)
    by = {name: rows for _, name, rows in sent}
    assert [r[5] * 64 for r in by["mem:allocated"]] == [640, 704, 640, 1920, 1920] and [r[5] * 64 for r in by["mem:reserved"]] == [6400, 6400]
    assert [(r[1], r[2], r[3], r[5]) for r in by["mem:torch"]] == [(2, 4, "h.1 @ model.py:12", 20), (1, 3, "h.0 @ model.py:12", 10)]
    assert by["mem:oom"] == [(0, 4096, 4, "h.1", 16, 16384)]


@needs_gpu
@pytest.mark.parametrize("mode", ["record", "flight-recorder"])
def test_failed_allocation_leaves_a_report_even_if_the_app_is_killed(tmp_path, mode):
    app = tmp_path / "app.py"
    app.write_text(
        "import ctypes, os, signal, time\nfrom cuda_app import Gpu\nfrom cuproof.torch_hook import TorchTracker\n"
        "g, t, p = Gpu(), TorchTracker(), ctypes.c_uint64()\n"
        "with t.step(3):\n"
        "    for name, mb in (('h.0.attn', 8), ('h.0.mlp', 16)):\n"
        "        with t.layer(name): g.call('cuMemAlloc_v2', ctypes.byref(p), ctypes.c_size_t(mb << 20))\n"
        "    g.scale(); g.sync()\n"
        "    with t.layer('h.1.attn'): rc = g.cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(1 << 40))\n"
        "assert rc == 2\ntime.sleep(0.3)\nos.kill(os.getpid(), signal.SIGKILL)\n"
    )
    log = tmp_path / "t.cplog"
    r = cli("run", "--mode", mode, "--out", log, "--report", tmp_path / "r.json", "--", sys.executable, app, PYTHONPATH=f"{ROOT}/python:{ROOT}/tests/python")
    rep = json.loads((tmp_path / "t.cplog.oom_report.json").read_text())
    assert (rep["requested_bytes"], rep["layer"], rep["step"], rep["cause"]) == (1 << 40, "h.1.attn", 3, "capacity")
    assert [(t["layer"], t["bytes"], t["step"]) for t in rep["top"][:2]] == [("h.0.mlp", 16 * MIB, 3), ("h.0.attn", 8 * MIB, 3)]
    assert 0 < rep["device_free_bytes"] < rep["device_total_bytes"] and rep["reserved_bytes"] >= 24 * MIB
    assert "GPU out of memory" in r.stderr
    assert json.loads((tmp_path / "r.json").read_text())["reports"][0]["cause"] == "capacity"
