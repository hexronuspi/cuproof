from collections import defaultdict
import ctypes
import json
import os
from pathlib import Path
import struct

from ..core.events import ALLOC, FREE, TELEMETRY

_REC = struct.Struct("<QQQIIIIIIIHHII")
_BATCH = 4096
_MAX_LIVE, _MAX_SAMPLES = 1 << 16, 4096
BLOCK = 64


class VramTracker:
    def __init__(self, c, handle, partial: bool = False):
        self._c, self._handle, self._partial = c, handle, partial
        self._cursor, self._lost = ctypes.c_uint64(0), ctypes.c_uint64(0)
        self._buf = (ctypes.c_ubyte * (_BATCH * _REC.size))()
        self._bmv = memoryview(self._buf)
        self._name_buf = ctypes.create_string_buffer(4096)
        self._peek_fn = c.cuproof_ring_peek_telemetry
        self._names: dict[int, str] = {0: ""}
        self.live: dict[int, tuple[int, int, int]] = {}
        self.untracked = self.reserved = self.oom_count = 0
        self.timeline: list[tuple[int, int]] = []
        self._tensors: list[tuple[int, int, int]] = []
        self._torch: dict[str, list[tuple[int, int]]] = {"mem:allocated": [], "mem:reserved": []}
        self.report: dict | None = None

    def _name(self, nid: int) -> str:
        name = self._names.get(nid)
        if name is None:
            size = self._c.cuproof_ring_name(self._handle, nid, self._name_buf, 4096)
            name = self._name_buf.raw[:size].decode(errors="replace")
            self._names[nid] = name
        return name

    def poll(self) -> bool:
        changed = False
        peek = self._peek_fn
        unpack = _REC.iter_unpack
        rec_sz = _REC.size
        bmv = self._bmv
        while n := peek(self._handle, self._cursor, self._lost, self._buf, _BATCH):
            for rec in unpack(bmv[: n * rec_sz]):
                changed = self._apply(rec) or changed
        return changed

    def _apply(self, rec) -> bool:
        _, ts, corr, nid, step, layer, _, index, _, _, _, kind, _, value = rec
        name = self._name(nid)
        if name == "mem:torch":
            self._tensors.append((value * BLOCK, layer, step))
        elif name in self._torch:
            pts = self._torch[name]
            pts.append((ts, value * BLOCK))
            if len(pts) >= _MAX_SAMPLES:
                self._torch[name] = [pts[i] if pts[i][1] >= pts[i + 1][1] else pts[i + 1] for i in range(0, len(pts) - 1, 2)]
        elif name == "mem:oom" and kind == TELEMETRY:
            self.oom_count += 1
            self.report = self._build(ts, corr, step, layer, index * BLOCK, value * BLOCK)
            self._tensors.clear()
            for pts in self._torch.values():
                pts.clear()
            return True
        elif kind == ALLOC:
            sz = value * BLOCK
            if corr in self.live:
                self.reserved -= self.live[corr][0]
                self.live[corr] = (sz, layer, step)
                self.reserved += sz
            elif len(self.live) < _MAX_LIVE:
                self.live[corr] = (sz, layer, step)
                self.reserved += sz
            else:
                self.untracked += 1
            self._sample(ts)
            if self.report and not self.report["recovered"] and sz >= self.report["requested_bytes"]:
                return self.report.update(recovered=True) is None
        elif kind == FREE and corr in self.live:
            self.reserved -= self.live.pop(corr)[0]
            self._sample(ts)
        return False

    def _sample(self, ts: int) -> None:
        tl = self.timeline
        tl.append((ts, self.reserved))
        if len(tl) >= _MAX_SAMPLES:
            self.timeline = [tl[i] if tl[i][1] >= tl[i + 1][1] else tl[i + 1] for i in range(0, len(tl) - 1, 2)]

    def _build(self, ts: int, requested: int, step: int, layer: int, free: int, total: int) -> dict:
        tensors = self._tensors or list(self.live.values())
        allocated = sum(b for b, _, _ in tensors)
        reserved = max(self.reserved, self._torch["mem:reserved"][-1][1] if self._torch["mem:reserved"] else 0, allocated)
        frag = reserved - allocated
        by_layer, blocks = defaultdict(int), defaultdict(int)
        for b, lid, _ in tensors:
            tag = self._name(lid).partition(" @ ")[0] or "(untagged)"
            by_layer[tag] += b
            blocks[tag] += 1

        def row(b, lid, st):
            tag, _, source = self._name(lid).partition(" @ ")
            return {"bytes": b, "layer": tag, "source": source, "step": st}

        return {
            "cause": "fragmentation" if free + frag >= requested > free else "capacity",
            "requested_bytes": requested,
            "step": step,
            "layer": self._name(layer),
            "device_free_bytes": free,
            "device_total_bytes": total,
            "reserved_bytes": reserved,
            "allocated_bytes": allocated,
            "fragmentation_bytes": frag,
            "outside_process_bytes": max(0, total - free - reserved),
            "granularity": "tensor" if self._tensors else "driver",
            "live_blocks": len(tensors),
            "untracked_blocks": self.untracked,
            "lost_events": self._lost.value,
            "partial_history": self._partial or self._lost.value > 0,
            "recovered": False,
            "oom_count": self.oom_count,
            "by_layer": [{"layer": k, "bytes": v, "blocks": blocks[k]} for k, v in sorted(by_layer.items(), key=lambda kv: -kv[1])[:200]],
            "top": [row(*t) for t in sorted(tensors, reverse=True)[:20]],
            "timeline": self._timeline(ts),
        }

    def _timeline(self, ts: int) -> dict[str, list]:
        ser = {"reserved": self._torch["mem:reserved"] or self.timeline, "allocated": self._torch["mem:allocated"]}
        return {k: [[round((t - ts) / 1e6, 3), b] for t, b in v] for k, v in ser.items() if v}


def write_report(report: dict, base: str) -> str:
    out = f"{base}.oom_report.json"
    tmp = Path(f"{out}.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, out)
    return out
