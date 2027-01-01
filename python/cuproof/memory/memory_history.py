from bisect import bisect_right
from collections import deque
import time

from ..core.events import ALLOC, TELEMETRY, blocks64, clock_shift, find_emitter

_MAX_BLOCKS, _MAX_POINTS = 4096, 512


class MemoryHistory:
    def __init__(self, tracker, max_entries: int = 100_000):
        self._tracker, self._max_entries = tracker, max_entries
        self._emit = find_emitter()
        self._marks: deque[tuple[int, int, int]] = deque(maxlen=max_entries)
        self._set = tracker._set_layer_id
        tracker._set_layer_id = self._mark

    def _mark(self, lid: int) -> None:
        self._marks.append((time.time_ns() // 1000, lid, self._tracker._cur_step()))
        if self._set is not None:
            self._set(lid)

    def start(self) -> "MemoryHistory":
        import torch

        torch.cuda.memory._record_memory_history(enabled="all", context="alloc", stacks="python", max_entries=self._max_entries)
        torch._C._cuda_attach_out_of_memory_observer(self.on_oom)
        return self

    def on_oom(self, device: int, requested: int, device_total: int, device_free: int) -> None:
        import torch

        self.publish(torch.cuda.memory._snapshot(device), device, requested, device_total, device_free)

    def _tag(self, marks: list, at: list[int], time_us: int, frames: list[dict]) -> tuple[str, int]:
        i = bisect_right(at, time_us) - 1
        lid, step = marks[i][1:] if i >= 0 else (0, 0)
        layer = self._tracker._layer_names.get(lid, "").partition(" @ ")[0]
        user = next((f for f in frames if "/torch/" not in f["filename"] and f["filename"] != "??"), None)
        return (f"{layer} @ {user['filename']}:{user['line']}" if user else layer), step

    def publish(self, snap: dict, device: int, requested: int, device_total: int, device_free: int) -> None:
        marks, shift = list(self._marks), clock_shift()
        at = [m[0] for m in marks]
        born, allocated, reserved = {}, [], []
        live = pool = 0
        for t in snap["device_traces"][device]:
            action, size = t["action"], t["size"]
            if action == "alloc":
                born[t["addr"]] = t["time_us"]
                live += size
            elif action == "free_completed":
                live -= size
            elif action in ("segment_alloc", "segment_map"):
                pool += size
            elif action in ("segment_free", "segment_unmap"):
                pool -= size
            else:
                continue
            (allocated if action in ("alloc", "free_completed") else reserved).append((t["time_us"], live, pool))
        segments = [s for s in snap["segments"] if s["device"] == device]
        blocks = [b for s in segments for b in s["blocks"] if b["state"].startswith("active")]
        now_total = sum(s["total_size"] for s in segments)
        now_live = sum(b["size"] for b in blocks)
        stamp = lambda us: us * 1000 + shift
        for name, pts, col, base in (("mem:allocated", allocated, 1, now_live - live), ("mem:reserved", reserved, 2, now_total - pool)):
            stride = max(1, -(-len(pts) // _MAX_POINTS))
            peaks = [max(pts[i : i + stride], key=lambda p: p[col]) for i in range(0, len(pts), stride)]
            peaks.append((time.time_ns() // 1000, live, pool))
            self._emit(TELEMETRY, name, [(stamp(p[0]), 0, 0, "", 0, blocks64(p[col] + base)) for p in peaks])
        rows = []
        blocks.sort(key=lambda b: -b["size"])
        for b in blocks[:_MAX_BLOCKS]:
            t = born.get(b["address"], 0)
            layer, step = self._tag(marks, at, t, b["frames"])
            rows.append((stamp(t) if t else 0, b["address"], step, layer, 0, blocks64(b["size"])))
        if rest := sum(b["size"] for b in blocks[_MAX_BLOCKS:]):
            rows.append((0, 0, 0, "(smaller blocks)", 0, blocks64(rest)))
        self._emit(ALLOC, "mem:torch", rows)
        layer = self._tracker.current_layer()[1]
        self._emit(TELEMETRY, "mem:oom", [(0, requested, self._tracker._cur_step(), layer, blocks64(device_free), blocks64(device_total))])
