import atexit
import ctypes
import json
import os
from pathlib import Path
import time

from ..core.native import find_lib, lib, open_own_ring

DTYPES = {
    "torch.float32": 0,
    "torch.float16": 1,
    "torch.bfloat16": 2,
    "torch.float8_e4m3fn": 3,
    "torch.float8_e5m2": 5,
}
KINDS = ("non_finite", "saturated", "underflow")


class FiniteProbe:
    def __init__(self):
        c = ctypes.CDLL(str(find_lib("libcuproof_finite.so")))
        c.cuproof_finite_check.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p]
        c.cuproof_finite_poll.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
        c.cuproof_finite_poll.restype = ctypes.c_int
        self._c, self._out, self.tags = c, (ctypes.c_uint32 * len(KINDS))(), [""]
        self._ids: dict[str, int] = {}

    def check(self, name: str, ptr: int, numel: int, dtype: int, device: int = 0, stream: int = 0) -> None:
        tag = self._ids.get(name)
        if tag is None:
            tag = self._ids[name] = len(self.tags)
            self.tags.append(name)
        if rc := self._c.cuproof_finite_check(ptr, numel, dtype, tag, device, stream):
            raise RuntimeError(f"finite probe failed on {name}: CUDA error {rc}")

    def poll(self) -> dict[str, str]:
        if self._c.cuproof_finite_poll(self._out) != 0:
            return {}
        return {kind: self.tags[tag] for kind, tag in zip(KINDS, self._out) if 0 < tag < len(self.tags)}


class FiniteWatchdog:
    def __init__(self, tracker, every: int = 1, checkpoints=None, capture_out: str | None = None, on_nan=None, max_bytes: int = 256 << 20):
        self.tracker, self.every, self.checkpoints = tracker, max(1, every), checkpoints
        self.capture_out, self.on_nan, self.max_bytes = capture_out, on_nan, max_bytes
        self.probe, self.handles = FiniteProbe(), []
        self.fp8_range: dict[str, str] = {}
        self.event: dict | None = None
        self._depth = self._calls = 0
        self._names: dict[int, str] = {}
        self._armed = ""

    def install(self) -> "FiniteWatchdog":
        from torch.nn.modules import module
        from torch.optim import optimizer

        self.handles += [
            module.register_module_forward_pre_hook(self._enter),
            module.register_module_forward_hook(self._leave, always_call=True),
            optimizer.register_optimizer_step_pre_hook(self._gradients),
        ]
        atexit.register(self.poll)
        return self

    def _check(self, name: str, obj) -> None:
        if isinstance(obj, dict):
            obj = tuple(obj.values())
        if isinstance(obj, (tuple, list)):
            for x in obj:
                self._check(name, x)
            return
        dtype = DTYPES.get(str(getattr(obj, "dtype", "")))
        if dtype is None or not obj.is_cuda or not obj.numel():
            return
        import torch

        obj = obj.detach().contiguous()
        self.probe.check(name, obj.data_ptr(), obj.numel(), dtype, obj.device.index, torch.cuda.current_stream(obj.device).cuda_stream)

    def _enter(self, mod, _inputs) -> None:
        if self._depth == 0:
            self._calls += 1
            if self._calls == 1 or id(mod) not in self._names:
                self._names.update({id(m): name or type(m).__name__ for name, m in mod.named_modules()})
                self._names.update({id(p): name for name, p in mod.named_parameters()})
            self.poll()
        self._depth += 1
        if self.capture_out and self.event and not self._armed and self._names.get(id(mod)) == self.event["module"]:
            self._arm()

    def _leave(self, mod, _inputs, out) -> None:
        self._depth = max(0, self._depth - 1)
        if self._calls % self.every == 0 and self.event is None and (next(mod.children(), None) is None or not self._depth):
            self._check(self._names.get(id(mod), type(mod).__name__), out)

    def _gradients(self, opt, _args, _kwargs) -> None:
        if self._calls % self.every == 0 and self.event is None:
            for group in opt.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        self._check(f"{self._names.get(id(p), 'param')}.grad", p.grad)

    def poll(self) -> dict | None:
        hits = self.probe.poll()
        self.fp8_range.update({k: v for k, v in hits.items() if k != "non_finite"})
        if self._armed and self._capture_ready():
            self._package()
        if "non_finite" not in hits or self.event is not None:
            return None
        step = self.tracker._cur_step()
        self.event = {"module": hits["non_finite"], "detected_at_step": step, "forward_call": self._calls, "ts": time.time(), "has_nan": True, "capture_bundle": None}
        if self.checkpoints is not None:
            ck = self.checkpoints.latest_step_before(max(0, step - self.every)) if hasattr(self.checkpoints, "latest_step_before") else None
            if ck is None and not hasattr(self.checkpoints, "latest_step_before"):
                res = self.checkpoints.latest_before(max(0, step - self.every))
                ck = res[0] if res else None
            if ck is not None:
                self.event["checkpoint_step"] = ck
        self.tracker.nan_events.append(self.event)
        self.tracker.report_loss(step, float("nan"))
        self._write()
        if self.on_nan is not None:
            self.on_nan(self.event)
        return self.event

    def _write(self) -> None:
        if self.tracker.out_dir:
            self.tracker.out_dir.mkdir(parents=True, exist_ok=True)
            (self.tracker.out_dir / "nan_watchdog.json").write_text(json.dumps({"event": self.event, "fp8_range": self.fp8_range}, indent=2) + "\n")

    def _capture_ready(self) -> bool:
        c, shm = lib(), os.environ.get("CUPROOF_SHM")
        ring = open_own_ring(c, shm) if shm else None
        if not ring:
            return Path(self._armed).exists()
        try:
            return bool(c.cuproof_ring_take_capture_ready(ring)) and Path(self._armed).exists()
        finally:
            c.cuproof_ring_close(ring)

    def _arm(self) -> None:
        c, shm = lib(), os.environ.get("CUPROOF_SHM")
        ring = open_own_ring(c, shm) if shm else None
        if ring:
            try:
                self._armed = f"{self.capture_out}.rawcap"
                c.cuproof_ring_arm_capture(ring, b"*", 1000, 0, self.max_bytes, self._armed.encode())
                if self.tracker._poll_capture is not None:
                    self.tracker._poll_capture()
            finally:
                c.cuproof_ring_close(ring)

    def _package(self) -> None:
        key = os.environ.get("CUPROOF_BUNDLE_KEY", "")
        rc = lib().cuproof_package_raw_capture(self._armed.encode(), self.capture_out.encode(), key.encode() or None, 0)
        Path(self._armed).unlink(missing_ok=True)
        self._armed = ""
        if rc:
            raise RuntimeError(f"failed to package {self.capture_out}")
        self.event["capture_bundle"], self.capture_out = self.capture_out, None
        self._write()
