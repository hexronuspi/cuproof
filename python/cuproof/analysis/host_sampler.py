from collections import deque
import ctypes
import json
import os
from pathlib import Path
import re
import sysconfig
import threading
import time

from ..core.native import lib

HZ, POLL_S, MAX_SAMPLES = 99, 0.01, 65536
_RE_WAIT = re.compile(r"^(?:__)?(?:do_)?(.*?)(?:_do)?(?:_wait.*|_sleep.*)?$")
_STDLIB = sysconfig.get_path("stdlib")


def _open(pid: int, tier: str) -> tuple[int | None, int]:
    err = ctypes.c_int(0)
    return lib().cuproof_host_sampler_open(pid, HZ, tier == "ebpf", ctypes.byref(err)), err.value


def pick_tier(want: str) -> str:
    if want not in ("auto", "perf"):
        return want
    handle, err = _open(os.getpid(), "perf")
    if handle:
        lib().cuproof_host_sampler_close(handle)
        return "perf"
    if want == "perf":
        raise PermissionError(err, f"perf_event_open: {os.strerror(err)}; lower kernel.perf_event_paranoid to 2 or grant CAP_PERFMON")
    return "poll"


class _Python:
    def __init__(self, pid: int):
        self._pid, self._unwinder, self._retry = pid, None, 0.0
        try:
            from _remote_debugging import RemoteUnwinder
        except ImportError:
            RemoteUnwinder = None
        self._open = RemoteUnwinder

    def frames(self) -> list:
        now = time.monotonic()
        try:
            if self._unwinder is None:
                if self._open is None or now < self._retry:
                    return []
                self._retry = now + 0.25
                if "python" not in os.path.basename(os.readlink(f"/proc/{self._pid}/exe")):
                    return []
                self._unwinder = self._open(self._pid, all_threads=True)
            threads = self._unwinder.get_stack_trace()
        except (RuntimeError, OSError, ValueError, UnicodeDecodeError):
            return []
        return next((t.frame_info for t in threads if t.thread_id == self._pid), [])


class HostSampler:
    def __init__(self, pid: int, shm: str, tier: str):
        self._pid, self._shm, self._tier = pid, shm, tier
        self._samples: deque[dict] = deque(maxlen=MAX_SAMPLES)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._native = None
        if self._tier != "poll":
            self._native, err = _open(self._pid, self._tier)
            if not self._native and err != 3:
                raise PermissionError(err, f"{self._tier} host sampler: {os.strerror(err)}")
        self._ring = lib().cuproof_ring_open(self._shm.encode())
        self._thread.start()
        return self

    def _shift(self) -> int:
        shift = lib().cuproof_ring_clock_shift(self._ring) if self._ring else 0
        return shift or time.time_ns() - time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)

    def _poll(self, python: _Python, shift: int) -> None:
        try:
            state = Path(f"/proc/{self._pid}/stat").read_text().rpartition(")")[2].split()[0]
            wait = Path(f"/proc/{self._pid}/wchan").read_text().strip() if state != "R" else ""
        except (OSError, IndexError):
            return
        if state == "R" and self._native:
            return
        ts = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) + shift
        frames = python.frames()
        stack = [f"{os.path.basename(f.filename)}:{f.funcname}" for f in reversed(frames)]
        user = next((f for f in frames if not f.filename.startswith((_STDLIB, "<"))), None)
        rec = {"ts_ns": ts, "dur_ns": int(POLL_S * 1e9), "tid": self._pid, "off_cpu": state != "R", "stack": stack or ["[process]"]}
        if user:
            rec["top"] = f"{os.path.basename(user.filename)}:{user.funcname}"
        if wait and wait != "0":
            rec["wait"] = _RE_WAIT.match(wait).group(1)
        self._samples.append(rec)

    def _drain(self, shift: int) -> None:
        ptr = lib().cuproof_host_sampler_drain(self._native, shift)
        if not ptr:
            return
        try:
            self._samples.extend(json.loads(ctypes.string_at(ptr).decode(errors="replace")))
        finally:
            lib().cuproof_free_str(ptr)

    def _run(self) -> None:
        python, tick = _Python(self._pid), 0
        while not self._stop.wait(POLL_S):
            shift = self._shift()
            if self._tier != "ebpf":
                self._poll(python, shift)
            tick += 1
            if self._native and tick % 10 == 0:
                self._drain(shift)
        if self._native:
            self._drain(self._shift())

    def save(self, path: str) -> None:
        self._stop.set()
        self._thread.join()
        if self._native:
            lib().cuproof_host_sampler_close(self._native)
        if self._ring:
            lib().cuproof_ring_close(self._ring)
        if self._samples:
            Path(path).write_text(json.dumps(sorted(self._samples, key=lambda s: s["ts_ns"])))
