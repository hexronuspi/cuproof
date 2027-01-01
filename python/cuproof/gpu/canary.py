import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from ..core.native import find_lib

EXIT_CORRUPT = 3


class GpuCorruptionError(RuntimeError):
    pass


def taint_path(path: str | None = None) -> Path:
    return Path(path or os.environ.get("CUPROOF_TAINT_FILE") or Path.home() / ".cache/cuproof/tainted_gpus.json")


def tainted_gpus(path: str | None = None) -> dict:
    p = taint_path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def run_canary(rounds: int = 1, taint_file: str | None = None, simulate_fault: str | None = None, timeout_s: float = 60.0) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_INJECTION64_PATH", "CUPROOF_SHM")}
    cmd = [str(find_lib("cuproof-canary")), "--rounds", str(rounds)] + (["--simulate-fault", simulate_fault] if simulate_fault else [])
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        gpus = json.loads(p.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "ERROR", "error": f"canary did not finish in {timeout_s:g}s", "gpus": []}
    except ValueError:
        return {"status": "ERROR", "error": p.stderr.strip() or f"canary exited with {p.returncode}", "gpus": []}
    bad = [g for g in gpus if g["status"] == "CORRUPT"]
    if bad:
        path = taint_path(taint_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        marks = {**tainted_gpus(taint_file), **{g["uuid"]: {"ts": time.time(), **g} for g in bad}}
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(marks, indent=2) + "\n")
        os.replace(tmp, path)
    failed = p.returncode != 0 or any(g["status"] == "ERROR" for g in gpus)
    return {"status": "CORRUPT" if bad else "ERROR" if failed else "CLEAN", "gpus": gpus}


def alert(result: dict, url: str | None) -> None:
    from ..worker import _send_webhook

    payload = {"severity": "CRITICAL", "kind": "gpu_silent_data_corruption", "ts": time.time(), "gpus": [g for g in result["gpus"] if g["status"] == "CORRUPT"]}
    print(f"CRITICAL: silent data corruption on {', '.join(g['uuid'] for g in payload['gpus'])}", file=sys.stderr)
    if url:
        _send_webhook(url, json.dumps(payload).encode(), [], threading.Lock())


def serve_canary(every_s: float, webhook: str | None, taint_file: str | None, rounds: int = 1, simulate_fault: str | None = None) -> int:
    while True:
        res = run_canary(rounds, taint_file, simulate_fault)
        known = tainted_gpus(taint_file)
        marked = [g["uuid"] for g in res["gpus"] if g["uuid"] in known]
        print(json.dumps({**res, "tainted": marked}), flush=True)
        if res["status"] == "CORRUPT":
            alert(res, webhook)
        if marked:
            return EXIT_CORRUPT
        if every_s <= 0:
            return 0 if res["status"] == "CLEAN" else 2
        time.sleep(every_s)


class _Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class IdleCanary:
    def __init__(self, c, idle_ms: float = 100.0, every_s: float = 60.0):
        self._c, self._idle_s, self._every_s = c, idle_ms / 1e3, every_s
        self._head = self._quiet_since = 0.0
        self._last = -every_s
        self._running: threading.Thread | None = None
        self.result: dict | None = None
        self._nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self._nvml.nvmlInit_v2()

    def gpus_idle(self) -> bool:
        n, dev, use = ctypes.c_uint(), ctypes.c_void_p(), _Utilization()
        self._nvml.nvmlDeviceGetCount_v2(ctypes.byref(n))
        return all(
            self._nvml.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(dev)) == 0
            and self._nvml.nvmlDeviceGetUtilizationRates(dev, ctypes.byref(use)) == 0
            and use.gpu == 0
            for i in range(n.value)
        )

    def poll(self, handles) -> dict | None:
        now, head = time.monotonic(), sum(self._c.cuproof_ring_head(h) for h in handles)
        if head != self._head:
            self._head, self._quiet_since = head, now
        due = head and self._running is None and now - self._last >= self._every_s and now - self._quiet_since >= self._idle_s
        if due and self.gpus_idle():
            self._last = now
            self._running = threading.Thread(target=self._run, daemon=True)
            self._running.start()
        if self._running is not None and not self._running.is_alive():
            self._running = None
            return self.result
        return None

    def _run(self) -> None:
        self.result = run_canary()
