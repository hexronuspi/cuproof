from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from .. import CauseNode
from .canary import GpuCorruptionError, run_canary
from .verify import run_replay


@dataclass
class Fp32Result:
    status: str
    low_prec_has_nan: bool
    fp32_has_nan: bool
    elapsed_s: float


@dataclass
class SdcResult:
    status: str
    repeats: int
    mismatches: int
    max_diff: float


class CheckpointManager:
    def __init__(self, root: str, max_keep: int = 3, canary: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_keep = max(1, max_keep)
        self.canary = canary

    def _files(self) -> list[Path]:
        files = [
            p for p in self.root.glob("ckpt_*")
            if p.is_file() and p.suffix in (".json", ".pt") and p.stem[5:].isascii() and p.stem[5:].isdigit()
        ]
        return sorted(files, key=lambda p: int(p.stem[5:]))

    def save(self, step: int, state: dict) -> Path:
        if step < 0:
            raise ValueError("step must be non-negative")
        if self.canary and (res := run_canary())["status"] == "CORRUPT":
            raise GpuCorruptionError(f"step {step} was not saved: the GPU returned wrong results ({res['gpus']})")
        torch = sys.modules.get("torch")
        path = self.root / f"ckpt_{step:08d}.{'pt' if torch else 'json'}"
        fd, tmp_name = tempfile.mkstemp(dir=self.root, prefix=".ckpt_", suffix=".tmp")
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            if torch:
                torch.save(state, tmp)
                try:
                    torch.load(tmp, map_location="cpu", weights_only=True, mmap=True)
                except TypeError as exc:
                    if "mmap" not in str(exc):
                        raise
                    torch.load(tmp, map_location="cpu", weights_only=True)
            else:
                tmp.write_text(json.dumps(state) + "\n")
            tmp.replace(path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        for old in self._files()[:-self.max_keep]:
            old.unlink(missing_ok=True)
        return path

    def latest_step_before(self, step: int) -> int | None:
        path = next((p for p in reversed(self._files()) if int(p.stem[5:]) <= step), None)
        return int(path.stem[5:]) if path is not None else None

    def latest_before(self, step: int) -> tuple[int, dict] | None:
        path = next((p for p in reversed(self._files()) if int(p.stem[5:]) <= step), None)
        if path is None:
            return None
        if path.suffix == ".json":
            return int(path.stem[5:]), json.loads(path.read_text())
        import torch

        return int(path.stem[5:]), torch.load(path, map_location="cpu", weights_only=True)

    def replay_to_bad_kernel(self, target_step: int, step_fn, nan_fn) -> dict | None:
        ckpt = self.latest_before(target_step)
        if ckpt is None:
            return None
        cur_step, state = ckpt
        while cur_step <= target_step:
            launch = step_fn(cur_step, state)
            if nan_fn(launch):
                return {"checkpoint_step": ckpt[0], "bad_step": cur_step, "launch": launch}
            cur_step += 1
        return None


def _buf_id(item) -> int:
    if type(item) is int:
        return item
    if isinstance(item, dict):
        return int(item.get("ptr", item.get("id", 0)))
    return int(item)


def trace_backward_taint(events: list[dict], target_event_id: int) -> dict | None:
    if not events:
        return None
    prev_eid = -1
    is_sorted = True
    target_idx = -1
    for i, e in enumerate(events):
        try:
            eid = e["event_id"]
        except KeyError:
            eid = i + 1
        if type(eid) is not int:
            eid = int(eid)
        if eid < prev_eid:
            is_sorted = False
        prev_eid = eid
        if eid == target_event_id:
            target_idx = i
    if is_sorted:
        if target_idx < 0:
            return None
        ordered = events
        start = target_idx
    else:
        ordered = sorted(events, key=lambda e: int(e.get("event_id", 0)))
        start = -1
        for i in range(len(ordered) - 1, -1, -1):
            if int(ordered[i].get("event_id", i + 1)) == target_event_id:
                start = i
                break
        if start < 0:
            return None

    cur = ordered[start]
    pz = cur
    chain: list[dict] = [cur] if cur.get("has_nan", False) else []
    wanted: set[int] = set()
    wanted_add = wanted.add
    wanted_discard = wanted.discard
    inps = cur.get("inputs")
    if inps:
        for b in inps:
            wanted_add(b if type(b) is int else _buf_id(b))
    for i in range(start - 1, -1, -1):
        ev = ordered[i]
        try:
            outs = ev["outputs"]
        except KeyError:
            continue
        if not outs:
            continue
        if len(outs) == 1:
            b0 = outs[0]
            bi = b0 if type(b0) is int else _buf_id(b0)
            if bi not in wanted:
                continue
            wanted_discard(bi)
            hit = True
        else:
            hit = False
            for b in outs:
                bi = b if type(b) is int else _buf_id(b)
                if bi in wanted:
                    wanted_discard(bi)
                    hit = True
        if hit:
            if ev.get("has_nan", False):
                chain.append(ev)
                pz = ev
                einps = ev.get("inputs")
                if einps:
                    for b in einps:
                        wanted_add(b if type(b) is int else _buf_id(b))
            if not wanted:
                break
    chain.reverse()
    return {"patient_zero": pz, "chain": chain}


def _has_non_finite(values) -> bool:
    if isinstance(values, (int, float)):
        return math.isnan(values) or math.isinf(values)
    if hasattr(values, "isfinite"):
        return not bool(values.isfinite().all().item())
    if hasattr(values, "dtype") and hasattr(values, "size") and callable(getattr(values, "tolist", None)):
        import numpy as np

        return bool(values.size and not np.isfinite(values).all())
    if isinstance(values, dict):
        return any(_has_non_finite(v) for v in values.values())
    if isinstance(values, (list, tuple)):
        return any(_has_non_finite(v) for v in values)
    return False


def fp32_intervention(low_prec_fn, fp32_fn, inputs, cause: CauseNode | None = None) -> Fp32Result:
    t0 = time.monotonic()
    low_out = low_prec_fn(inputs)
    fp32_out = fp32_fn(inputs)
    low_nan = _has_non_finite(low_out)
    fp32_nan = _has_non_finite(fp32_out)
    elapsed = time.monotonic() - t0
    if low_nan and not fp32_nan:
        status = "CONFIRMED"
        if cause is not None:
            cause.confidence = "CONFIRMED"
    elif low_nan and fp32_nan:
        status = "ALGORITHMIC_NAN"
    else:
        status = "NOT_REPRODUCED"
    return Fp32Result(status, low_nan, fp32_nan, round(elapsed, 4))


def sdc_check(bundle_path: str, repeats: int = 5, key: str | None = None) -> SdcResult:
    runs = [run_replay(bundle_path, key=key, trials=3) for _ in range(max(2, repeats))]
    if runs[0].get("redacted") or int(runs[0].get("hashed_bytes", 0)) == 0:
        return SdcResult("UNVERIFIED_NO_OUTPUT", len(runs), 0, 0.0)
    ref_hash = runs[0].get("output_hash", "")
    ref_err = float(runs[0].get("max_abs_err", 0.0))
    ref_nan = bool(runs[0].get("has_nan", False))
    mismatches = 0
    max_diff = 0.0
    for r in runs[1:]:
        err = float(r.get("max_abs_err", 0.0))
        diff = abs(err - ref_err)
        if diff > max_diff:
            max_diff = diff
        if r.get("output_hash", "") != ref_hash or bool(r.get("has_nan", False)) != ref_nan:
            mismatches += 1
    if runs[0].get("has_ref") and not any(r.get("bitwise_match", False) for r in runs):
        return SdcResult("UNVERIFIED_BUNDLE_MISMATCH", len(runs), mismatches, max_diff if mismatches else ref_err)
    if mismatches > 0:
        return SdcResult("SDC_DETECTED", len(runs), mismatches, max_diff)
    return SdcResult("CLEAN", len(runs), 0, max_diff)
