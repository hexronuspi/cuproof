import json
import math
import os
from pathlib import Path
import sys
import time

from .bindings import _clone_obj, _tensor_summary

_DTYPE_MAP = {
    "torch.float16": "fp16",
    "torch.bfloat16": "bf16",
    "torch.float32": "fp32",
    "torch.float8_e4m3fn": "fp8_e4m3",
    "torch.float8_e5m2": "fp8_e5m2",
}


def _finite_flag(obj):
    t = type(obj)
    if t is float:
        return math.isfinite(obj)
    if t is int or t is bool or obj is None:
        return True
    isf = getattr(obj, "isfinite", None)
    if isf is not None:
        is_fp = getattr(obj, "is_floating_point", None)
        if is_fp is not None and not is_fp():
            return True
        return isf().all()
    if isinstance(obj, (tuple, list, dict)):
        vals = obj.values() if isinstance(obj, dict) else obj
        res = True
        for x in vals:
            fl = _finite_flag(x)
            if fl is False:
                return False
            if fl is True:
                continue
            if res is True:
                res = fl
            elif getattr(res, "device", None) == getattr(fl, "device", None):
                res = res & fl
            else:
                if not bool(res) or not bool(fl):
                    return False
                res = True
        return res
    return True


def _detect_dtype(obj) -> str:
    dt = _DTYPE_MAP.get(str(getattr(obj, "dtype", "")))
    if dt is not None:
        return dt
    if isinstance(obj, (tuple, list)):
        for x in obj:
            dt = _detect_dtype(x)
            if dt:
                return dt
    elif isinstance(obj, dict):
        for v in obj.values():
            dt = _detect_dtype(v)
            if dt:
                return dt
    return ""


def install_nan_watch(
    tracker,
    model,
    check_every: int = 1,
    on_nan=None,
    capture_glob: str = "*",
    capture_out: str | None = None,
    max_bytes: int = 256 << 20,
):
    step_every = max(1, int(check_every))
    fired = False
    replaying = False
    pending_checks: list[tuple[str, object, object, object, object, int, object]] = []
    pre_inputs: dict[int, object] = {}
    root_calls = 0
    next_ev_id = 0

    def _capture_bad_module(mod, inp, out_dtype: str) -> tuple[str | None, bool | None]:
        nonlocal replaying
        shm = os.environ.get("CUPROOF_SHM")
        if not shm or not capture_out:
            return None, None
        raw_p = f"{capture_out}.rawcap"
        try:
            from ..core.native import lib, open_own_ring

            c = lib()
            h = open_own_ring(c, shm)
            if not h:
                return None, None
            try:
                torch = sys.modules.get("torch")
                if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                c.cuproof_ring_arm_capture(
                    h, capture_glob.encode(), 1000, 0, max_bytes, raw_p.encode()
                )
                if tracker._poll_capture is not None:
                    tracker._poll_capture()
                replaying = True
                was_training = getattr(mod, "training", False)
                cpu_rng = torch.random.get_rng_state() if torch is not None else None
                cuda_rng = (
                    torch.cuda.get_rng_state_all()
                    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available()
                    else None
                )
                safe_inp = _clone_obj(inp)
                try:
                    if hasattr(mod, "eval"):
                        mod.eval()
                    if torch is not None and hasattr(torch, "no_grad"):
                        with torch.no_grad():
                            mod(*safe_inp)
                    else:
                        mod(*safe_inp)
                    if torch is not None and hasattr(torch, "cuda") and torch.cuda.is_available():
                        torch.cuda.synchronize()
                finally:
                    if hasattr(mod, "train"):
                        mod.train(was_training)
                    if cpu_rng is not None:
                        torch.random.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    replaying = False
                if Path(raw_p).exists():
                    bkey = os.environ.get("CUPROOF_BUNDLE_KEY", "")
                    rc = c.cuproof_package_raw_capture(
                        raw_p.encode(),
                        capture_out.encode(),
                        bkey.encode() if bkey else None,
                        0,
                    )
                    if rc == 0:
                        reproduced = None
                        try:
                            from ..gpu.verify import run_replay

                            rep = run_replay(
                                capture_out,
                                key=bkey or None,
                                trials=1,
                                warmup=0,
                                dtype=out_dtype or "fp32",
                                l2_flush=False,
                            )
                            reproduced = bool(rep.get("has_nan"))
                        except Exception:
                            pass
                        return capture_out, reproduced
            finally:
                Path(raw_p).unlink(missing_ok=True)
                c.cuproof_ring_close(h)
        except Exception:
            Path(raw_p).unlink(missing_ok=True)
        return None, None

    def _flush_checks():
        nonlocal fired, next_ev_id
        if fired or not pending_checks:
            pending_checks.clear()
            pre_inputs.clear()
            return
        torch = sys.modules.get("torch")
        tensor_idxs = []
        tensor_flags = []
        bad_idxs: set[int] = set()
        for i, (_mn, _m, _inp, _out, fl, _cn, _ci) in enumerate(pending_checks):
            if fl is False:
                bad_idxs.add(i)
            elif fl is not True:
                tensor_idxs.append(i)
                tensor_flags.append(fl)
        if tensor_flags:
            if torch is not None and hasattr(torch, "stack"):
                by_dev: dict = {}
                for idx_i, fl in zip(tensor_idxs, tensor_flags):
                    by_dev.setdefault(getattr(fl, "device", None), []).append((idx_i, fl))
                for pairs in by_dev.values():
                    stacked = torch.stack([fl for _, fl in pairs])
                    if not bool(stacked.all()):
                        for (idx_i, _), ok in zip(pairs, stacked.tolist()):
                            if not ok:
                                bad_idxs.add(idx_i)
            else:
                for j, fl in enumerate(tensor_flags):
                    if not bool(fl):
                        bad_idxs.add(tensor_idxs[j])
        if bad_idxs:
            fired = True
            first_bad = min(bad_idxs)
            cur_step = tracker._cur_step()
            first_ev = None
            for i, (mod_name, m, inp, out, _fl, call_n, cap_inp) in enumerate(pending_checks):
                next_ev_id += 1
                is_bad = i in bad_idxs
                bundle, reproduced = (None, None)
                if i == first_bad:
                    bundle, reproduced = _capture_bad_module(m, cap_inp, _detect_dtype(out))
                ev = {
                    "event_id": next_ev_id,
                    "module": mod_name,
                    "kernel": mod_name,
                    "step": cur_step,
                    "call": call_n,
                    "ts": time.time(),
                    "has_nan": is_bad,
                    "inputs": _tensor_summary(inp),
                    "outputs": _tensor_summary(out),
                    "capture_bundle": bundle,
                    "reproduced_nan": reproduced,
                }
                tracker.nan_events.append(ev)
                if i == first_bad:
                    first_ev = ev
                if tracker.out_dir:
                    tracker.out_dir.mkdir(parents=True, exist_ok=True)
                    with (tracker.out_dir / "nan_events.jsonl").open("a") as f:
                        f.write(json.dumps(ev) + "\n")
            tracker.report_loss(cur_step, float("nan"))
            if on_nan is not None and first_ev is not None:
                on_nan(first_ev)
        pending_checks.clear()
        pre_inputs.clear()

    def _root_pre(_m, _inp):
        nonlocal root_calls
        if fired or replaying:
            return
        root_calls += 1
        pending_checks.clear()
        pre_inputs.clear()

    def _root_post(_m, _inp, _out):
        if fired or replaying:
            return
        if step_every == 1 or (root_calls % step_every) == 0:
            _flush_checks()
        else:
            pending_checks.clear()
            pre_inputs.clear()

    has_root_hooks = hasattr(model, "register_forward_pre_hook") and hasattr(
        model, "register_forward_hook"
    )
    if has_root_hooks:
        tracker._handles.append(model.register_forward_pre_hook(_root_pre))
        tracker._handles.append(model.register_forward_hook(_root_post))

    for name, mod in model.named_modules():
        if not name:
            continue
        if hasattr(mod, "children") and any(True for _ in mod.children()):
            continue
        if not hasattr(mod, "register_forward_hook"):
            continue
        if capture_out and hasattr(mod, "register_forward_pre_hook"):
            def _make_pre():
                def _pre(m, inp):
                    if fired or replaying:
                        return
                    pre_inputs[id(m)] = _clone_obj(inp)
                return _pre
            tracker._handles.append(mod.register_forward_pre_hook(_make_pre()))

        def _make_hook(mod_name: str):
            call_n = 0

            def _hook(m, inp, out):
                nonlocal call_n
                if fired or replaying:
                    return
                call_n += 1
                if step_every != 1 and (call_n % step_every) != 0:
                    return
                fl = _finite_flag(out)
                pending_checks.append((mod_name, m, inp, out, fl, call_n, pre_inputs.pop(id(m), inp)))
                if not has_root_hooks:
                    _flush_checks()

            return _hook

        tracker._handles.append(mod.register_forward_hook(_make_hook(name)))
    return tracker
