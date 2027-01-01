import ctypes
import os


def _find_inject_fns():
    path = os.environ.get("CUDA_INJECTION64_PATH")
    if not path:
        return None, None, None, None, None, None
    try:
        inj = ctypes.CDLL(path)
        set_step = inj.cuproof_inject_set_step
        set_step.argtypes = [ctypes.c_uint32]
        set_layer = inj.cuproof_inject_set_layer
        set_layer.argtypes = [ctypes.c_char_p]
        intern_layer = getattr(inj, "cuproof_inject_intern_layer", None)
        if intern_layer is not None:
            intern_layer.argtypes = [ctypes.c_char_p]
            intern_layer.restype = ctypes.c_uint32
        set_layer_id = getattr(inj, "cuproof_inject_set_layer_id", None)
        if set_layer_id is not None:
            set_layer_id.argtypes = [ctypes.c_uint32]
        report_loss = getattr(inj, "cuproof_inject_report_loss", None)
        if report_loss is not None:
            report_loss.argtypes = [ctypes.c_uint32, ctypes.c_float]
        poll_cap = getattr(inj, "cuproof_inject_poll_capture", None)
        if poll_cap is not None:
            poll_cap.argtypes = []
            poll_cap.restype = None
        return set_step, set_layer, intern_layer, set_layer_id, report_loss, poll_cap
    except (OSError, AttributeError):
        return None, None, None, None, None, None


def _find_set_comm():
    try:
        fn = ctypes.CDLL(os.environ["CUDA_INJECTION64_PATH"]).cuproof_inject_set_comm
    except (KeyError, OSError, AttributeError):
        return None
    fn.argtypes = [ctypes.c_char_p]
    fn.restype = None
    return fn


def _clone_obj(obj):
    if hasattr(obj, "detach") and hasattr(obj, "clone"):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(_clone_obj(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _clone_obj(v) for k, v in obj.items()}
    return obj


def _tensor_summary(obj) -> list[dict]:
    out: list[dict] = []
    if hasattr(obj, "data_ptr") and hasattr(obj, "shape"):
        out.append({"ptr": int(obj.data_ptr()), "shape": list(obj.shape), "dtype": str(obj.dtype)})
    elif isinstance(obj, (tuple, list)):
        for x in obj:
            out.extend(_tensor_summary(x))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_tensor_summary(v))
    return out
