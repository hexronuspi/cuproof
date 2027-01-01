import ctypes
import os
import time

TELEMETRY, ALLOC, FREE, MEMCPY, SYNC = 2, 3, 4, 5, 6
_U32 = 0xFFFFFFFF


class InjectedEvent(ctypes.Structure):
    _fields_ = [
        ("ts", ctypes.c_uint64),
        ("corr", ctypes.c_uint64),
        ("step", ctypes.c_uint32),
        ("layer_id", ctypes.c_uint32),
        ("index", ctypes.c_uint32),
        ("value", ctypes.c_uint32),
    ]


def injector():
    try:
        return ctypes.CDLL(os.environ["CUDA_INJECTION64_PATH"])
    except (KeyError, OSError):
        return None


def blocks64(size: int) -> int:
    return -(-size // 64)


def clock_shift() -> int:
    now = getattr(injector(), "cuproof_inject_now", None)
    if now is None:
        return 0
    now.restype = ctypes.c_uint64
    return now() - time.time_ns()


def find_emitter():
    inj = injector()
    fn, intern = getattr(inj, "cuproof_inject_events", None), getattr(inj, "cuproof_inject_intern_layer", None)
    if fn is None or intern is None:
        return lambda _kind, _name, _rows: None
    fn.argtypes = [ctypes.c_uint16, ctypes.c_char_p, ctypes.POINTER(InjectedEvent), ctypes.c_uint32]
    fn.restype = None
    intern.argtypes, intern.restype = [ctypes.c_char_p], ctypes.c_uint32

    def emit(kind: int, name: str, rows: list[tuple]) -> None:
        if not rows:
            return
        ids = {layer: intern(layer.encode()) for layer in {r[3] for r in rows}}
        ev = (InjectedEvent * len(rows))(*((ts, corr, step, ids[layer], index, min(value, _U32)) for ts, corr, step, layer, index, value in rows))
        fn(kind, name.encode(), ev, len(rows))

    return emit
