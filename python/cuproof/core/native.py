import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import struct


def open_own_ring(c, shm: str):
    return c.cuproof_ring_open(f"{shm}-p{os.getpid()}".encode()) or c.cuproof_ring_open(shm.encode())


class TriggerToken(ctypes.Structure):
    _fields_ = [
        ("event_id", ctypes.c_uint64),
        ("rule_id", ctypes.c_uint32),
        ("name_id", ctypes.c_uint32),
        ("duration_ns", ctypes.c_uint64),
        ("baseline_p50_ns", ctypes.c_uint64),
    ]


@lru_cache(maxsize=64)
def _find_lib_cached(filename: str, env_dir: str) -> Path:
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / filename)
    pkg = Path(__file__).resolve().parents[1]
    candidates.extend([pkg / filename, pkg.parents[1] / "build" / filename])
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"{filename} not found in {[str(c) for c in candidates]}")


def find_lib(filename: str) -> Path:
    return _find_lib_cached(filename, os.environ.get("CUPROOF_LIB_DIR", ""))


_LIB = None


def lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    cdll = ctypes.CDLL(str(find_lib("libcuproof_worker.so")))
    cdll.cuproof_ring_create.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_uint32]
    cdll.cuproof_ring_create.restype = ctypes.c_void_p
    cdll.cuproof_ring_open.argtypes = [ctypes.c_char_p]
    cdll.cuproof_ring_open.restype = ctypes.c_void_p
    cdll.cuproof_ring_close.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_unlink.argtypes = [ctypes.c_char_p]
    cdll.cuproof_ring_unlink.restype = ctypes.c_int
    cdll.cuproof_ring_mark_restarted.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_live_summary_json.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_live_summary_json.restype = ctypes.c_void_p
    cdll.cuproof_package_raw_capture.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    cdll.cuproof_package_raw_capture.restype = ctypes.c_int
    cdll.cuproof_ring_set_spill.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    cdll.cuproof_ring_set_spill.restype = ctypes.c_int
    cdll.cuproof_ring_stage_predicate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint64,
        ctypes.c_double,
        ctypes.c_char_p,
    ]
    cdll.cuproof_ring_stage_predicate.restype = ctypes.c_int
    cdll.cuproof_ring_publish_predicates.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    cdll.cuproof_ring_drain_record.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    cdll.cuproof_ring_drain_record.restype = ctypes.c_uint64
    cdll.cuproof_ring_flush_window.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    cdll.cuproof_ring_flush_window.restype = ctypes.c_uint64
    cdll.cuproof_ring_peek_telemetry.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    cdll.cuproof_ring_peek_telemetry.restype = ctypes.c_uint32
    cdll.cuproof_ring_head.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_head.restype = ctypes.c_uint64
    cdll.cuproof_ring_name.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint32]
    cdll.cuproof_ring_name.restype = ctypes.c_uint32
    cdll.cuproof_ring_pop_trigger.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(TriggerToken),
        ctypes.c_char_p,
        ctypes.c_uint32,
    ]
    cdll.cuproof_ring_pop_trigger.restype = ctypes.c_int
    cdll.cuproof_ring_is_closed.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_is_closed.restype = ctypes.c_int
    cdll.cuproof_ring_take_capture_ready.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_take_capture_ready.restype = ctypes.c_int
    cdll.cuproof_ring_capture_status.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_capture_status.restype = ctypes.c_uint32
    cdll.cuproof_ring_arm_capture.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_char_p,
    ]
    cdll.cuproof_ring_arm_capture.restype = ctypes.c_int
    cdll.cuproof_ring_write_cplog.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
    cdll.cuproof_ring_write_cplog.restype = ctypes.c_int
    cdll.cuproof_ring_snapshot_cplog.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64]
    cdll.cuproof_ring_snapshot_cplog.restype = ctypes.c_int
    cdll.cuproof_merge_cplogs.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    cdll.cuproof_merge_cplogs.restype = ctypes.c_int
    cdll.cuproof_cplog_summary_json.argtypes = [ctypes.c_char_p]
    cdll.cuproof_cplog_summary_json.restype = ctypes.c_void_p
    cdll.cuproof_cplog_export_perfetto.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    cdll.cuproof_cplog_export_perfetto.restype = ctypes.c_int
    cdll.cuproof_cplog_events_json.argtypes = [ctypes.c_char_p]
    cdll.cuproof_cplog_events_json.restype = ctypes.c_void_p
    cdll.cuproof_cplog_events_bin.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    cdll.cuproof_cplog_events_bin.restype = ctypes.c_void_p
    cdll.cuproof_cplog_stream_open.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    cdll.cuproof_cplog_stream_open.restype = ctypes.c_void_p
    cdll.cuproof_cplog_stream_next.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    cdll.cuproof_cplog_stream_next.restype = ctypes.c_size_t
    cdll.cuproof_cplog_stream_close.argtypes = [ctypes.c_void_p]
    cdll.cuproof_free_str.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_clock_shift.argtypes = [ctypes.c_void_p]
    cdll.cuproof_ring_clock_shift.restype = ctypes.c_int64
    cdll.cuproof_host_sampler_open.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    cdll.cuproof_host_sampler_open.restype = ctypes.c_void_p
    cdll.cuproof_host_sampler_drain.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    cdll.cuproof_host_sampler_drain.restype = ctypes.c_void_p
    cdll.cuproof_host_sampler_close.argtypes = [ctypes.c_void_p]
    cdll.cuproof_display_name.argtypes = [ctypes.c_char_p]
    cdll.cuproof_display_name.restype = ctypes.c_char_p
    cdll.cuproof_bundle_binary.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    cdll.cuproof_bundle_binary.restype = ctypes.c_void_p
    _LIB = cdll
    return cdll


@lru_cache(maxsize=16384)
def display_name(symbol: str) -> str:
    return lib().cuproof_display_name(symbol.encode()).decode()


def bundle_binary(path: str, key: str | None = None) -> bytes:
    size = ctypes.c_size_t(0)
    ptr = lib().cuproof_bundle_binary(str(path).encode(), key.encode() if key else None, ctypes.byref(size))
    if not ptr:
        raise RuntimeError(f"failed to read bundle: {path}")
    try:
        return ctypes.string_at(ptr, size.value)
    finally:
        lib().cuproof_free_str(ptr)


def merge_cplogs(paths: list[str], out_path: str) -> None:
    c = lib()
    arr = (ctypes.c_char_p * len(paths))(*(p.encode() for p in paths))
    if c.cuproof_merge_cplogs(arr, len(paths), out_path.encode()) != 0:
        raise RuntimeError(f"failed to merge cplogs into {out_path}")


def read_summary(path: str) -> dict:
    c = lib()
    ptr = c.cuproof_cplog_summary_json(path.encode())
    if not ptr:
        raise RuntimeError(f"failed to read cplog: {path}")
    try:
        raw = ctypes.string_at(ptr).decode()
    finally:
        c.cuproof_free_str(ptr)
    return json.loads(raw)


_EV_STRUCT = struct.Struct("<QQQIIIIIIIIIIIII")
_U32_UNPACK = struct.Struct("<I").unpack_from
_BIN_HDR_UNPACK = struct.Struct("<IIQ").unpack_from


def _decode_names(mv: memoryview, nnames: int, off: int):
    knames = ["unknown"]
    lnames, srcs = [""], [""]
    unpack_u32 = _U32_UNPACK
    for _ in range(nnames):
        nlen = unpack_u32(mv, off)[0]
        off += 4
        s = mv[off : off + nlen].tobytes().decode("utf-8", errors="replace")
        off += nlen
        knames.append(s)
        head, _, tail = s.partition(" @ ")
        lnames.append(head)
        srcs.append(tail)
    return knames, lnames, srcs, off


def iter_event_batches(path: str, batch_size: int = 8192, telemetry: bool = False):
    c = lib()
    names_ptr = ctypes.c_void_p(0)
    names_sz = ctypes.c_size_t(0)
    total_ev = ctypes.c_uint64(0)
    sh = c.cuproof_cplog_stream_open(
        path.encode(), ctypes.byref(names_ptr), ctypes.byref(names_sz), ctypes.byref(total_ev)
    )
    if not sh:
        raise RuntimeError(f"failed to open cplog stream: {path}")
    try:
        try:
            mv = memoryview((ctypes.c_ubyte * names_sz.value).from_address(names_ptr.value))
            nnames = _U32_UNPACK(mv, 0)[0]
            knames, lnames, srcs, _ = _decode_names(mv, nnames, 4)
        finally:
            if names_ptr.value:
                c.cuproof_free_str(names_ptr.value)
        if total_ev.value == 0:
            return
        ev_sz = _EV_STRUCT.size
        ev_iter = _EV_STRUCT.iter_unpack
        buf = (ctypes.c_ubyte * (batch_size * ev_sz))()
        bmv = memoryview(buf)
        seen = 0
        while True:
            got = c.cuproof_cplog_stream_next(sh, ctypes.byref(buf), batch_size)
            if not got:
                break
            seen += got
            yield [
                {
                    "event_id": eid,
                    "timestamp_ns": ts,
                    "correlation_id": corr,
                    "duration_ns": dur,
                    "step": st,
                    "stream_id": sid,
                    "device_id": dev,
                    "pid": pid,
                    "ppid": ppid,
                    "flags": fl,
                    "kernel": knames[nid],
                    "layer": lnames[lid],
                    "source": srcs[lid],
                    "comm_id": lnames[cid],
                    "graph_id": gid,
                    "graph_node_id": gnid,
                    "kind": kind,
                }
                for (
                    eid,
                    ts,
                    corr,
                    dur,
                    st,
                    sid,
                    dev,
                    pid,
                    ppid,
                    fl,
                    nid,
                    lid,
                    cid,
                    gid,
                    gnid,
                    kind,
                ) in ev_iter(bmv[: got * ev_sz])
                if telemetry or kind < 2
            ]
        if seen != total_ev.value:
            raise RuntimeError(f"truncated or corrupt cplog: {path} (read {seen} of {total_ev.value} events)")
    finally:
        c.cuproof_cplog_stream_close(sh)


def iter_events(path: str, batch_size: int = 8192, telemetry: bool = False):
    for batch in iter_event_batches(path, batch_size=batch_size, telemetry=telemetry):
        yield from batch


def read_events(path: str, telemetry: bool = False) -> list[dict]:
    c = lib()
    sz = ctypes.c_size_t(0)
    ptr = c.cuproof_cplog_events_bin(path.encode(), ctypes.byref(sz))
    if not ptr:
        raise RuntimeError(f"failed to read cplog events: {path}")
    try:
        mv = memoryview((ctypes.c_ubyte * sz.value).from_address(ptr))
        nnames, _, nev = _BIN_HDR_UNPACK(mv, 0)
        knames, lnames, srcs, off = _decode_names(mv, nnames, 16)
        if nev == 0:
            return []
        return [
            {
                "event_id": eid,
                "timestamp_ns": ts,
                "correlation_id": corr,
                "duration_ns": dur,
                "step": st,
                "stream_id": sid,
                "device_id": dev,
                "pid": pid,
                "ppid": ppid,
                "flags": fl,
                "kernel": knames[nid],
                "layer": lnames[lid],
                "source": srcs[lid],
                "comm_id": lnames[cid],
                "graph_id": gid,
                "graph_node_id": gnid,
                "kind": kind,
            }
            for (
                eid,
                ts,
                corr,
                dur,
                st,
                sid,
                dev,
                pid,
                ppid,
                fl,
                nid,
                lid,
                cid,
                gid,
                gnid,
                kind,
            ) in _EV_STRUCT.iter_unpack(mv[off:])
            if telemetry or kind < 2
        ]
    finally:
        c.cuproof_free_str(ptr)
