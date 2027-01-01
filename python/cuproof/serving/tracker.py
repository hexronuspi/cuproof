import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

from .kv_cache import FIELDS
from ..torch_hook import _find_inject_fns, _find_set_comm

_PHASES = ("queue", "prefill", "decode")
_PHASE_SET = frozenset(_PHASES)
_TRACKED = _PHASE_SET | {"kv_transfer"}
_PHASE_IDX = {"queue": 0, "prefill": 1, "decode": 2}
_PHASE_TAGS = {"queue": "phase:queue", "prefill": "phase:prefill", "decode": "phase:decode", "kv_transfer": "phase:kv_transfer"}
_WALL_ANCHOR_NS = time.time_ns()
_MONO_ANCHOR_NS = time.monotonic_ns()


def _anchored_time_ns() -> int:
    return _WALL_ANCHOR_NS + (time.monotonic_ns() - _MONO_ANCHOR_NS)


def _kv_dict(ts: int, pid: int, values: list[int]) -> dict:
    return {"kv_step": 1, "ts_ns": ts, "pid": pid, **dict(zip(FIELDS, values))}


class _PhaseCtx:
    __slots__ = ("_tr", "_rids", "_phase", "_tokens", "_prev", "_t0")

    def __init__(self, tr: "RequestTracker", rids: tuple[str, ...], phase: str, tokens: int):
        self._tr = tr
        self._rids = rids
        self._phase = phase
        self._tokens = tokens
        self._prev = 0
        self._t0 = 0

    def __enter__(self):
        tr = self._tr
        if self._phase != "queue":
            lid = tr._phase_lid(self._phase)
            if tr._set_layer_id is not None:
                tr._set_layer_id(lid)
        if self._phase == "kv_transfer" and tr._set_comm is not None:
            tr._set_comm(b"kv_xfer")
        self._t0 = _anchored_time_ns()
        return self

    def __exit__(self, _et, _ev, _tb):
        t1 = _anchored_time_ns()
        dur = t1 - self._t0
        tr = self._tr
        ph = self._phase
        if ph != "queue" and tr._set_layer_id is not None:
            tr._set_layer_id(self._prev)
        if ph == "kv_transfer" and tr._set_comm is not None:
            tr._set_comm(b"")
        tr._record_batch(self._rids, ph, self._t0, t1, max(0, dur), self._tokens)
        return False


class RequestTracker:
    def __init__(
        self,
        out_path: str | None = None,
        record_spans: bool = True,
        max_spans: int = 10000,
        max_requests: int = 5000,
        flush_interval_s: float = 0.25,
        device_id: int | None = None,
        max_jsonl_bytes: int = 256 * 1024 * 1024,
        retry_interval_s: float = 5.0,
    ):
        self.out_path = Path(out_path) if out_path else None
        self._jsonl_path = self.out_path.with_suffix(self.out_path.suffix + ".spans.jsonl") if self.out_path else None
        self._jsonl_old_path = (
            self.out_path.with_suffix(self.out_path.suffix + ".spans.jsonl.old") if self.out_path else None
        )
        for jp in (self._jsonl_path, self._jsonl_old_path):
            if jp is not None:
                try:
                    jp.unlink(missing_ok=True)
                except OSError:
                    pass
        self._record_spans = record_spans
        self._max_spans = max(1, max_spans)
        self._max_requests = max(1, max_requests)
        self._flush_interval_s = max(0.0, flush_interval_s)
        self._device_id = device_id
        self._max_jsonl_bytes = max(0, max_jsonl_bytes)
        self._retry_interval_s = max(0.0, retry_interval_s)
        self._jsonl_bytes = 0
        self._has_old_jsonl = False
        self._jsonl_fh = None
        self._jsonl_fh_pid = 0
        self._last_rids: tuple[str, ...] | None = None
        self._last_id_part = ""
        self._retry_after = 0.0
        self._need_incomplete_marker = False
        self._warned_write_err = False
        self._last_flush = time.monotonic()
        self._spans_truncated = False
        self._raw_spans: list[tuple[tuple[str, ...], str, int, int, int, int, int | None, int]] = []
        self._raw_kv: list[tuple[int, int, list[int]]] = []
        self._set_comm = _find_set_comm()
        self.requests: dict[str, dict] = {}
        self._phase_lids: dict[str, int] = {}
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._flusher: threading.Thread | None = None
        self._flusher_pid = 0
        _, _, self._intern_layer, self._set_layer_id, _, _ = _find_inject_fns()

    def _ensure_flusher(self) -> None:
        if self._jsonl_path is None or self._flush_interval_s <= 0.0:
            return
        pid = os.getpid()
        if self._flusher is not None and self._flusher_pid == pid and self._flusher.is_alive():
            return
        self._stop_ev = threading.Event()
        self._flusher_pid = pid
        interval = self._flush_interval_s

        def _bg():
            while not self._stop_ev.wait(interval):
                self.flush()

        t = threading.Thread(target=_bg, daemon=True)
        t.start()
        self._flusher = t

    def _close_fh(self) -> None:
        fh = self._jsonl_fh
        if fh is not None:
            self._jsonl_fh = None
            self._jsonl_fh_pid = 0
            try:
                fh.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop_ev.set()
        self.flush()
        with self._io_lock:
            self._close_fh()

    def _record_batch(
        self, rids: tuple[str, ...] | list[str], ph: str, t0: int, t1: int, dur: int, toks: int = 0
    ) -> None:
        if not rids:
            return
        dev_id = self._device_id
        pid = os.getpid()
        need_flush = False
        rec_sp = self._record_spans
        dtoks = toks if toks > 0 else 1
        with self._lock:
            reqs = self.requests
            reqs_get = reqs.get
            max_r = self._max_requests
            if ph == "kv_transfer":
                pass
            elif ph == "decode":
                for rid in rids:
                    rec = reqs_get(rid)
                    if rec is None:
                        if len(reqs) >= max_r:
                            reqs.pop(next(iter(reqs)))
                        reqs[rid] = {"queue_ns": 0, "prefill_ns": 0, "decode_ns": dur, "prompt_tokens": 0, "decode_tokens": dtoks}
                    else:
                        rec["decode_ns"] += dur
                        rec["decode_tokens"] += dtoks
            elif ph == "prefill":
                for rid in rids:
                    rec = reqs_get(rid)
                    if rec is None:
                        if len(reqs) >= max_r:
                            reqs.pop(next(iter(reqs)))
                        reqs[rid] = {"queue_ns": 0, "prefill_ns": dur, "decode_ns": 0, "prompt_tokens": toks if toks > 0 else 0, "decode_tokens": 0}
                    else:
                        rec["prefill_ns"] += dur
                        if toks > 0:
                            rec["prompt_tokens"] += toks
            else:
                for rid in rids:
                    rec = reqs_get(rid)
                    if rec is None:
                        if len(reqs) >= max_r:
                            reqs.pop(next(iter(reqs)))
                        reqs[rid] = {"queue_ns": dur, "prefill_ns": 0, "decode_ns": 0, "prompt_tokens": 0, "decode_tokens": 0}
                    else:
                        rec["queue_ns"] += dur
            if rec_sp:
                raw = self._raw_spans
                raw.append((rids if type(rids) is tuple else tuple(rids), ph, t0, t1, dur, toks, dev_id, pid))
                if len(raw) >= self._max_spans:
                    need_flush = True
        if need_flush:
            self.flush()
        elif rec_sp and self._jsonl_path is not None and self._flush_interval_s > 0.0:
            self._ensure_flusher()

    def record_kv(self, values: list[int] | None) -> None:
        if values is not None and self._record_spans:
            with self._lock:
                self._raw_kv.append((_anchored_time_ns(), os.getpid(), values))
                if self._jsonl_path is None and len(self._raw_kv) > self._max_spans:
                    del self._raw_kv[: self._max_spans // 2]

    def _record_items(
        self, items: list[tuple[str, str] | tuple[str, str, int]], t0: int, t1: int, dur: int, toks: int = 0
    ) -> None:
        if not items:
            return
        dev_id = self._device_id
        pid = os.getpid()
        need_flush = False
        rec_sp = self._record_spans
        groups: dict[tuple[str, int], list[str]] | None = {} if rec_sp else None
        with self._lock:
            reqs = self.requests
            reqs_get = reqs.get
            max_r = self._max_requests
            raw = self._raw_spans
            for item in items:
                if len(item) == 3:
                    rid, ph, itoks = item
                else:
                    rid, ph = item
                    itoks = toks
                rec = reqs_get(rid)
                if rec is None:
                    if len(reqs) >= max_r:
                        reqs.pop(next(iter(reqs)))
                    rec = {"queue_ns": 0, "prefill_ns": 0, "decode_ns": 0, "prompt_tokens": 0, "decode_tokens": 0}
                    reqs[rid] = rec
                if ph == "decode":
                    rec["decode_ns"] += dur
                    rec["decode_tokens"] += itoks if itoks > 0 else 1
                elif ph == "prefill":
                    rec["prefill_ns"] += dur
                    if itoks > 0:
                        rec["prompt_tokens"] += itoks
                else:
                    rec["queue_ns"] += dur
                if groups is not None:
                    gk = (ph, itoks)
                    gl = groups.get(gk)
                    if gl is None:
                        groups[gk] = [rid]
                    else:
                        gl.append(rid)
            if groups is not None:
                for (ph, itoks), rlist in groups.items():
                    raw.append((tuple(rlist), ph, t0, t1, dur, itoks, dev_id, pid))
                if len(raw) >= self._max_spans:
                    need_flush = True
        if need_flush:
            self.flush()
        elif rec_sp and self._jsonl_path is not None and self._flush_interval_s > 0.0:
            self._ensure_flusher()

    def flush(self) -> None:
        with self._lock:
            self._last_flush = time.monotonic()
            if not self._raw_spans and not self._raw_kv:
                return
            batch = self._raw_spans
            self._raw_spans = []
            if self._jsonl_path is None:
                self._spans_truncated = True
                return
            kv, self._raw_kv = self._raw_kv, []
        dumps = json.dumps
        half = max(1, self._max_jsonl_bytes // 2) if self._max_jsonl_bytes > 0 else 0
        with self._io_lock:
            lines = [dumps(_kv_dict(*k), separators=(",", ":")) + "\n" for k in kv]
            last_rids = self._last_rids
            last_id_part = self._last_id_part
            for rids, ph, t0, t1, dur, toks, dev_id, pid in batch:
                if rids != last_rids:
                    if len(rids) == 1:
                        last_id_part = f'"request_id":{dumps(rids[0])}'
                    else:
                        last_id_part = f'"request_ids":{dumps(rids, separators=(",", ":"))}'
                    last_rids = rids
                if dev_id is None:
                    lines.append(
                        f'{{{last_id_part},"phase":"{ph}",'
                        f'"start_ns":{t0},"end_ns":{t1},"duration_ns":{dur},"tokens":{toks},"pid":{pid}}}\n'
                    )
                else:
                    lines.append(
                        f'{{{last_id_part},"phase":"{ph}",'
                        f'"start_ns":{t0},"end_ns":{t1},"duration_ns":{dur},"tokens":{toks},"pid":{pid},"device_id":{dev_id}}}\n'
                    )
            self._last_rids = last_rids
            self._last_id_part = last_id_part
            payload = "".join(lines).encode("utf-8")
            now = time.monotonic()
            if self._retry_after > 0.0 and now < self._retry_after:
                self._need_incomplete_marker = True
                with self._lock:
                    self._spans_truncated = True
                return
            try:
                if (
                    half > 0
                    and self._jsonl_bytes > 0
                    and self._jsonl_bytes + len(payload) > half
                    and self._jsonl_path.exists()
                ):
                    self._close_fh()
                    os.replace(self._jsonl_path, self._jsonl_old_path)
                    if self._has_old_jsonl:
                        with self._lock:
                            self._spans_truncated = True
                        self._need_incomplete_marker = True
                    self._has_old_jsonl = True
                    self._jsonl_bytes = 0
                cur_pid = os.getpid()
                if self._jsonl_fh is None or self._jsonl_fh_pid != cur_pid:
                    self._close_fh()
                    self._jsonl_fh = self._jsonl_path.open("ab", buffering=0)
                    self._jsonl_fh_pid = cur_pid
                prefix = b'{"incomplete":true}\n' if self._need_incomplete_marker else b""
                data = prefix + payload
                self._jsonl_fh.write(data)
                self._jsonl_bytes += len(data)
                self._retry_after = 0.0
                self._need_incomplete_marker = False
            except OSError as exc:
                self._close_fh()
                self._retry_after = time.monotonic() + self._retry_interval_s
                self._need_incomplete_marker = True
                with self._lock:
                    self._spans_truncated = True
                if not self._warned_write_err:
                    self._warned_write_err = True
                    print(
                        f"warning: cuproof serving span write failed ({exc}); spans will be incomplete",
                        file=sys.stderr,
                    )

    @property
    def spans(self) -> list[dict]:
        with self._lock:
            raw = list(self._raw_spans)
        out = []
        for rids, ph, t0, t1, dur, toks, dev_id, pid in raw:
            for rid in rids:
                d = {
                    "request_id": rid,
                    "phase": ph,
                    "start_ns": t0,
                    "end_ns": t1,
                    "duration_ns": dur,
                    "tokens": toks,
                    "pid": pid,
                }
                if dev_id is not None:
                    d["device_id"] = dev_id
                out.append(d)
        return out

    def _phase_lid(self, phase: str) -> int:
        lid = self._phase_lids.get(phase)
        if lid is not None:
            return lid
        tag = _PHASE_TAGS[phase]
        lid = int(self._intern_layer(tag.encode())) if self._intern_layer is not None else 0
        self._phase_lids[phase] = lid
        return lid

    def phase(self, request_id: str, phase: str, tokens: int = 0) -> _PhaseCtx:
        if phase not in _TRACKED:
            raise ValueError(f"phase must be one of {sorted(_TRACKED)}")
        rid = request_id if type(request_id) is str else str(request_id)
        return _PhaseCtx(self, (rid,), phase, tokens)

    def track_batch(self, request_ids: list[str] | tuple[str, ...], phase: str, tokens: int = 0) -> _PhaseCtx:
        if phase not in _TRACKED:
            raise ValueError(f"phase must be one of {sorted(_TRACKED)}")
        return _PhaseCtx(self, tuple(r if type(r) is str else str(r) for r in request_ids), phase, tokens)

    def save(self, path: str | None = None) -> Path:
        self._stop_ev.set()
        target = Path(path) if path else self.out_path
        if target is None:
            raise ValueError("no output path specified")
        with self._io_lock:
            self._close_fh()
            if self._jsonl_path is not None and self._jsonl_path.exists():
                dst_jsonl = target.with_suffix(target.suffix + ".spans.jsonl")
                if dst_jsonl.resolve() != self._jsonl_path.resolve():
                    shutil.copyfile(self._jsonl_path, dst_jsonl)
                    if self._jsonl_old_path is not None and self._jsonl_old_path.exists():
                        shutil.copyfile(self._jsonl_old_path, target.with_suffix(target.suffix + ".spans.jsonl.old"))
        with self._lock:
            reqs = {k: dict(v) for k, v in self.requests.items()}
            raw_kv = list(self._raw_kv)
            trunc = self._spans_truncated
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        tmp.write_text(
            json.dumps(
                {"requests": reqs, "spans": self.spans, "kv_steps": [_kv_dict(*k) for k in raw_kv], "spans_truncated": trunc},
                indent=2,
            )
            + "\n"
        )
        os.replace(tmp, target)
        return target
