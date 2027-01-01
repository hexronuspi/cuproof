import functools
import threading
import time

FIELDS = ("used", "total", "hits", "queries", "preempted", "swapped")
_current = threading.local()


def _num(obj, *names) -> int:
    for n in names:
        v = getattr(obj, n, None)
        if callable(v):
            v = v()
        if isinstance(v, (int, float)):
            return int(v)
    return 0


class KvProbe:
    def __init__(self):
        self._prev, self._cur = [-1] * len(FIELDS), [0] * len(FIELDS)
        self._hits = self._queries = 0
        self._tapped: set[int] = set()

    def _tap(self, mgr) -> None:
        self._tapped.add(id(mgr))
        make = getattr(mgr, "make_prefix_cache_stats", None)
        if not callable(make):
            return

        @functools.wraps(make)
        def wrapped():
            s = make()
            if s is not None:
                self._hits += _num(s, "hits")
                self._queries += _num(s, "queries")
            return s

        mgr.make_prefix_cache_stats = wrapped

    def _changed(self) -> list[int] | None:
        if self._cur == self._prev:
            return None
        self._prev[:] = self._cur
        return self._cur[:]

    def vllm(self, schedulers) -> list[int] | None:
        cur = self._cur
        cur[:] = (0,) * len(cur)
        for s in schedulers:
            mgr = getattr(s, "kv_cache_manager", None)
            if mgr is not None:
                if id(mgr) not in self._tapped:
                    self._tap(mgr)
                pool = getattr(mgr, "block_pool", mgr)
                total, free = _num(pool, "num_gpu_blocks"), _num(pool, "get_num_free_blocks")
            else:
                mgr = getattr(s, "block_manager", None)
                if mgr is None:
                    continue
                total, free = _num(mgr, "num_total_gpu_blocks"), _num(mgr, "get_num_free_gpu_blocks")
                cur[2] += _num(mgr, "prefix_cache_hits")
                cur[3] += _num(mgr, "prefix_cache_queries")
            cur[0] += total - free
            cur[1] += total
            waiting = getattr(s, "waiting", None) or ()
            cur[4] += _num(s, "num_cumulative_preemption") or sum(
                getattr(getattr(r, "status", None), "name", "") == "PREEMPTED" for r in waiting
            )
            cur[5] += len(getattr(s, "swapped", None) or ())
        cur[2] += self._hits
        cur[3] += self._queries
        return self._changed() if cur[1] else None

    def sglang(self, sched, batch, prefill: bool) -> list[int] | None:
        tree = getattr(sched, "tree_cache", None)
        if tree is None:
            return None
        if hasattr(tree, "cache_hit_tokens"):
            self._hits, self._queries = _num(tree, "cache_hit_tokens"), _num(tree, "total_prompt_tokens")
        elif prefill:
            for r in batch.reqs:
                self._hits += _num(r, "cached_tokens")
                self._queries += len(getattr(r, "origin_input_ids", None) or ())
        held, idle = _num(tree, "protected_size"), _num(tree, "evictable_size")
        total = _num(sched, "max_total_num_tokens") or held + idle
        self._cur[:] = (held, total, self._hits, self._queries, _num(sched, "num_retracted_reqs"), 0)
        return self._changed()


def summarize_kv(steps: list[dict]) -> dict | None:
    if not steps:
        return None
    by_pid: dict[int, list[dict]] = {}
    peak_used = 0.0
    peak_swapped = 0
    for s in steps:
        by_pid.setdefault(s["pid"], []).append(s)
        u = 100.0 * s["used"] / max(s["total"], 1)
        if u > peak_used:
            peak_used = u
        sw = s["swapped"]
        if sw > peak_swapped:
            peak_swapped = sw
    hits = queries = preempted = full_ns = 0
    for v in by_pid.values():
        v.sort(key=lambda s: s["ts_ns"])
        end = v[-1]
        hits += end["hits"]
        queries += end["queries"]
        preempted += max(s["preempted"] for s in v)
        for i in range(len(v) - 1):
            a = v[i]
            if a["used"] >= 0.95 * a["total"]:
                full_ns += v[i + 1]["ts_ns"] - a["ts_ns"]
    return {
        "peak_used_pct": round(peak_used, 1),
        "prefix_hit_pct": round(100.0 * hits / queries, 1) if queries else None,
        "preempted": preempted,
        "peak_swapped": peak_swapped,
        "nearly_full_ms": round(full_ns / 1e6, 3),
    }


class transfer_request:
    def __init__(self, request_id: str):
        self._rid = request_id

    def __enter__(self):
        self._prev = getattr(_current, "rid", "")
        _current.rid = self._rid

    def __exit__(self, *_exc):
        _current.rid = self._prev


def _record(get_tracker, rid: str, t0: int, dur: int) -> None:
    get_tracker()._record_batch((rid or getattr(_current, "rid", "") or "unknown",), "kv_transfer", t0, t0 + dur, dur, 0)


#un-tested: NIXL and Mooncake releases
def patch_nixl(cls, get_tracker, now=time.time_ns) -> None:
    names, active = {}, {}

    def creating(orig):
        @functools.wraps(orig)
        def wrapped(self, *args, **kwargs):
            handle = orig(self, *args, **kwargs)
            msg = kwargs.get("notif_msg", "")
            names[id(handle)] = msg.decode(errors="replace") if isinstance(msg, bytes) else str(msg)
            return handle

        return wrapped

    def started(orig):
        @functools.wraps(orig)
        def wrapped(self, handle, *args, **kwargs):
            active[id(handle)] = now()
            return finish(handle, orig(self, handle, *args, **kwargs))

        return wrapped

    def finish(handle, state):
        if state in ("DONE", "ERR"):
            t0, rid = active.pop(id(handle), None), names.pop(id(handle), "")
            if t0 is not None and state == "DONE":
                _record(get_tracker, rid, t0, now() - t0)
        return state

    def polled(orig):
        return functools.wraps(orig)(lambda self, handle, *a, **k: finish(handle, orig(self, handle, *a, **k)))

    for wrap, methods in ((creating, ("initialize_xfer", "make_prepped_xfer")), (started, ("transfer",)), (polled, ("check_xfer_state",))):
        for m in methods:
            if hasattr(cls, m):
                setattr(cls, m, wrap(getattr(cls, m)))


def patch_mooncake(cls, get_tracker, now=time.time_ns) -> None:
    def timed(orig):
        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            t0 = now()
            rc = orig(*args, **kwargs)
            _record(get_tracker, "", t0, now() - t0)
            return rc

        return wrapped

    for m in ("transfer_sync", "transfer_sync_write", "transfer_sync_read", "batch_transfer_sync_write", "batch_transfer_sync_read"):
        if hasattr(cls, m):
            setattr(cls, m, timed(getattr(cls, m)))


def _node(spans: dict, events) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for s in sorted(spans["spans"], key=lambda s: s["start_ns"]):
        for rid in s.get("request_ids") or (s["request_id"],):
            r = out.setdefault(rid, {"queue": 0, "prefill": 0, "kv_transfer": 0, "first_decode": 0})
            if s["phase"] == "decode":
                r["first_decode"] = r["first_decode"] or s["duration_ns"]
            else:
                r[s["phase"]] += s["duration_ns"]
    tagged: dict[str, int] = {}
    for e in events:
        comm = e.get("comm_id") or ""
        if comm.startswith("kv_xfer:"):
            rid = comm[8:]
            tagged[rid] = tagged.get(rid, 0) + e["duration_ns"]
    for rid, ns in tagged.items():
        r = out.setdefault(rid, {"queue": 0, "prefill": 0, "kv_transfer": 0, "first_decode": 0})
        r["kv_transfer"] = r["kv_transfer"] or ns
    return out


def merge_nodes(prefill: tuple[dict, object], decode: tuple[dict, object]) -> dict:
    p, d = _node(*prefill), _node(*decode)
    ms = lambda ns: round(ns / 1e6, 3)
    rows = []
    for rid in p.keys() & d.keys():
        a, b = p[rid], d[rid]
        parts = {
            "queue_ms": a["queue"],
            "prefill_compute_ms": a["prefill"],
            "kv_transfer_ms": max(a["kv_transfer"], b["kv_transfer"]),
            "decode_first_token_ms": b["first_decode"],
        }
        rows.append(
            {
                "request_id": rid,
                "ttft_ms": ms(sum(parts.values())),
                **{k: ms(v) for k, v in parts.items()},
                "decode_queue_ms": ms(b["queue"]),
                "dominant": max(parts, key=parts.get).removesuffix("_ms"),
            }
        )
    rows.sort(key=lambda r: r["ttft_ms"], reverse=True)
    return {"requests": rows, "only_prefill": sorted(p.keys() - d.keys()), "only_decode": sorted(d.keys() - p.keys())}


def format_merged_markdown(res: dict) -> str:
    cols = ("ttft_ms", "queue_ms", "prefill_compute_ms", "kv_transfer_ms", "decode_first_token_ms", "dominant")
    lines = [f"## cuproof Disaggregated TTFT ({len(res['requests'])} requests)", ""]
    lines += ["| Request | TTFT (ms) | Queue | Prefill | KV transfer | First decode | Dominant |", "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    lines += ["| " + " | ".join([r["request_id"], *(str(r[c]) for c in cols)]) + " |" for r in res["requests"][:20]]
    lost = len(res["only_prefill"]) + len(res["only_decode"])
    return "\n".join(lines + ([f"\n> {lost} request(s) were seen on only one node."] if lost else []))
