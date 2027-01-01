from __future__ import annotations

from collections import Counter, defaultdict
import math
import threading

from .. import RuleContext
from ..analysis.diff import diff_summaries
from ..analysis.fingerprint import compare_env
from ..analysis.pm_counters import _ROLES, classify
from ..analyzers.host_bubble import detect_gpu_idle_gaps
from ..core.events import ALLOC, FREE, MEMCPY, SYNC, TELEMETRY
from ..core.native import display_name, iter_events
from ..distributed import analyze_parallelism, attribute_nccl_straggler
from ..serving import _parse_jsonl_tolerant, analyze_request_trace, load_spans
from .store import StoreBackend

_CAPTURE_STATES = {0: "IDLE", 1: "ARMED", 2: "CAPTURING", 3: "DONE", 4: "TIMEOUT", 5: "ERROR", 6: "SKIPPED", 7: "OVERFLOW"}
_SYNC_LABELS = {"sync:stream": "cudaStreamSynchronize", "sync:context": "cudaDeviceSynchronize", "sync:event": "cudaEventSynchronize", "sync:stream_wait": "cudaStreamWaitEvent"}
_MEMCPY_LABELS = {"memcpy:H2D": "H2D", "memcpy:D2H": "D2H", "memcpy:D2D": "D2D", "memcpy:P2P": "P2P", "memcpy:H2H": "H2H", "memset:D": "Memset"}
_MAX_TL_EVENTS = 3600
_TIME_BINS = 120


def _merge_union_ns(spans: list[tuple[int, int]]) -> int:
    if not spans:
        return 0
    spans.sort()
    tot, cs, ce = 0, spans[0][0], spans[0][1]
    for s, e in spans[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            tot += ce - cs
            cs, ce = s, e
    return tot + (ce - cs)


def _overlap_ns(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    if not a or not b:
        return 0
    a.sort()
    b.sort()
    i = j = tot = 0
    na, nb = len(a), len(b)
    while i < na and j < nb:
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def _is_nccl(name: str, comm_id: str) -> bool:
    return bool(comm_id) or "nccl" in name.lower()


def _bucket_layer(layer: str, kernel: str, kind: int, comm_id: str) -> str:
    if kind in (MEMCPY, SYNC):
        return "memcpy_sync"
    if _is_nccl(kernel, comm_id):
        return "comm"
    low = f"{layer} {kernel}".lower()
    if "moe" in low or "expert" in low or "router" in low:
        return "moe"
    if "attn" in low or "flash" in low or "sdpa" in low or "rope" in low or "rotary" in low:
        return "attn"
    if "mlp" in low or "ffn" in low or "silu" in low or "gelu" in low or "gemm" in low:
        return "mlp"
    if "embed" in low or "lm_head" in low:
        return "embed"
    return "other"


class AnalyticsEngine:
    def __init__(self, store: StoreBackend):
        self.store = store
        self._lock = threading.Lock()
        self._inflight: dict[tuple, threading.Lock] = {}
        self._cache: dict[tuple, dict] = {}

    def _pm_by_kernel(self, run_id: str) -> tuple[dict, list[str]]:
        c = self.store.read_sidecar(run_id, ".counters.json")
        if isinstance(c, dict):
            return c.get("kernels", {}), c.get("errors", [])
        return {}, []

    def analyze_run(self, run_id: str) -> dict:
        key = self.store.run_cache_key(run_id)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                return hit
            klock = self._inflight.setdefault(key, threading.Lock())
        with klock:
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None:
                    return hit
            return self._compute_run(run_id, key)

    def _compute_run(self, run_id: str, key: tuple) -> dict:

        summary = self.store.read_run_summary(run_id)
        pm_map, pm_errors = self._pm_by_kernel(run_id)
        host_samples = self.store.read_sidecar(run_id, ".host_samples.json") or []

        k_spans_all: list[tuple[int, int]] = []
        k_spans_dev: dict[int, list[tuple[int, int]]] = defaultdict(list)
        k_spans_stream: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
        comp_spans: dict[int, list[tuple[int, int]]] = defaultdict(list)
        comm_spans: dict[int, list[tuple[int, int]]] = defaultdict(list)
        stream_stats: dict[tuple[int, int], list] = defaultdict(lambda: [0, 0, 0, 0, 0, []])
        dev_kcnt: Counter = Counter()
        dev_ksum: Counter = Counter()
        dev_graph: Counter = Counter()
        dev_h2d: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        dev_d2h: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        pid_stats: dict[int, list] = defaultdict(lambda: [0, 0, set(), set()])
        sankey_pl: Counter = Counter()
        sankey_ls: Counter = Counter()
        sankey_sk: Counter = Counter()
        step_buckets: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        step_spans: dict[int, list[tuple[int, int]]] = defaultdict(list)
        xfer_stats: dict[str, list] = defaultdict(lambda: [0, 0, 0, []])
        sync_stats: dict[str, list] = defaultdict(lambda: [0, 0, 0, set(), set()])
        pm_pts: list[tuple[int, str, float]] = []
        alloc_pts: list[tuple[int, int]] = []
        tl_raw: list[dict] = []

        t_min = 0
        t_max = 0
        total_k = 0
        small_k = 0
        graph_k = 0
        total_records = 0

        for batch in self.store.iter_run_events(run_id, telemetry=True):
            for ev in batch:
                total_records += 1
                ts = ev["timestamp_ns"]
                dur = ev["duration_ns"]
                end = ts + dur
                kind = ev["kind"]
                dev = ev["device_id"]
                sid = ev["stream_id"]
                pid = ev["pid"]
                kn = ev["kernel"]
                ly = ev["layer"] or "untagged"
                comm = ev["comm_id"]
                step = ev["step"]
                gid = ev["graph_id"]

                if ts > 0:
                    if t_min == 0 or ts < t_min:
                        t_min = ts
                    if end > t_max:
                        t_max = end

                if len(tl_raw) < _MAX_TL_EVENTS and kind != TELEMETRY:
                    tl_raw.append(ev)

                if kind == 1:
                    total_k += 1
                    if dur < 10_000:
                        small_k += 1
                    if gid:
                        graph_k += 1
                        dev_graph[dev] += 1
                    k_spans_all.append((ts, end))
                    k_spans_dev[dev].append((ts, end))
                    k_spans_stream[(dev, sid)].append((ts, end))
                    if _is_nccl(kn, comm):
                        comm_spans[dev].append((ts, end))
                    else:
                        comp_spans[dev].append((ts, end))
                    dev_kcnt[dev] += 1
                    dev_ksum[dev] += dur
                    st = stream_stats[(dev, sid)]
                    st[0] += 1
                    st[1] += dur
                    st[2] += 1 if gid else 0
                    if _is_nccl(kn, comm):
                        st[3] += 1
                    ps = pid_stats[pid]
                    ps[0] += 1
                    ps[1] += dur
                    ps[2].add(dev)
                    ps[3].add(sid)

                    disp = display_name(kn)
                    sm_lbl = f"S{sid} {'Graph' if gid else ('NCCL' if _is_nccl(kn, comm) else 'Eager')}"
                    l_short = ly.split("@")[0].strip() or "untagged"
                    sankey_pl[(f"PID {pid}" if pid else "PID 0", l_short)] += dur
                    sankey_ls[(l_short, sm_lbl)] += dur
                    sankey_sk[(sm_lbl, disp)] += dur

                    if step > 0:
                        bname = _bucket_layer(ly, disp, kind, comm)
                        step_buckets[step][bname] += dur / 1e6
                        step_spans[step].append((ts, end))

                elif kind == TELEMETRY and kn.startswith("pm:"):
                    if kn.startswith("pm:error:"):
                        msg = kn[9:]
                        if msg not in pm_errors:
                            pm_errors.append(msg)
                    else:
                        role = _ROLES.get(kn[3:])
                        if role:
                            pm_pts.append((ts, role, dur / 1000.0))
                elif kind == ALLOC:
                    alloc_pts.append((ts, dur * 64))
                elif kind == FREE:
                    alloc_pts.append((ts, -dur * 64))
                elif kind == MEMCPY:
                    lbl = _MEMCPY_LABELS.get(kn, kn)
                    nb = ev["correlation_id"]
                    xs = xfer_stats[lbl]
                    xs[0] += 1
                    xs[1] += nb
                    xs[2] += dur
                    if len(xs[3]) < 4096:
                        xs[3].append(dur)
                    if kn == "memcpy:H2D":
                        dev_h2d[dev][0] += nb
                        dev_h2d[dev][1] += dur
                    elif kn == "memcpy:D2H":
                        dev_d2h[dev][0] += nb
                        dev_d2h[dev][1] += dur
                    stream_stats[(dev, sid)][4] += 1
                    if step > 0:
                        step_buckets[step]["memcpy_sync"] += dur / 1e6
                elif kind == SYNC:
                    lbl = _SYNC_LABELS.get(kn, kn)
                    ys = sync_stats[lbl]
                    ys[0] += 1
                    ys[1] += dur
                    if dur > ys[2]:
                        ys[2] = dur
                    ys[3].add(f"S{sid}")
                    if ly and ly != "untagged":
                        ys[4].add(ly)
                    if step > 0:
                        step_buckets[step]["memcpy_sync"] += dur / 1e6

        wall_ns = max(1, t_max - t_min) if t_max > t_min else 0
        union_all = _merge_union_ns(k_spans_all)
        sum_all = sum(dev_ksum.values())
        true_busy = round(100.0 * union_all / wall_ns, 1) if wall_ns else 0.0
        idle_pct = round(max(0.0, 100.0 - true_busy), 1) if wall_ns else 0.0
        overlap_x = round(sum_all / union_all, 2) if union_all else 0.0

        tot_comm = sum(_merge_union_ns(v) for v in comm_spans.values())
        tot_ov = sum(_overlap_ns(comp_spans[d], comm_spans[d]) for d in comm_spans)
        comm_ov_pct = round(100.0 * tot_ov / tot_comm, 1) if tot_comm else 0.0

        gaps = []
        if len(k_spans_all) > 1:
            k_spans_all.sort()
            pe = k_spans_all[0][1]
            for s, e in k_spans_all[1:]:
                if s > pe:
                    gaps.append(s - pe)
                if e > pe:
                    pe = e
        gaps.sort()
        med_gap_us = round(gaps[len(gaps) // 2] / 1e3, 1) if gaps else 0.0
        launch_kps = round(total_k / (wall_ns / 1e6), 2) if wall_ns else 0.0

        q_vals = [v.get("queue_avg_ns", 0) for v in summary.get("kernels", {}).values() if v.get("queue_avg_ns", 0) > 0]
        q_vals.sort()
        q_p50_us = round(q_vals[len(q_vals) // 2] / 1e3, 1) if q_vals else 0.0
        q_p99_us = round(q_vals[int(0.99 * (len(q_vals) - 1))] / 1e3, 1) if q_vals else 0.0

        devices = []
        all_devs = sorted(set(dev_kcnt) | set(dev_h2d) | set(dev_d2h))
        if not all_devs and summary.get("env", {}).get("device_count", 0) > 0:
            all_devs = list(range(summary["env"]["device_count"]))
        gpu_name = summary.get("env", {}).get("gpu_name", "GPU")
        for d in all_devs:
            du = _merge_union_ns(k_spans_dev[d])
            ds = dev_ksum[d]
            dc = dev_kcnt[d]
            db = round(100.0 * du / wall_ns, 1) if wall_ns else 0.0
            d_comm = _merge_union_ns(comm_spans[d])
            d_cov = round(100.0 * _overlap_ns(comp_spans[d], comm_spans[d]) / d_comm, 1) if d_comm else 0.0
            h2d_b, h2d_ns = dev_h2d[d]
            d2h_b, d2h_ns = dev_d2h[d]
            devices.append({
                "id": d,
                "name": f"GPU {d} · {gpu_name.replace('NVIDIA GeForce ', '')}",
                "true_busy_pct": db,
                "idle_pct": round(max(0.0, 100.0 - db), 1) if wall_ns else 0.0,
                "overlap_x": round(ds / du, 2) if du else 0.0,
                "comm_overlap_pct": d_cov,
                "active_ms": round(du / 1e6, 2),
                "idle_ms": round(max(0, wall_ns - du) / 1e6, 2) if wall_ns else 0.0,
                "kernels": dc,
                "streams": sum(1 for (gd, _) in stream_stats if gd == d),
                "graph_pct": round(100.0 * dev_graph[d] / dc, 1) if dc else 0.0,
                "h2d_gbs": round(h2d_b / h2d_ns, 2) if h2d_ns else 0.0,
                "d2h_gbs": round(d2h_b / d2h_ns, 2) if d2h_ns else 0.0,
            })

        streams = []
        for (d, sid), (kc, kns, gc, nc, mc, _) in sorted(stream_stats.items()):
            su = _merge_union_ns(k_spans_stream[(d, sid)])
            role = "NCCL Comm" if nc > kc * 0.5 else ("Memcpy DMA" if mc > kc else "Compute")
            sp_list = k_spans_stream[(d, sid)]
            sg = []
            if len(sp_list) > 1:
                sp_list.sort()
                pe = sp_list[0][1]
                for s, e in sp_list[1:]:
                    if s > pe:
                        sg.append(s - pe)
                    if e > pe:
                        pe = e
            streams.append({
                "gpu": d,
                "stream": sid,
                "role": role,
                "busy_pct": round(100.0 * su / wall_ns, 1) if wall_ns else 0.0,
                "kernels": kc,
                "total_ms": round(kns / 1e6, 2),
                "avg_gap_us": round((sum(sg) / len(sg)) / 1e3, 1) if sg else 0.0,
                "graph_pct": round(100.0 * gc / kc, 1) if kc else 0.0,
            })

        procs_hdr = summary.get("procs", [])
        ppid_of = {p["pid"]: p.get("ppid", 0) for p in procs_hdr}
        all_pids = sorted(set(pid_stats) | set(ppid_of))
        topo_children = []
        for pid in all_pids:
            cnt, dur, devs, sids = pid_stats.get(pid, [0, 0, set(), set()])
            topo_children.append({
                "pid": pid,
                "ppid": ppid_of.get(pid, 0),
                "rank": summary.get("rank", -1),
                "gpus": sorted(devs),
                "streams": sorted(sids),
                "events_s": round(cnt / (wall_ns / 1e9), 1) if wall_ns else 0.0,
                "active_ms": round(dur / 1e6, 2),
                "capture": _CAPTURE_STATES.get(summary.get("capture_status", 0), "IDLE"),
            })

        sankey = _build_sankey(sankey_pl, sankey_ls, sankey_sk, pm_map)

        steps = []
        for st in sorted(step_buckets)[-24:]:
            b = step_buckets[st]
            ss = step_spans.get(st, [])
            hb = 0.0
            if len(ss) > 1:
                ss.sort()
                s_wall = ss[-1][1] - ss[0][0]
                s_busy = _merge_union_ns(ss)
                hb = round(max(0, s_wall - s_busy) / 1e6, 2)
            steps.append({
                "step": st,
                "embed": round(b.get("embed", 0.0), 2),
                "attn": round(b.get("attn", 0.0), 2),
                "mlp": round(b.get("mlp", 0.0), 2),
                "moe": round(b.get("moe", 0.0), 2),
                "comm": round(b.get("comm", 0.0), 2),
                "memcpy_sync": round(b.get("memcpy_sync", 0.0), 2),
                "host_bubble": hb,
                "other": round(b.get("other", 0.0), 2),
            })

        transfers = []
        for lbl, (cnt, nb, ns, durs) in sorted(xfer_stats.items(), key=lambda kv: -kv[1][1]):
            durs.sort()
            p99 = round(durs[int(0.99 * (len(durs) - 1))] / 1e3, 1) if durs else 0.0
            transfers.append({
                "kind": lbl,
                "count": cnt,
                "bytes": nb,
                "total_ms": round(ns / 1e6, 2),
                "bw_gbs": round(nb / ns, 2) if ns else 0.0,
                "p99_us": p99,
            })

        syncs = [
            {
                "api": lbl,
                "count": cnt,
                "total_ms": round(ns / 1e6, 2),
                "max_ms": round(mx / 1e6, 2),
                "stream": ",".join(sorted(sts)[:3]) or "—",
                "caller": ", ".join(sorted(callers)[:2]) or "—",
            }
            for lbl, (cnt, ns, mx, sts, callers) in sorted(sync_stats.items(), key=lambda kv: -kv[1][1])
        ]

        ts_series = _build_time_series(t_min, t_max, k_spans_all, pm_pts, alloc_pts, summary)

        idle_bubbles = []
        if tl_raw:
            tl_k = [e for e in tl_raw if e["kind"] == 1]
            raw_gaps = detect_gpu_idle_gaps(tl_k, min_gap_ms=5.0)
            for g in raw_gaps[:64]:
                idle_bubbles.append({
                    "start_us": round((g["start_ns"] - t_min) / 1e3, 1),
                    "end_us": round((g["end_ns"] - t_min) / 1e3, 1),
                    "gap_ms": g["gap_ms"],
                    "next_kernel": display_name(g["next_kernel"]),
                    "host_cause": "",
                })
        host_trace = []
        if host_samples and t_min:
            for hs in host_samples[:1200]:
                hts = hs.get("ts_ns", 0)
                if hts < t_min or hts > t_max:
                    continue
                stk = hs.get("stack") or []
                host_trace.append({
                    "start_us": round((hts - t_min) / 1e3, 1),
                    "dur_us": round(hs.get("dur_ns", 10_000_000) / 1e3, 1),
                    "tid": hs.get("tid", 0),
                    "off": bool(hs.get("off_cpu")),
                    "wait": hs.get("wait", ""),
                    "stack": " → ".join(stk[-3:]) if isinstance(stk, list) else str(stk),
                })

        tl_events = [
            {
                "event_id": e["event_id"],
                "timestamp_ns": e["timestamp_ns"],
                "rel_us": round((e["timestamp_ns"] - t_min) / 1e3, 1) if t_min else 0.0,
                "duration_ns": e["duration_ns"],
                "bytes": e["correlation_id"] if e["kind"] == MEMCPY else 0,
                "kernel": _MEMCPY_LABELS.get(e["kernel"], _SYNC_LABELS.get(e["kernel"], display_name(e["kernel"]))),
                "mangled": e["kernel"],
                "layer": f"{e['layer']} @ {e['source']}" if e["source"] else e["layer"],
                "step": e["step"],
                "stream_id": e["stream_id"],
                "device_id": e["device_id"],
                "pid": e["pid"],
                "ppid": e["ppid"],
                "graph_id": e["graph_id"],
                "graph_node_id": e["graph_node_id"],
                "comm_id": e["comm_id"],
                "kind": e["kind"],
                "flags": e["flags"],
            }
            for e in tl_raw
        ]

        res = {
            "summary": summary,
            "pm_map": pm_map,
            "pm_errors": pm_errors,
            "t_min": t_min,
            "t_max": t_max,
            "wall_ns": wall_ns,
            "total_records": total_records,
            "timeline_series": ts_series,
            "tl_events": tl_events,
            "host_trace": host_trace,
            "idle_bubbles": idle_bubbles,
            "flow": {
                "metrics": {
                    "true_busy_pct": true_busy,
                    "idle_bubble_pct": idle_pct,
                    "overlap_factor": overlap_x,
                    "comm_overlap_pct": comm_ov_pct,
                    "small_kernel_pct": round(100.0 * small_k / total_k, 1) if total_k else 0.0,
                    "small_kernel_count": small_k,
                    "launch_kps": launch_kps,
                    "median_gap_us": med_gap_us,
                    "graph_pct": round(100.0 * graph_k / total_k, 1) if total_k else 0.0,
                    "eager_pct": round(100.0 * (total_k - graph_k) / total_k, 1) if total_k else 0.0,
                    "queue_p50_us": q_p50_us,
                    "queue_p99_us": q_p99_us,
                },
                "devices": devices,
                "streams": streams,
                "topology": topo_children,
                "sankey": sankey,
                "steps": steps,
                "transfers": transfers,
                "syncs": syncs,
            },
        }
        if not run_id.startswith("shm://"):
            with self._lock:
                if len(self._cache) > 16:
                    self._cache.clear()
                self._cache[key] = res
        return res

    def query_kernels(self, run_id: str, q: str = "", bound: str = "", sort: str = "sum_ns", dir_: int = -1, page: int = 1, limit: int = 15) -> dict:
        an = self.analyze_run(run_id)
        summary = an["summary"]
        pm_map = an["pm_map"]
        rows = []
        for mangled, k in summary.get("kernels", {}).items():
            pm = pm_map.get(mangled) or pm_map.get(k.get("display", "")) or {}
            bnd = pm.get("bound") or (classify(pm) if pm else "")
            p50 = k.get("p50_ns", 0)
            p99 = k.get("p99_ns", 0)
            grid = k.get("grid")
            blk = k.get("block")
            rows.append({
                "mangled": mangled,
                "display": k.get("display", mangled),
                "demangled": k.get("demangled", mangled),
                "bound": bnd,
                "count": k.get("count", 0),
                "sum_ns": k.get("sum_ns", 0),
                "min_ns": k.get("min_ns", 0),
                "p50_ns": p50,
                "p95_ns": k.get("p95_ns", 0),
                "p99_ns": p99,
                "max_ns": k.get("max_ns", 0),
                "jitter": round(p99 / p50, 2) if p50 else 0.0,
                "occ_pct": k.get("occ_pct"),
                "regs": k.get("regs"),
                "smem_b": k.get("smem_b"),
                "grid": "×".join(map(str, grid)) if grid else "",
                "block": "×".join(map(str, blk)) if blk else "",
                "queue_us": round(k["queue_avg_ns"] / 1e3, 1) if k.get("queue_avg_ns") else None,
                "graph_pct": k.get("graph_pct"),
                "flags": k.get("flags_mask", 0),
                "pm": pm,
                "hist": [{"lo": lo, "count": cnt} for lo, cnt in k.get("hist", [])],
            })
        all_count = len(rows)
        total_ns = sum(r["sum_ns"] for r in rows) or 1
        if q:
            ql = q.lower()
            rows = [r for r in rows if ql in r["display"].lower() or ql in r["demangled"].lower() or ql in r["bound"].lower()]
        if bound:
            rows = [r for r in rows if r["bound"] == bound]

        def _skey(r):
            if sort.startswith("pm."):
                return r["pm"].get(sort[3:], -1)
            v = r.get(sort)
            return "" if v is None and isinstance(r.get("display"), str) and sort == "display" else (-1 if v is None else v)

        rows.sort(key=_skey, reverse=(dir_ < 0))
        total = len(rows)
        start = max(0, (page - 1) * limit)
        return {
            "total": total,
            "allCount": all_count,
            "total_ns": total_ns,
            "page": page,
            "limit": limit,
            "rows": rows[start : start + limit],
            "roofline": [
                {
                    "mangled": r["mangled"],
                    "display": r["display"],
                    "bound": r["bound"],
                    "sum_ns": r["sum_ns"],
                    "pm": r["pm"],
                }
                for r in rows[:200]
                if r["pm"]
            ],
            "pm_errors": an["pm_errors"],
            "pm_series": [
                {k: pt[k] for k in ("t", "pm_sm", "pm_dram", "pm_tc", "pm_l2", "pm_stall") if k in pt}
                for pt in an["timeline_series"]
                if "pm_sm" in pt or "pm_dram" in pt
            ],
        }

    def query_events(self, run_id: str, q: str = "", kind: str = "", stream: str = "", page: int = 1, limit: int = 25) -> dict:
        an = self.analyze_run(run_id)
        t_min = an["t_min"]
        ql = q.lower()
        k_want = int(kind) if kind.isdigit() else None
        s_want = int(stream) if stream.isdigit() else None
        start = max(0, (page - 1) * limit)
        end = start + limit
        matched = 0
        out = []
        for batch in self.store.iter_run_events(run_id, telemetry=True):
            for e in batch:
                if k_want is not None and e["kind"] != k_want:
                    continue
                if s_want is not None and e["stream_id"] != s_want:
                    continue
                if ql:
                    disp = display_name(e["kernel"])
                    if ql not in disp.lower() and ql not in e["layer"].lower() and ql not in e["comm_id"].lower():
                        continue
                if start <= matched < end:
                    out.append({
                        "event_id": e["event_id"],
                        "timestamp_ns": e["timestamp_ns"],
                        "rel_us": round((e["timestamp_ns"] - t_min) / 1e3, 1) if t_min else 0.0,
                        "duration_ns": e["duration_ns"],
                        "bytes": e["correlation_id"] if e["kind"] == MEMCPY else 0,
                        "kernel": _MEMCPY_LABELS.get(e["kernel"], _SYNC_LABELS.get(e["kernel"], display_name(e["kernel"]))),
                        "mangled": e["kernel"],
                        "layer": f"{e['layer']} @ {e['source']}" if e["source"] else e["layer"],
                        "step": e["step"],
                        "stream_id": e["stream_id"],
                        "device_id": e["device_id"],
                        "pid": e["pid"],
                        "ppid": e["ppid"],
                        "graph_id": e["graph_id"],
                        "graph_node_id": e["graph_node_id"],
                        "comm_id": e["comm_id"],
                        "kind": e["kind"],
                        "flags": e["flags"],
                    })
                matched += 1
        return {
            "total": matched,
            "page": page,
            "limit": limit,
            "rows": out,
            "streams": sorted({s["stream"] for s in an["flow"]["streams"]}),
            "tl_events": an["tl_events"],
            "host_trace": an["host_trace"],
            "idle_bubbles": an["idle_bubbles"],
        }

    def query_explain(self, run_id: str, baseline_id: str | None = None) -> dict:
        an = self.analyze_run(run_id)
        summary = dict(an["summary"])
        lp = self.store.resolve_local_path(run_id)
        if lp is not None:
            summary["events_path"] = str(lp)
        hs = self.store.read_sidecar(run_id, ".host_samples.json")
        if isinstance(hs, list):
            summary["host_samples"] = hs
        if an["pm_map"]:
            summary["pm_counters"] = an["pm_map"]
        base = self.store.read_run_summary(baseline_id) if baseline_id else {}
        causes = []
        try:
            ctx = RuleContext(summary=summary, baseline=base)
            nodes = ctx.explain(None, analyzers=["env", "roofline", "memory", "host_bubble"])
            causes = [
                {
                    "analyzer": n.analyzer,
                    "confidence": n.confidence,
                    "summary": n.summary,
                    "evidence": n.evidence,
                    "suggestions": [{"kind": sg.kind, "target": sg.target, "value": sg.value} for sg in n.suggestions],
                }
                for n in nodes
            ]
        except Exception as exc:
            causes = [{"analyzer": "explain", "confidence": "ERROR", "summary": str(exc), "evidence": {}, "suggestions": []}]

        flame = _build_host_flame(hs) if isinstance(hs, list) and hs else None
        return {"causes": causes, "host_flame": flame, "host_samples_count": len(hs) if isinstance(hs, list) else 0}

    def query_memory(self, run_id: str, page: int = 1, limit: int = 12) -> dict:
        an = self.analyze_run(run_id)
        oom = self.store.read_sidecar(run_id, ".oom_report.json")
        if not isinstance(oom, dict):
            oom = None
        top = (oom or {}).get("top", [])
        start = max(0, (page - 1) * limit)
        return {
            "alloc": an["summary"].get("alloc", {}),
            "oom": {**oom, "top": top[start : start + limit], "top_total": len(top)} if oom else None,
            "vram_series": [
                {"t": pt["t"], "vram_gb": pt["vram_gb"]}
                for pt in an["timeline_series"]
                if "vram_gb" in pt
            ],
            "page": page,
            "limit": limit,
        }

    def query_serving(self, run_id: str, q: str = "", phase: str = "", sort: str = "total_ms", dir_: int = -1, page: int = 1, limit: int = 15) -> dict:
        lp = self.store.resolve_local_path(run_id)
        if lp is None:
            return {"available": False, "requests": [], "total": 0, "summary": {}, "kv_series": []}
        stem = lp.with_suffix("")
        sp_path = next((c for c in (lp.parent / f"{lp.name}.spans.jsonl", lp.parent / f"{stem.name}.spans.jsonl", lp.parent / "spans.jsonl") if c.is_file()), None)
        if not sp_path:
            return {"available": False, "requests": [], "total": 0, "summary": {}, "kv_series": []}
        if sp_path.suffix == ".jsonl":
            kv_steps: list[dict] = []
            sp_list, inc = _parse_jsonl_tolerant(sp_path, expand=False, kv=kv_steps)
            spans = {"requests": {}, "spans": sp_list, "kv_steps": kv_steps, "spans_truncated": inc}
        else:
            spans = load_spans(str(sp_path), expand=False)
        procs = self.store.read_run_summary(run_id).get("procs")
        res = analyze_request_trace(iter_events(str(lp)), spans=spans, top_k=5, procs=procs)
        reqs = list(res.get("requests", {}).values()) if isinstance(res.get("requests"), dict) else list(res.get("requests", []))
        if q:
            ql = q.lower()
            reqs = [r for r in reqs if ql in str(r.get("request_id", "")).lower() or any(ql in str(k.get("kernel", "")).lower() for k in r.get("top_kernels", []))]
        if phase:
            reqs = [r for r in reqs if r.get("dominant_phase") == phase]
        reqs.sort(key=lambda r: r.get(sort, 0) or 0, reverse=(dir_ < 0))
        total = len(reqs)
        start = max(0, (page - 1) * limit)
        kv = res.get("kv_cache") if isinstance(res.get("kv_cache"), dict) else {}
        return {
            "available": True,
            "total": total,
            "page": page,
            "limit": limit,
            "summary": {k: v for k, v in res.items() if k != "requests"},
            "requests": reqs[start : start + limit],
            "kv_series": kv.get("samples", []),
        }

    def query_diff(self, base_id: str, cand_id: str, q: str = "", status: str = "", page: int = 1, limit: int = 15) -> dict:
        if not base_id or not cand_id:
            return {"available": False, "rows": [], "total": 0}
        bs = self.store.read_run_summary(base_id)
        cs = self.store.read_run_summary(cand_id)
        drift = compare_env(bs.get("env", {}), cs.get("env", {}))
        dres = diff_summaries(bs, cs)
        reg_map = {r["kernel"]: r for r in dres.regressions}
        imp_map = {r["kernel"]: r for r in dres.improvements}
        bk, ck = bs.get("kernels", {}), cs.get("kernels", {})
        rows = []
        for k in sorted(set(bk) & set(ck)):
            bp, cp = bk[k].get("p50_ns", 0), ck[k].get("p50_ns", 0)
            pct = round(((cp - bp) / bp) * 100.0, 2) if bp > 0 else 0.0
            if k in reg_map:
                st, pv = "REGRESSION", reg_map[k].get("p_value", 0.0)
            elif k in imp_map:
                st, pv = "IMPROVED", imp_map[k].get("p_value", 0.0)
            else:
                st, pv = "UNCHANGED", 1.0
            rows.append({
                "kernel": bk[k].get("display", display_name(k)),
                "mangled": k,
                "base_p50_ns": bp,
                "cand_p50_ns": cp,
                "delta_pct": pct,
                "p_value": pv,
                "status": st,
            })
        all_rows = rows
        if q:
            ql = q.lower()
            rows = [r for r in rows if ql in r["kernel"].lower()]
        if status:
            rows = [r for r in rows if r["status"] == status]
        rows.sort(key=lambda r: abs(r["delta_pct"]), reverse=True)
        total = len(rows)
        start = max(0, (page - 1) * limit)
        return {
            "available": True,
            "base": base_id,
            "cand": cand_id,
            "verdict": dres.status,
            "exit_code": dres.exit_code,
            "reasons": dres.reasons,
            "warnings": dres.warnings,
            "drift": drift,
            "regressions": len(dres.regressions),
            "improvements": len(dres.improvements),
            "volcano": all_rows[:300],
            "total": total,
            "page": page,
            "limit": limit,
            "rows": rows[start : start + limit],
        }

    def query_distributed(self) -> dict:
        runs = self.store.list_runs()
        traces: dict[int, list[dict]] = {}
        nodes: dict[int, int] = {}
        for r in runs:
            if r.get("live") or r.get("rank", -1) < 0:
                continue
            p = self.store.resolve_local_path(r["id"])
            if p is None:
                continue
            rk = int(r["rank"])
            if rk in traces:
                continue
            traces[rk] = [
                e
                for e in iter_events(str(p), telemetry=True)
                if e["kind"] == 2 or _is_nccl(e["kernel"], e["comm_id"])
            ]
            nodes[rk] = rk // 8
        if len(traces) < 2:
            return {"available": False, "ranks": [], "findings": []}
        try:
            reps = attribute_nccl_straggler(traces)
            pa = analyze_parallelism(traces, nodes)
            return {
                "available": True,
                "stragglers": [
                    {
                        "comm_id": x.comm_id,
                        "seq": x.collective_seq,
                        "straggler_rank": x.straggler_rank,
                        "waiting_ranks": x.waiting_ranks,
                        "arrival_skew_ms": x.arrival_skew_ms,
                        "max_stall_ms": x.max_stall_ms,
                        "summary": x.cause.summary,
                    }
                    for x in reps
                ],
                "parallelism": pa,
            }
        except Exception as exc:
            return {"available": False, "error": str(exc), "ranks": [], "findings": []}

    def query_bundles(self) -> dict:
        files = [f for f in self.store.list_files() if f["kind"] == "bundle"]
        reports = self.store.read_json_glob(("*replay*.json", "*autotune*.json", "*compare_gpus*.json"))
        return {"available": bool(files or reports), "bundles": files, "reports": [{"file": n, "data": d} for n, d in reports]}

    def query_numerical(self) -> dict:
        items = self.store.read_json_glob(("*nan*.json", "*sdc*.json", "*fp32*.json", "*provenance*.json", "*ablation*.json"))
        return {"available": bool(items), "reports": [{"file": n, "data": d} for n, d in items]}

    def query_hardware(self) -> dict:
        items = self.store.read_json_glob(("*canary*.json", "*calibrate*.json"))
        canary, calibrate = [], None
        for _, d in items:
            if isinstance(d, dict) and ("devices" in d or "checks" in d or "status" in d):
                canary.append(d)
            elif isinstance(d, dict) and ("hbm_gbs" in d or "sm_p50_us" in d or "memory" in d):
                calibrate = d
            elif isinstance(d, list):
                canary.extend(d)
        return {"available": bool(canary or calibrate), "canary": canary, "calibrate": calibrate}

    def query_alerts(self, q: str = "", sev: str = "", page: int = 1, limit: int = 15) -> dict:
        items = self.store.read_json_glob(("*alerts*.jsonl", "*alerts*.json"))
        rows = []
        for _, data in items:
            if isinstance(data, list):
                rows.extend(data)
            elif isinstance(data, dict):
                rows.append(data)
        rows.reverse()
        if q:
            ql = q.lower()
            rows = [r for r in rows if ql in str(r).lower()]
        if sev:
            rows = [r for r in rows if str(r.get("severity", "")).upper() == sev.upper()]
        total = len(rows)
        start = max(0, (page - 1) * limit)
        return {"total": total, "page": page, "limit": limit, "rows": rows[start : start + limit]}


def _build_sankey(pl: Counter, ls: Counter, sk: Counter, pm_map: dict) -> dict:
    if not pl:
        return {"cols": [], "nodes": [], "links": []}
    pal = ["#5794f2", "#73bf69", "#ff9830", "#b877d9", "#32c5ff", "#f2495c", "#56d4c0", "#fade2a"]
    top_p = {k for k, _ in Counter({p: v for (p, _), v in pl.items()}).most_common(4)}
    top_l = {k for k, _ in Counter({l: v for (_, l), v in pl.items()}).most_common(6)}
    top_s = {k for k, _ in Counter({s: v for (_, s), v in ls.items()}).most_common(6)}
    top_k = {k for k, _ in Counter({k: v for (_, k), v in sk.items()}).most_common(6)}

    nodes, idx, links = [], {}, []

    def add_node(col: int, lbl: str) -> str:
        key = (col, lbl)
        if key not in idx:
            nid = f"n{len(nodes)}"
            idx[key] = nid
            nodes.append({"id": nid, "c": col, "lbl": lbl, "col": pal[len(nodes) % len(pal)]})
        return idx[key]

    kb = Counter()
    for (p, l), ns in pl.items():
        if p in top_p and l in top_l:
            links.append([add_node(0, p), add_node(1, l), round(ns / 1e6, 2)])
    for (l, s), ns in ls.items():
        if l in top_l and s in top_s:
            links.append([add_node(1, l), add_node(2, s), round(ns / 1e6, 2)])
    for (s, k), ns in sk.items():
        if s in top_s and k in top_k:
            links.append([add_node(2, s), add_node(3, k), round(ns / 1e6, 2)])
            pm = pm_map.get(k) or {}
            bnd = pm.get("bound") or (classify(pm) if pm else "UNPROFILED")
            kb[(k, bnd)] += ns
    for (k, b), ns in kb.items():
        links.append([add_node(3, k), add_node(4, b), round(ns / 1e6, 2)])
    return {"cols": ["Process", "Layer", "Stream/Mode", "Top Kernel", "Bottleneck"], "nodes": nodes, "links": links}


def _build_time_series(t_min: int, t_max: int, k_spans: list[tuple[int, int]], pm_pts: list, alloc_pts: list, summary: dict) -> list[dict]:
    if not t_min or t_max <= t_min:
        return []
    wall = t_max - t_min
    nbins = min(_TIME_BINS, max(10, int(wall // 10_000_000) or 10))
    bw = wall / nbins
    busy = [0.0] * nbins
    for s, e in k_spans:
        i0 = max(0, min(nbins - 1, int((s - t_min) / bw)))
        i1 = max(0, min(nbins - 1, int((e - t_min) / bw)))
        for bi in range(i0, i1 + 1):
            bs = t_min + bi * bw
            be = bs + bw
            ov = min(e, be) - max(s, bs)
            if ov > 0:
                busy[bi] += ov
    pm_sum = [defaultdict(float) for _ in range(nbins)]
    pm_cnt = [defaultdict(int) for _ in range(nbins)]
    for ts, role, val in pm_pts:
        bi = max(0, min(nbins - 1, int((ts - t_min) / bw)))
        pm_sum[bi][role] += val
        pm_cnt[bi][role] += 1
    alloc_pts.sort()
    cur_b = 0
    ai = 0
    series = []
    for i in range(nbins):
        be = t_min + (i + 1) * bw
        while ai < len(alloc_pts) and alloc_pts[ai][0] <= be:
            cur_b = max(0, cur_b + alloc_pts[ai][1])
            ai += 1
        pt: dict = {
            "t": round(((i + 0.5) * bw) / 1e9, 2),
            "gpu_busy": round(min(100.0, 100.0 * busy[i] / bw), 1),
        }
        if alloc_pts:
            pt["vram_gb"] = round(cur_b / (1 << 30), 3)
        for role, key in (("sm_pct", "pm_sm"), ("dram_pct", "pm_dram"), ("tensor_pct", "pm_tc"), ("l2_hit_pct", "pm_l2"), ("stalled_long_scoreboard", "pm_stall")):
            if pm_cnt[i][role]:
                pt[key] = round(pm_sum[i][role] / pm_cnt[i][role], 1)
        series.append(pt)
    return series


def _build_host_flame(samples: list[dict]) -> dict | None:
    root = {"name": "all host samples", "dur": 0.0, "kids": {}}
    for s in samples:
        dur = s.get("dur_ns", 10_000_000) / 1e6
        stk = s.get("stack") or ["[host]"]
        if isinstance(stk, str):
            stk = [stk]
        if s.get("wait"):
            stk = [*stk, f"wait:{s['wait']}"]
        cur = root
        cur["dur"] += dur
        for fr in stk[:12]:
            nxt = cur["kids"].get(fr)
            if nxt is None:
                nxt = {"name": fr, "dur": 0.0, "kids": {}}
                cur["kids"][fr] = nxt
            nxt["dur"] += dur
            cur = nxt

    def _pack(node: dict) -> dict:
        kids = sorted(node["kids"].values(), key=lambda x: -x["dur"])[:16]
        return {"name": node["name"], "dur": round(node["dur"], 2), "kids": [_pack(k) for k in kids]}

    return _pack(root) if root["dur"] > 0 else None
