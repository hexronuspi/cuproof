from bisect import bisect_right

from .kv_cache import summarize_kv
from ..core.native import display_name
from .tracker import _PHASES, _PHASE_IDX, _PHASE_SET


def _parse_req_layer(layer: str) -> tuple[str, str] | None:
    if not layer.startswith("req:"):
        return None
    idx = layer.rfind(":")
    if idx <= 3:
        return None
    phase = layer[idx + 1 :]
    if phase not in _PHASE_SET:
        return None
    return layer[4:idx], phase


def analyze_request_trace(
    events: list[dict],
    request_id: str | None = None,
    spans: dict | list[dict] | None = None,
    top_k: int = 5,
    procs: list[dict] | None = None,
) -> dict:
    if request_id is not None and type(request_id) is not str:
        request_id = str(request_id)
    reqs: dict[str, list] = {}
    span_pids: set[int] = set()
    raw_meta = spans.get("requests", {}) if isinstance(spans, dict) else {}
    req_meta = (
        raw_meta
        if all(type(k) is str for k in raw_meta)
        else {(k if type(k) is str else str(k)): v for k, v in raw_meta.items()}
    )
    truncated = bool(spans.get("spans_truncated", False)) if isinstance(spans, dict) else False
    raw_spans = spans.get("spans", ()) if isinstance(spans, dict) else (spans if isinstance(spans, list) else ())

    if truncated:
        for rid, meta in req_meta.items():
            reqs[rid] = [
                int(meta.get("queue_ns", 0)),
                int(meta.get("prefill_ns", 0)),
                int(meta.get("decode_ns", 0)),
                [0, 0, 0],
                int(meta.get("prompt_tokens", 0)),
                int(meta.get("decode_tokens", 0)),
                {},
            ]

    span_starts: list[int] = []
    span_groups: list[tuple[int, int, tuple[str, ...], int, int | None, int | None, int]] = []
    max_span_dur = 0
    has_span_devs = False
    if raw_spans:
        grp_map: dict[tuple[int, int, int, int | None, int | None, int], list[str] | tuple[str, ...]] = {}
        reqs_get0 = reqs.get
        last_src_rids = None
        last_tup_rids: tuple[str, ...] = ()
        for s in raw_spans:
            ph = s["phase"]
            if type(ph) is not str:
                ph = str(ph)
            pi = _PHASE_IDX.get(ph)
            if pi is None:
                continue
            rids_s = s.get("request_ids")
            is_batch = isinstance(rids_s, list)
            if is_batch and rids_s is not last_src_rids:
                if not all(type(x) is str for x in rids_s):
                    rids_s = [x if type(x) is str else str(x) for x in rids_s]
            st = s.get("start_ns", 0)
            en = s.get("end_ns", 0)
            dev_id = s.get("device_id")
            if dev_id is not None:
                if type(dev_id) is not int:
                    dev_id = int(dev_id)
                has_span_devs = True
            sp_pid = s.get("pid")
            if sp_pid is not None:
                if type(sp_pid) is not int:
                    sp_pid = int(sp_pid)
                span_pids.add(sp_pid)
            dur_s = s.get("duration_ns")
            if dur_s is None:
                dur_s = en - st if en > st else 0
            toks = s.get("tokens", 0)
            dtoks = toks if toks > 0 else 1
            wt = toks if toks > 0 else 1
            if pi != 0:
                gk = (st, en, pi, dev_id, sp_pid, wt)
                if en - st > max_span_dur:
                    max_span_dur = en - st
                existing = grp_map.get(gk)
                if is_batch:
                    if existing is None:
                        if rids_s is last_src_rids:
                            grp_map[gk] = last_tup_rids
                        else:
                            last_src_rids = rids_s
                            last_tup_rids = tuple(rids_s)
                            grp_map[gk] = last_tup_rids
                    elif type(existing) is list:
                        existing.extend(rids_s)
                    else:
                        grp_map[gk] = [*existing, *rids_s]
                else:
                    rid0 = s["request_id"]
                    if type(rid0) is not str:
                        rid0 = str(rid0)
                    if existing is None:
                        grp_map[gk] = [rid0]
                    elif type(existing) is list:
                        existing.append(rid0)
                    else:
                        grp_map[gk] = [*existing, rid0]
            if is_batch:
                for rid in rids_s:
                    r = reqs_get0(rid)
                    if r is None:
                        r = [0, 0, 0, [0, 0, 0], 0, 0, {}]
                        reqs[rid] = r
                    if not (truncated and rid in req_meta):
                        r[pi] += dur_s
                        if pi == 1 and toks > 0:
                            r[4] += toks
                        elif pi == 2:
                            r[5] += dtoks
            else:
                rid = s["request_id"]
                if type(rid) is not str:
                    rid = str(rid)
                r = reqs_get0(rid)
                if r is None:
                    r = [0, 0, 0, [0, 0, 0], 0, 0, {}]
                    reqs[rid] = r
                if not (truncated and rid in req_meta):
                    r[pi] += dur_s
                    if pi == 1 and toks > 0:
                        r[4] += toks
                    elif pi == 2:
                        r[5] += dtoks
        span_groups = [
            (st, en, rids if type(rids) is tuple else tuple(rids), pi, dev_id, sp_pid, wt)
            for (st, en, pi, dev_id, sp_pid, wt), rids in grp_map.items()
        ]
        grp_map.clear()
        del grp_map
        span_groups.sort(key=lambda x: x[0])
        span_starts = [x[0] for x in span_groups]

    if not truncated:
        for rid, meta in req_meta.items():
            if rid not in reqs:
                reqs[rid] = [
                    int(meta.get("queue_ns", 0)),
                    int(meta.get("prefill_ns", 0)),
                    int(meta.get("decode_ns", 0)),
                    [0, 0, 0],
                    int(meta.get("prompt_tokens", 0)),
                    int(meta.get("decode_tokens", 0)),
                    {},
                ]

    layer_cache: dict[str, tuple[str, int] | None] = {}
    has_spans = bool(span_starts)
    reqs_get = reqs.get
    lcache_get = layer_cache.get
    ppid_of: dict[int, int] | None = (
        {int(p["pid"]): int(p["ppid"]) for p in procs if p.get("pid") and p.get("ppid")} if procs else None
    )
    owner_cache: dict[int, int | None] = {}
    owner_get = owner_cache.get
    _MISS = object()

    def _resolve_owner(pid: int, ppid: int) -> int | None:
        nonlocal ppid_of
        if pid in span_pids:
            owner_cache[pid] = pid
            return pid
        if ppid and ppid in span_pids:
            owner_cache[pid] = ppid
            return ppid
        if ppid_of is None:
            ppid_of = {}
            if isinstance(events, list):
                for e0 in events:
                    p0 = e0.get("pid")
                    pp0 = e0.get("ppid")
                    if p0 and pp0:
                        ppid_of[int(p0)] = int(pp0)
        if pid and ppid:
            ppid_of[pid] = ppid
        cur = ppid or ppid_of.get(pid, 0)
        seen = {pid}
        found: int | None = None
        while cur and cur not in seen and len(seen) < 8:
            if cur in span_pids:
                found = cur
                break
            seen.add(cur)
            cur = ppid_of.get(cur, 0)
        owner_cache[pid] = found
        return found

    def _credit(rid: str, pi: int, dur: float, kname: str, cnt: int = 1):
        if request_id is not None and rid != request_id:
            return
        r = reqs_get(rid)
        if r is None:
            r = [0, 0, 0, [0, 0, 0], 0, 0, {}]
            reqs[rid] = r
        r[3][pi] += dur
        key = (pi, kname)
        kmap = r[6]
        acc = kmap.get(key)
        if acc is None:
            kmap[key] = [dur, cnt]
        else:
            acc[0] += dur
            acc[1] += cnt

    coalesced: dict[tuple[int, tuple[str, ...]], dict[str, list]] = {}
    n_groups = len(span_groups)
    grp_km: list[dict[str, list] | None] = [None] * n_groups
    for j in range(n_groups):
        sp = span_groups[j]
        rids = sp[2]
        if request_id is not None:
            if request_id not in rids:
                continue
            rids = (request_id,)
        ck = (sp[3], rids)
        km = coalesced.get(ck)
        if km is None:
            km = {}
            coalesced[ck] = km
        grp_km[j] = km
    matched: list[int] = []
    unattributed_events = 0
    unattributed_gpu_ns = 0
    multi_engine = len(span_pids) > 1
    _bisect_right = bisect_right
    has_span_pids = bool(span_pids)
    single_span_pid = next(iter(span_pids)) if len(span_pids) == 1 else None
    no_overlap = n_groups > 0 and all(span_groups[i][1] < span_groups[i + 1][0] for i in range(n_groups - 1))
    win_start = span_groups[0][0] if n_groups else 0
    win_end = max((sp[1] for sp in span_groups), default=0)
    last_j = -1
    last_st = 0
    last_en = -1
    last_dev = None
    last_pid = None
    last_inv_n = 0.0
    last_km: dict[str, list] | None = None
    last_km_get = None
    if no_overlap and not has_span_devs and request_id is None:
        _get_d = dict.get
        for ev in events:
            try:
                layer = ev["layer"]
                ts = ev["timestamp_ns"]
                dur = ev["duration_ns"]
                kname = ev["kernel"]
                ev_pid = ev["pid"]
            except KeyError:
                layer = _get_d(ev, "layer")
                ts = _get_d(ev, "timestamp_ns", 0)
                dur = _get_d(ev, "duration_ns", 0)
                kname = _get_d(ev, "kernel") or _get_d(ev, "name", "unknown")
                ev_pid = _get_d(ev, "pid")
            if layer:
                parsed_i = lcache_get(layer)
                if parsed_i is None and layer not in layer_cache:
                    p = _parse_req_layer(layer)
                    parsed_i = (p[0], _PHASE_IDX[p[1]]) if p is not None else None
                    layer_cache[layer] = parsed_i
                if parsed_i is not None:
                    _credit(parsed_i[0], parsed_i[1], dur, kname or "unknown")
                    continue
            if not (last_st <= ts <= last_en):
                nxt = last_j + 1
                if 0 <= nxt < n_groups and span_groups[nxt][0] <= ts <= span_groups[nxt][1]:
                    j = nxt
                    sp = span_groups[j]
                else:
                    hi = _bisect_right(span_starts, ts)
                    if hi == 0:
                        continue
                    j = hi - 1
                    sp = span_groups[j]
                    if ts > sp[1]:
                        if win_start <= ts <= win_end:
                            unattributed_events += 1
                            unattributed_gpu_ns += dur
                        continue
                last_j = j
                last_st = sp[0]
                last_en = sp[1]
                last_pid = sp[5]
                last_inv_n = 1.0 if sp[2] else 0.0
                last_km = grp_km[j]
                last_km_get = last_km.get if last_km is not None else None
            if has_span_pids and last_pid is not None and ev_pid and ev_pid != single_span_pid:
                owner_pid = owner_get(ev_pid, _MISS)
                if owner_pid is _MISS:
                    owner_pid = _resolve_owner(int(ev_pid), int(_get_d(ev, "ppid") or 0))
                if owner_pid is not None and last_pid != owner_pid:
                    if win_start <= ts <= win_end:
                        unattributed_events += 1
                        unattributed_gpu_ns += dur
                    continue
            if last_inv_n and last_km is not None:
                if not kname:
                    kname = ev.get("name", "unknown")
                try:
                    acc = last_km[kname]
                    acc[0] += dur
                    acc[1] += 1
                except KeyError:
                    last_km[kname] = [dur, 1]
    elif no_overlap:
        req_is_none = request_id is None
        _get_d = dict.get
        for ev in events:
            layer = _get_d(ev, "layer")
            if layer:
                parsed_i = lcache_get(layer)
                if parsed_i is None and layer not in layer_cache:
                    p = _parse_req_layer(layer)
                    parsed_i = (p[0], _PHASE_IDX[p[1]]) if p is not None else None
                    layer_cache[layer] = parsed_i
                if parsed_i is not None:
                    _credit(parsed_i[0], parsed_i[1], _get_d(ev, "duration_ns", 0), _get_d(ev, "kernel") or _get_d(ev, "name", "unknown"))
                    continue
            ts = _get_d(ev, "timestamp_ns", 0)
            dur = _get_d(ev, "duration_ns", 0)
            if not (last_st <= ts <= last_en):
                nxt = last_j + 1
                if 0 <= nxt < n_groups and span_groups[nxt][0] <= ts <= span_groups[nxt][1]:
                    j = nxt
                    sp = span_groups[j]
                else:
                    hi = _bisect_right(span_starts, ts)
                    if hi == 0:
                        continue
                    j = hi - 1
                    sp = span_groups[j]
                    if ts > sp[1]:
                        if win_start <= ts <= win_end:
                            unattributed_events += 1
                            unattributed_gpu_ns += dur
                        continue
                last_j = j
                last_st = sp[0]
                last_en = sp[1]
                last_dev = sp[4]
                last_pid = sp[5]
                n_act = len(sp[2])
                last_inv_n = (1.0 / n_act) if n_act else 0.0
                last_km = grp_km[j]
                last_km_get = last_km.get if last_km is not None else None
            if has_span_devs and last_dev is not None:
                ev_dev = _get_d(ev, "device_id")
                if ev_dev is not None and last_dev != ev_dev:
                    if win_start <= ts <= win_end:
                        unattributed_events += 1
                        unattributed_gpu_ns += dur
                    continue
            if has_span_pids and last_pid is not None:
                ev_pid = _get_d(ev, "pid")
                if ev_pid and ev_pid != single_span_pid:
                    owner_pid = owner_get(ev_pid, _MISS)
                    if owner_pid is _MISS:
                        owner_pid = _resolve_owner(int(ev_pid), int(_get_d(ev, "ppid") or 0))
                    if owner_pid is not None and last_pid != owner_pid:
                        if win_start <= ts <= win_end:
                            unattributed_events += 1
                            unattributed_gpu_ns += dur
                        continue
            if last_inv_n and last_km is not None:
                kname = _get_d(ev, "kernel") or _get_d(ev, "name", "unknown")
                acc = last_km_get(kname)
                if req_is_none:
                    if acc is None:
                        last_km[kname] = [dur, 1]
                    else:
                        acc[0] += dur
                        acc[1] += 1
                else:
                    share = dur * last_inv_n
                    if acc is None:
                        last_km[kname] = [share, 1]
                    else:
                        acc[0] += share
                        acc[1] += 1
    else:
        for ev in events:
            layer = ev.get("layer")
            if layer:
                parsed_i = lcache_get(layer)
                if parsed_i is None and layer not in layer_cache:
                    p = _parse_req_layer(layer)
                    parsed_i = (p[0], _PHASE_IDX[p[1]]) if p is not None else None
                    layer_cache[layer] = parsed_i
                if parsed_i is not None:
                    _credit(parsed_i[0], parsed_i[1], ev.get("duration_ns", 0), ev.get("kernel") or ev.get("name", "unknown"))
                    continue
            if not has_spans:
                continue
            ts = ev.get("timestamp_ns", 0)
            dur = ev.get("duration_ns", 0)
            ev_dev = ev.get("device_id") if has_span_devs else None
            ev_pid = ev.get("pid") if has_span_pids else None
            if ev_pid:
                owner_pid = owner_get(ev_pid, _MISS)
                if owner_pid is _MISS:
                    owner_pid = _resolve_owner(int(ev_pid), int(ev.get("ppid") or 0))
            else:
                owner_pid = None
            hi = _bisect_right(span_starts, ts)
            if hi == 0:
                continue
            lo = _bisect_right(span_starts, ts - max_span_dur) - 1 if hi > 1 else 0
            if lo < 0:
                lo = 0
            matched.clear()
            total_weight = 0
            first_sp_pid = None
            ambiguous_engine = False
            check_ambig = bool(ev_pid) and owner_pid is None and multi_engine
            for j in range(lo, hi):
                sp = span_groups[j]
                if ts <= sp[1]:
                    if ev_dev is not None and sp[4] is not None and sp[4] != ev_dev:
                        continue
                    if owner_pid is not None and sp[5] is not None and sp[5] != owner_pid:
                        continue
                    if check_ambig and sp[5] is not None:
                        if first_sp_pid is None:
                            first_sp_pid = sp[5]
                        elif sp[5] != first_sp_pid:
                            ambiguous_engine = True
                    matched.append(j)
                    total_weight += len(sp[2]) * sp[6]
            if ambiguous_engine or (total_weight == 0 and win_start <= ts <= win_end):
                unattributed_events += 1
                unattributed_gpu_ns += dur
                continue
            if total_weight:
                kname = ev.get("kernel") or ev.get("name", "unknown")
                for j in matched:
                    km = grp_km[j]
                    if km is None:
                        continue
                    share = dur * span_groups[j][6] / total_weight
                    acc = km.get(kname)
                    if acc is None:
                        km[kname] = [share, 1]
                    else:
                        acc[0] += share
                        acc[1] += 1

    defer_div = no_overlap and request_id is None
    for (pi, rids), km in coalesced.items():
        if not km:
            continue
        inv_n = (1.0 / len(rids)) if defer_div else 1.0
        target_rs = [reqs[rid] for rid in rids]
        for kname, (tot_share, cnt) in km.items():
            if defer_div:
                tot_share *= inv_n
            key = (pi, kname)
            for r in target_rs:
                r[3][pi] += tot_share
                kmap = r[6]
                acc = kmap.get(key)
                if acc is None:
                    kmap[key] = [tot_share, cnt]
                else:
                    acc[0] += tot_share
                    acc[1] += cnt

    out_reqs = []
    for rid, r in reqs.items():
        if request_id is not None and rid != request_id:
            continue
        gpu = r[3]
        q_ns = r[0] or gpu[0]
        p_ns = r[1] or gpu[1]
        d_ns = r[2] or gpu[2]
        tot_ns = q_ns + p_ns + d_ns
        if q_ns >= p_ns and q_ns >= d_ns:
            dom_i = 0
        elif p_ns >= d_ns:
            dom_i = 1
        else:
            dom_i = 2
        dom = _PHASES[dom_i]
        dom_gpu = gpu[dom_i] or 1
        dom_kernels = [
            {
                "kernel": kname,
                "phase": _PHASES[pi],
                "total_ms": round(ns / 1e6, 3),
                "count": cnt,
                "phase_gpu_pct": round(ns * 100.0 / dom_gpu, 1),
            }
            for (pi, kname), (ns, cnt) in r[6].items()
            if pi == dom_i
        ]
        if not dom_kernels:
            all_gpu = (gpu[0] + gpu[1] + gpu[2]) or 1
            dom_kernels = [
                {
                    "kernel": kname,
                    "phase": _PHASES[pi],
                    "total_ms": round(ns / 1e6, 3),
                    "count": cnt,
                    "phase_gpu_pct": round(ns * 100.0 / all_gpu, 1),
                }
                for (pi, kname), (ns, cnt) in r[6].items()
            ]
        dom_kernels.sort(key=lambda x: x["total_ms"], reverse=True)
        out_reqs.append(
            {
                "request_id": rid,
                "total_ms": round(tot_ns / 1e6, 3),
                "queue_ms": round(q_ns / 1e6, 3),
                "prefill_ms": round(p_ns / 1e6, 3),
                "decode_ms": round(d_ns / 1e6, 3),
                "ttft_ms": round((q_ns + p_ns) / 1e6, 3),
                "tpot_ms": round((d_ns / 1e6) / r[5], 3) if r[5] > 0 else None,
                "prompt_tokens": r[4],
                "decode_tokens": r[5],
                "dominant_phase": dom,
                "top_kernels": dom_kernels[:top_k],
            }
        )
    out_reqs.sort(key=lambda x: x["total_ms"], reverse=True)
    return {
        "incomplete": truncated,
        "kv_cache": summarize_kv(spans.get("kv_steps", [])) if isinstance(spans, dict) else None,
        "unattributed_events": unattributed_events,
        "unattributed_gpu_ms": round(unattributed_gpu_ns / 1e6, 3),
        "request_count": len(out_reqs),
        "slowest_request": out_reqs[0] if out_reqs else None,
        "requests": out_reqs,
    }


def format_serving_markdown(res: dict) -> str:
    lines = [f"## cuproof Serving Breakdown ({res['request_count']} requests)", ""]
    if res.get("incomplete"):
        lines.extend(["> Warning: serving span data is incomplete (some spans were dropped or rotated).", ""])
    if res.get("unattributed_events", 0) > 0:
        lines.extend([
            f"> Note: {res['unattributed_events']} GPU kernel(s) ({res.get('unattributed_gpu_ms', 0)} ms) could not be linked to a specific engine and were excluded.",
            "",
        ])
    if kv := res.get("kv_cache"):
        hit = "n/a" if kv["prefix_hit_pct"] is None else f"{kv['prefix_hit_pct']}%"
        lines.extend([f"KV cache: peak {kv['peak_used_pct']}% used, prefix hit rate {hit}, {kv['preempted']} preempted, nearly full for {kv['nearly_full_ms']} ms.", ""])
    if not res["requests"]:
        lines.append("No request spans matched.")
        return "\n".join(lines)
    lines.append("| Request | Total (ms) | Queue | Prefill | Decode | TTFT | Dominant | Top Kernel |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |")
    for r in res["requests"][:20]:
        tk = display_name(r["top_kernels"][0]["kernel"]) if r["top_kernels"] else "-"
        lines.append(
            f"| {r['request_id']} | {r['total_ms']} | {r['queue_ms']} | {r['prefill_ms']} | "
            f"{r['decode_ms']} | {r['ttft_ms']} | {r['dominant_phase']} | `{tk}` |"
        )
    return "\n".join(lines)
