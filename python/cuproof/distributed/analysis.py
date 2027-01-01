from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import re
from statistics import fmean, median, median_low

from .. import CauseNode
from ..gpu.calibrate import detect_outliers_mad
from ..analysis.diff import EXIT_INCONCLUSIVE, _check_run_integrity
from .parallel import parse_comm

_ENDS_TOGETHER = re.compile(r"all_?reduce|all_?gather|barrier", re.I)
_IB_WINDOW_NS = 2_000_000_000


@dataclass
class StragglerReport:
    collective_seq: int
    comm_id: str
    straggler_rank: int
    waiting_ranks: list[int]
    arrival_skew_ms: float
    max_stall_ms: float
    cause: CauseNode


def _detect_slow_items(
    values: list[float], min_gap_pct: float, higher_is_worse: bool
) -> list[dict]:
    valid = [(i, v) for i, v in enumerate(values) if v > 0]
    if len(valid) == 2:
        (i0, v0), (i1, v1) = valid
        if higher_is_worse:
            best_v, (wi, wv) = (v0, (i1, v1)) if v0 <= v1 else (v1, (i0, v0))
            gap = (wv - best_v) / best_v * 100.0
        else:
            best_v, (wi, wv) = (v0, (i1, v1)) if v0 >= v1 else (v1, (i0, v0))
            gap = (best_v - wv) / best_v * 100.0
        if gap > min_gap_pct:
            return [{"index": wi, "value": wv, "median": best_v, "delta_pct": round((wv - best_v) / best_v * 100.0, 2)}]
        return []
    return detect_outliers_mad(values, min_gap_pct=min_gap_pct, higher_is_worse=higher_is_worse)


def _group_collectives(rank_traces: dict[int, list[dict]]) -> tuple[dict, set[str], set[str]]:
    grouped: dict[tuple[str, int], list[tuple[int, dict]]] = {}
    grouped_get = grouped.get
    counts_by_comm: dict[str, dict[int, int]] = {}
    nccl_cache: dict[str, bool] = {}
    nccl_get = nccl_cache.get
    for rank, events in rank_traces.items():
        rk = int(rank)
        seq_counter: dict[str, int] = {}
        seq_get = seq_counter.get
        for ev in events:
            try:
                name = ev["kernel"]
            except KeyError:
                name = ev.get("name") or ""
            if not name:
                name = ev.get("name") or ""
            if type(name) is not str:
                name = str(name)
            try:
                is_nccl = nccl_cache[name]
            except KeyError:
                is_nccl = "nccl" in name.lower()
                nccl_cache[name] = is_nccl
            if not is_nccl and not ev.get("is_collective"):
                continue
            comm = ev.get("comm_id") or "default"
            if type(comm) is not str:
                comm = str(comm)
            seq = ev.get("seq")
            if seq is None:
                seq = seq_get(comm, 0)
            elif type(seq) is not int:
                seq = int(seq)
            seq_counter[comm] = seq + 1
            gk = (comm, seq)
            lst = grouped_get(gk)
            if lst is None:
                grouped[gk] = [(rk, ev)]
            else:
                lst.append((rk, ev))
        for comm, cnt in seq_counter.items():
            counts_by_comm.setdefault(comm, {})[rk] = cnt

    present = {int(r) for r in rank_traces}

    def _complete(comm: str, counts: dict[int, int]) -> bool:
        _, ranks, edge = parse_comm(comm)
        return counts.keys() == present & set(edge or ranks or present) and len(set(counts.values())) == 1

    valid = {comm for comm, rc in counts_by_comm.items() if _complete(comm, rc)}
    return grouped, valid, counts_by_comm.keys() - valid


def attribute_nccl_straggler(
    rank_traces: dict[int, list[dict]], min_gap_ms: float = 1.0
) -> list[StragglerReport]:
    grouped, valid_comms, _ = _group_collectives(rank_traces)
    reports: list[StragglerReport] = []
    min_gap_ns = min_gap_ms * 1e6
    half_gap_ns = min_gap_ns * 0.5
    keys = sorted(k for k in grouped if k[0] in valid_comms)
    for gk in keys:
        comm, seq = gk
        items = grouped[gk]
        n = len(items)
        if n < 2:
            continue
        durs = [(r, int(e.get("duration_ns", 0))) for r, e in items]
        straggler_rank, min_dur = min(durs, key=lambda x: x[1])
        sd = sorted(d for _, d in durs)
        max_dur = sd[-1]
        mid = n >> 1
        med_dur = sd[mid] if (n & 1) else 0.5 * (sd[mid - 1] + sd[mid])
        ref_dur = med_dur if n >= 3 else max_dur
        skew_ns = ref_dur - min_dur
        if skew_ns >= min_gap_ns:
            skew_ms = skew_ns / 1e6
            waiting = [r for r, d in durs if r != straggler_rank and (d - min_dur) >= half_gap_ns]
            max_stall_ms = max_dur / 1e6
        elif max_dur <= 1000:
            arrivals = [
                (r, int(e["timestamp_ns"] if "timestamp_ns" in e else e.get("start_ns", 0)))
                for r, e in items
            ]
            sa = sorted(s for _, s in arrivals)
            med_s = sa[mid] if (n & 1) else 0.5 * (sa[mid - 1] + sa[mid])
            straggler_rank, max_s = max(arrivals, key=lambda x: x[1])
            skew_ns = max_s - med_s
            if skew_ns < min_gap_ns:
                continue
            skew_ms = skew_ns / 1e6
            waiting = [r for r, s in arrivals if r != straggler_rank and (max_s - s) >= half_gap_ns]
            max_stall_ms = max_dur / 1e6
        else:
            continue
        cause = CauseNode(
            analyzer="nccl_straggler",
            summary=f"Rank {straggler_rank} arrived {skew_ms:.2f}ms late to {comm}#{seq}, stalling {len(waiting)} peer ranks",
            confidence="SUSPECTED",
            evidence={
                "comm_id": comm,
                "seq": seq,
                "straggler_rank": straggler_rank,
                "waiting_ranks": waiting,
                "arrival_skew_ms": round(skew_ms, 3),
                "max_stall_ms": round(max_stall_ms, 3),
            },
        )
        reports.append(
            StragglerReport(
                seq, comm, straggler_rank, waiting, round(skew_ms, 3), round(max_stall_ms, 3), cause
            )
        )
    return reports


def _start(e: dict) -> int:
    return int(e["timestamp_ns"] if "timestamp_ns" in e else e.get("start_ns", 0))


def _fit_offsets(obs: list[list[tuple]]) -> dict:
    delta = {node: 0.0 for ob in obs for node, _ in ob}
    for _ in range(200):
        per_node = defaultdict(list)
        for ob in obs:
            mu = fmean(end - delta[node] for node, end in ob)
            for node, end in ob:
                per_node[node].append(end - mu)
        new = {node: fmean(v) for node, v in per_node.items()}
        moved = max(abs(new[n] - delta[n]) for n in new)
        delta = new
        if moved < 1.0:
            break
    return delta


def align_clocks(grouped: dict, valid: set[str], node_of: dict) -> dict:
    group = {n: n for n in node_of.values()}

    def root(n):
        while group[n] != n:
            n = group[n]
        return n

    obs = []
    for (comm, _), items in grouped.items():
        nodes = {node_of[r] for r, _ in items}
        if comm in valid and len(nodes) > 1 and _ENDS_TOGETHER.search(str(items[0][1].get("kernel") or items[0][1].get("name"))):
            ends = [(node_of[r], _start(e) + int(e.get("duration_ns", 0))) for r, e in items]
            obs.append([(n, end - ends[0][1]) for n, end in ends])
            for n in nodes:
                group[root(n)] = root(ends[0][0])
    fit = _fit_offsets(obs) if obs else {}

    def spread(ob):
        rel = [end - fit[n] for n, end in ob]
        return max(rel) - min(rel)

    residuals = [spread(ob) for ob in obs]
    if len(obs) > 2:
        cut = 5 * median(residuals) + 1.0
        kept = [ob for ob, r in zip(obs, residuals) if r <= cut]
        fit = {**fit, **_fit_offsets(kept)}
        residuals = [spread(ob) for ob in kept]
    return {
        "offset_ns": {n: round(fit.get(n, 0.0)) for n in group},
        "domain": {n: root(n) for n in group},
        "residual_us": round(median(residuals) / 1e3, 3) if residuals else 0.0,
        "samples": len(obs),
    }


def _hot_expert(step_loads: dict, rank: int, ranks: list[int], min_ratio: float = 1.5) -> dict | None:
    if not step_loads:
        return None
    best = None
    nranks = len(ranks)
    pos = ranks.index(rank)
    for layer, counts in step_loads.items():
        n, total = max(counts) + 1, sum(counts.values())
        if n % nranks or not total:
            continue
        per = n // nranks
        expert = max(range(pos * per, (pos + 1) * per), key=lambda e: counts.get(e, 0))
        ratio = counts.get(expert, 0) * n / total
        if ratio >= min_ratio and (best is None or ratio > best["load_vs_mean"]):
            best = {"layer": layer, "expert_id": expert, "tokens": counts[expert], "load_vs_mean": round(ratio, 2), "placement": "contiguous"}
    return best


def analyze_parallelism(rank_events: dict[int, list[dict]], node_of: dict | None = None, min_gap_ms: float = 1.0) -> dict:
    node_of = node_of or {r: r for r in rank_events}
    grouped, valid, incomplete = _group_collectives(rank_events)
    clock = align_clocks(grouped, valid, node_of)
    offset, domain, gap = clock["offset_ns"], clock.pop("domain"), min_gap_ms * 1e6
    loads_by_step: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    ib: list[tuple[int, int, str, int]] = []
    ib_owner: dict[int, int] = {}
    for rank, events in sorted(rank_events.items()):
        nd = node_of[rank]
        off = offset[nd]
        for e in events:
            if e.get("kind") == 2:
                k = e["kernel"]
                if k == "moe:expert_tokens":
                    loads_by_step[e["step"]][e["layer"]][e["stream_id"]] += e["duration_ns"]
                elif k.startswith("ib:"):
                    if ib_owner.setdefault(nd, rank) == rank:
                        ib.append((_start(e) - off, nd, k[3:], e["duration_ns"]))
    ib.sort(key=lambda x: x[0])
    ib_ts = [x[0] for x in ib]
    transfer = defaultdict(list)
    for (comm, _), items in grouped.items():
        transfer[comm].append(min(int(e.get("duration_ns", 0)) for _, e in items))
    typical = {comm: median(v) for comm, v in transfer.items()}
    findings, unaligned = [], set()

    def report(kind: str, summary: str, lost_ns: float, **evidence):
        findings.append({"cause": kind, "summary": summary, "lost_ms": round(lost_ns / 1e6, 3), **evidence})

    for (comm, seq), items in sorted(grouped.items()):
        if comm not in valid or len(items) < 2:
            continue
        role, _, edge = parse_comm(comm)
        ranks = sorted(r for r, _ in items)
        base = {"comm_id": comm, "role": role, "seq": seq, "step": items[0][1].get("step", 0)}
        fastest = min(int(e.get("duration_ns", 0)) for _, e in items)
        if len({domain[node_of[r]] for r in ranks}) > 1:
            unaligned.add(comm)
        else:
            starts = {r: _start(e) - offset[node_of[r]] for r, e in items}
            late = max(starts, key=starts.get)
            skew = starts[late] - median_low(starts.values())
            waiting = [r for r in ranks if starts[late] - starts[r] >= gap]
            if skew >= gap and edge:
                src, dst = edge
                bubble = late == src
                report(
                    "pipeline_bubble" if bubble else "pipeline_backpressure",
                    f"Rank {dst} sat idle {skew / 1e6:.2f}ms waiting to receive from rank {src}"
                    if bubble
                    else f"Rank {src} was blocked {skew / 1e6:.2f}ms sending to rank {dst}, which was not ready",
                    skew, late_rank=late, waiting_ranks=waiting, **base,
                )
            elif skew >= gap:
                expert = _hot_expert(loads_by_step.get(base["step"]), late, ranks)
                why = f" running expert {expert['expert_id']} of {expert['layer']} at {expert['load_vs_mean']}x the mean load" if expert else ""
                report(
                    "compute_skew", f"Rank {late} reached {comm}#{seq} {skew / 1e6:.2f}ms late{why}",
                    skew * len(waiting), late_rank=late, waiting_ranks=waiting, overloaded_expert=expert, **base,
                )
        if fastest - typical[comm] >= gap and fastest >= 3 * typical[comm]:
            t0 = min(_start(e) - offset[node_of[r]] for r, e in items)
            nodes, counters = {node_of[r] for r in ranks}, defaultdict(int)
            lo = bisect_left(ib_ts, t0 - _IB_WINDOW_NS)
            hi_ts = t0 + fastest + _IB_WINDOW_NS
            for i in range(lo, len(ib)):
                ts, node, name, delta = ib[i]
                if ts > hi_ts:
                    break
                if node in nodes:
                    counters[name] += delta
            report(
                "network_stall",
                f"{comm}#{seq} took {fastest / 1e6:.2f}ms on every rank against a typical {typical[comm] / 1e6:.2f}ms",
                (fastest - typical[comm]) * len(ranks), ib_counters=dict(counters), **base,
            )
    findings.sort(key=lambda f: -f["lost_ms"])
    lost = defaultdict(float)
    for f in findings:
        lost[f["cause"]] = round(lost[f["cause"]] + f["lost_ms"], 3)
    return {"clock": clock, "lost_ms_by_cause": dict(lost), "findings": findings, "incomplete_comms": sorted(incomplete), "unaligned_comms": sorted(unaligned)}


def diff_ranks(rank_summaries: dict[int, dict], min_gap_pct: float = 10.0) -> dict:
    ranks = sorted(rank_summaries.keys())
    if len(ranks) < 2:
        return {
            "ranks": ranks,
            "slow_rank_kernels": {},
            "status": "INCONCLUSIVE",
            "exit_code": EXIT_INCONCLUSIVE,
            "reasons": ["need at least 2 ranks"],
        }
    reasons: list[str] = []
    for r in ranks:
        reasons.extend(_check_run_integrity(f"rank[{r}]", rank_summaries[r]))
    if reasons:
        return {
            "ranks": ranks,
            "slow_rank_kernels": {},
            "status": "INCONCLUSIVE",
            "exit_code": EXIT_INCONCLUSIVE,
            "reasons": reasons,
        }
    all_kernels: set[str] = set()
    for s in rank_summaries.values():
        all_kernels.update(s.get("kernels", {}).keys())
    outliers: dict[str, list[dict]] = {}
    for k in sorted(all_kernels):
        vals = [float(rank_summaries[r].get("kernels", {}).get(k, {}).get("p50_ns", 0.0)) for r in ranks]
        hits = _detect_slow_items(vals, min_gap_pct=min_gap_pct, higher_is_worse=True)
        if hits:
            outliers[k] = [{"rank": ranks[h["index"]], **h} for h in hits]
    status = "FAIL" if outliers else "PASS"
    return {
        "ranks": ranks,
        "slow_rank_kernels": outliers,
        "status": status,
        "exit_code": 1 if outliers else 0,
        "reasons": [],
    }


def calibrate_fleet(node_reports: list[dict], min_gap_pct: float = 5.0) -> dict:
    gpus = []
    slow_sms = []
    for nr in node_reports:
        node = nr.get("node", "node0")
        for g in nr.get("gpus", []):
            gpus.append({"node": node, **g})
            for sm in g.get("slow_sms", []):
                slow_sms.append({"node": node, "device": g.get("device", 0), **sm})
    hbm_vals = [float(g.get("hbm_gbs", 0.0)) for g in gpus]
    slow_hbm = [
        {"node": gpus[h["index"]]["node"], "device": gpus[h["index"]].get("device", 0), **h}
        for h in _detect_slow_items(hbm_vals, min_gap_pct=min_gap_pct, higher_is_worse=False)
    ]
    p2p_links = []
    for nr in node_reports:
        node = nr.get("node", "node0")
        for p in nr.get("p2p", []):
            p2p_links.append({"node": node, **p})
    p2p_vals = [float(p.get("ring_gbs", 0.0)) for p in p2p_links]
    slow_p2p = [
        {
            "node": p2p_links[h["index"]]["node"],
            "src": p2p_links[h["index"]]["src"],
            "dst": p2p_links[h["index"]]["dst"],
            **h,
        }
        for h in _detect_slow_items(p2p_vals, min_gap_pct=min_gap_pct, higher_is_worse=False)
    ]
    bad = bool(slow_hbm or slow_p2p or slow_sms)
    return {
        "total_gpus": len(gpus),
        "slow_gpus": slow_hbm,
        "slow_sms": slow_sms,
        "slow_p2p_links": slow_p2p,
        "status": "FAIL" if bad else "PASS",
    }
