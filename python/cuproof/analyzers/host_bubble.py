from bisect import bisect_left, bisect_right
from collections import Counter

from .. import CauseNode, analyzer
from ..core.native import display_name


def detect_gpu_idle_gaps(events, min_gap_ms: float = 5.0) -> list[dict]:
    min_ns = int(min_gap_ms * 1e6)
    gaps: list[dict] = []
    prev_s = -1
    prev_end = -1
    first = True
    out_of_order = False
    if isinstance(events, (list, tuple)):
        for ev in events:
            try:
                s = ev["timestamp_ns"]
                d = ev["duration_ns"]
            except KeyError:
                s = ev.get("timestamp_ns")
                if s is None:
                    s = ev.get("start_ns", 0)
                d = ev.get("duration_ns", 0)
            if type(s) is not int:
                s = int(s)
            end = s + (d if type(d) is int else int(d))
            if first:
                first = False
                prev_s = s
                prev_end = end
                continue
            if s < prev_s:
                out_of_order = True
                break
            prev_s = s
            if s > prev_end and (s - prev_end) >= min_ns:
                gaps.append(
                    {
                        "start_ns": prev_end,
                        "end_ns": s,
                        "gap_ms": round((s - prev_end) / 1e6, 3),
                        "next_kernel": ev.get("kernel") or ev.get("name", ""),
                    }
                )
            if end > prev_end:
                prev_end = end
        if not out_of_order:
            return gaps
    intervals: list[tuple[int, int, str]] = []
    intern: dict[str, str] = {}
    intern_sd = intern.setdefault
    prev_s = -1
    in_order = True
    for ev in events:
        try:
            s = ev["timestamp_ns"]
            d = ev["duration_ns"]
            kn = ev["kernel"]
        except KeyError:
            s = ev.get("timestamp_ns")
            if s is None:
                s = ev.get("start_ns", 0)
            d = ev.get("duration_ns", 0)
            kn = ev.get("kernel") or ev.get("name", "")
        if type(s) is not int:
            s = int(s)
        end = s + (d if type(d) is int else int(d))
        if s < prev_s:
            in_order = False
        prev_s = s
        intervals.append((s, end, intern_sd(kn, kn)))
    if len(intervals) < 2:
        return []
    if not in_order:
        intervals.sort(key=lambda x: x[0])
    gaps = []
    prev_end = intervals[0][1]
    for s, end, kn in intervals[1:]:
        if s > prev_end and (s - prev_end) >= min_ns:
            gaps.append(
                {
                    "start_ns": prev_end,
                    "end_ns": s,
                    "gap_ms": round((s - prev_end) / 1e6, 3),
                    "next_kernel": kn,
                }
            )
        if end > prev_end:
            prev_end = end
    return gaps


def _label(sample: dict) -> str:
    stack = sample.get("stack") or sample.get("func", "host_cpu")
    top = sample.get("top") or (stack if isinstance(stack, str) else stack[-1])
    return f"{top} ({sample['wait']})" if sample.get("wait") else top


def _shares(weights: Counter) -> dict[str, float]:
    total = sum(weights.values())
    return {k: round(100.0 * w / total, 1) for k, w in weights.most_common()}


def correlate_host_samples(gaps: list[dict], host_samples: list[dict]) -> list[CauseNode]:
    samples = sorted(host_samples, key=lambda s: s["ts_ns"])
    starts = [s["ts_ns"] for s in samples]
    longest = max((s.get("dur_ns", 0) for s in samples), default=0)
    nodes: list[CauseNode] = []
    for g in gaps:
        gs, ge = g["start_ns"], g["end_ns"]
        tops, flame, n = Counter(), Counter(), 0
        lo = bisect_left(starts, gs - longest)
        hi = bisect_right(starts, ge)
        for idx in range(lo, hi):
            s = samples[idx]
            dur = s.get("dur_ns", 0)
            weight = min(s["ts_ns"] + dur, ge) - max(s["ts_ns"], gs) if dur else int(s["ts_ns"] >= gs)
            if weight <= 0:
                continue
            lbl = _label(s)
            stack = s.get("stack") or [lbl]
            tops[lbl] += weight
            flame[stack if isinstance(stack, str) else ";".join(stack + ([s["wait"]] if s.get("wait") else []))] += weight
            n += 1
        head = f"GPU idle {g['gap_ms']} ms before {display_name(g['next_kernel'])}"
        if not n:
            nodes.append(CauseNode("host_bubble", f"{head}: no host samples in this window", "SUSPECTED", {"gap": g}))
            continue
        shares = _shares(tops)
        top = ", ".join(f"{pct:.0f}% {name}" for name, pct in list(shares.items())[:3])
        evidence = {"gap": g, "host_samples": n, "top_frame": next(iter(shares)), "top": shares, "flamegraph": _shares(flame)}
        nodes.append(CauseNode("host_bubble", f"{head}: {top}", "SUSPECTED", evidence))
    return nodes


@analyzer("host_bubble", cost="tier0")
def analyze_host_bubble(target, ctx) -> list[CauseNode]:
    events = ctx.summary.get("events")
    if events is None and ctx.summary.get("events_path"):
        from ..core.native import iter_events

        events = iter_events(ctx.summary["events_path"])
    if events is None:
        return []
    gaps = detect_gpu_idle_gaps(events, min_gap_ms=5.0)
    if not gaps:
        return []
    return correlate_host_samples(gaps, ctx.summary.get("host_samples", []))
