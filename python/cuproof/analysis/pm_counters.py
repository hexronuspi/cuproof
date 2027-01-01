from collections import defaultdict
import json
from pathlib import Path

from ..core.events import TELEMETRY

_ROLES = {
    "sm__throughput": "sm_pct",
    "sm__inst_executed_realtime": "sm_pct",
    "dram__throughput": "dram_pct",
    "sm__pipe_tensor_cycles_active": "tensor_pct",
    "sm__pipe_tensor_cycles_active_realtime": "tensor_pct",
    "lts__average_t_sector_hit_rate_realtime": "l2_hit_pct",
    "smsp__warps_issue_stalled_long_scoreboard": "stalled_long_scoreboard",
}
_MIN_BUSY, _MIN_PURITY, _MIN_SAMPLES = 0.9, 0.5, 3
_CAUSES = {
    "metrics": "no metric in the list can be sampled on this GPU",
    "overflow": "sample buffer overflowed, some samples are missing",
    "cupti_too_old": "needs CUPTI 12.6 or newer",
    35: "insufficient privileges, run as root or load the NVIDIA driver with NVreg_RestrictProfilingToAdminUsers=0",
}


def describe_error(stage: str, code: int) -> str:
    return f"PM sampling: {_CAUSES.get(stage) or _CAUSES.get(code, 'CUPTI call failed')} (stage {stage}, CUPTI error {code})"


def classify(c: dict) -> str:
    sm, dram, tensor, l2 = c.get("sm_pct", 0.0), c.get("dram_pct", 0.0), c.get("tensor_pct", 0.0), c.get("l2_hit_pct")
    compute = max(sm, tensor)
    if max(compute, dram) < 10:
        return "UNDERUTILIZED"
    if dram >= 50 and l2 is not None and l2 < 40:
        return "L2_THRASHING"
    if dram >= compute:
        return "MEMORY_BOUND"
    return "TENSOR_CORE_UNDERUTILIZED" if 1 < tensor < 30 else "COMPUTE_BOUND"


def _overlaps(active: list[tuple], start: int, end: int) -> tuple[dict[str, int], int]:
    shares: dict[str, int] = {}
    busy, edge = 0, start
    for k0, k1, name in active:
        a = k0 if k0 > start else start
        b = k1 if k1 < end else end
        shares[name] = shares.get(name, 0) + (b - a)
        lo = a if a > edge else edge
        if b > lo:
            busy += b - lo
        if b > edge:
            edge = b
    return shares, busy


def correlate(events) -> dict:
    kernels, windows, errors = defaultdict(list), defaultdict(lambda: defaultdict(dict)), {}
    roles_get = _ROLES.get
    for e in events:
        name, ts = e["kernel"], e["timestamp_ns"]
        if e["kind"] < TELEMETRY:
            kernels[e["device_id"]].append((ts, ts + e["duration_ns"], name))
        elif name.startswith("pm:error:"):
            errors[describe_error(name[9:], e["duration_ns"])] = None
        elif name.startswith("pm:"):
            role = roles_get(name[3:])
            if role is not None:
                windows[e["stream_id"]][ts, e["correlation_id"]][role] = e["duration_ns"] / 1000.0
    sums: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    weights: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    samples: dict[str, int] = defaultdict(int)
    for dev, wins in windows.items():
        spans, active, i = sorted(kernels[dev]), [], 0
        n_spans = len(spans)
        for (start, end), values in sorted(wins.items()):
            if end <= start:
                continue
            while i < n_spans and spans[i][0] < end:
                active.append(spans[i])
                i += 1
            if active:
                active = [k for k in active if k[1] > start]
            if not active:
                continue
            shares, busy = _overlaps(active, start, end)
            if busy < _MIN_BUSY * (end - start) or not shares:
                continue
            total = sum(shares.values())
            min_ns = _MIN_PURITY * total
            for name, ns in shares.items():
                if ns < min_ns:
                    continue
                samples[name] += 1
                s_map = sums[name]
                w_map = weights[name]
                for role, v in values.items():
                    s_map[role] += v * ns
                    w_map[role] += ns
    out = {}
    for name, n in samples.items():
        c = {role: round(s / w, 2) for role, s in sums[name].items() if (w := weights[name][role]) > 0}
        out[name] = {**c, "samples": n, "enough_samples": n >= _MIN_SAMPLES, "bound": classify(c)}
    return {"kernels": out, "samples": sum(map(len, windows.values())), "errors": list(errors)}


def write_counters(cplog: str) -> dict:
    from ..core.native import iter_events

    res = correlate(iter_events(cplog, telemetry=True))
    Path(f"{cplog}.counters.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def read_counters(cplog: str) -> dict | None:
    p = Path(f"{cplog}.counters.json")
    return json.loads(p.read_text()) if p.exists() else None
