from dataclasses import dataclass, field
from math import comb, erfc
from statistics import median

from .fingerprint import compare_env

EXIT_OK = 0
EXIT_REGRESSION = 1
EXIT_INCONCLUSIVE = 2

CUPTI_STATUS_NAMES = {
    0: "NotLoaded",
    1: "Ok",
    2: "Conflict",
    3: "LoadFailed",
    4: "InitFailed",
    5: "UnsupportedVersion",
}


@dataclass
class DiffResult:
    status: str
    exit_code: int
    reasons: list[str]
    regressions: list[dict]
    improvements: list[dict]
    added: list[str]
    removed: list[str]
    warnings: list[str] = field(default_factory=list)


def _check_run_integrity(
    label: str, s: dict, warnings: list[str] | None = None, allow_overflow: bool = False
) -> list[str]:
    reasons = []
    st = s.get("cupti_status", 1)
    if st != 1:
        reasons.append(f"{label}: cupti_status={CUPTI_STATUS_NAMES.get(st, st)}")
    unclean = s.get("unclean_exit", 0)
    if unclean and warnings is not None:
        warnings.append(f"{label}: unclean_exit")
    if s.get("worker_restarted", 0):
        reasons.append(f"{label}: worker_restarted={s['worker_restarted']}")
    if s.get("dropped_events", 0) > 0:
        reasons.append(f"{label}: dropped_events={s['dropped_events']}")
    if s.get("cupti_dropped", 0) > 0:
        reasons.append(f"{label}: cupti_dropped={s['cupti_dropped']}")
    if s.get("cupti_missing_buffers", 0) > 2 * unclean:
        reasons.append(f"{label}: cupti_missing_buffers={s['cupti_missing_buffers']}")
    if s.get("multi_process_skipped", 0) > 0:
        reasons.append(f"{label}: multi_process_skipped={s['multi_process_skipped']}")
    if s.get("hist_overflow_count", 0) > 0:
        msg = f"{label}: hist_overflow_count={s['hist_overflow_count']}"
        if allow_overflow and warnings is not None:
            warnings.append(msg)
        else:
            reasons.append(msg)
    if s.get("name_overflow_count", 0) > 0:
        msg = f"{label}: name_overflow_count={s['name_overflow_count']}"
        if allow_overflow and warnings is not None:
            warnings.append(msg)
        else:
            reasons.append(msg)
    if not s.get("kernels"):
        reasons.append(f"{label}: no_kernels_recorded")
    return reasons


def _mw_u_pvalue(xs: list[float], ys: list[float]) -> float:
    n, m = len(xs), len(ys)
    if n == 0 or m == 0:
        return 1.0
    nm = n + m
    combined = [(v, 0) for v in xs] + [(v, 1) for v in ys]
    combined.sort(key=lambda t: t[0])
    ranks2 = [0] * nm
    i = 0
    while i < nm:
        j = i
        v = combined[i][0]
        while j + 1 < nm and combined[j + 1][0] == v:
            j += 1
        r2 = i + j + 2
        for k in range(i, j + 1):
            ranks2[k] = r2
        i = j + 1
    obs2 = sum(ranks2[k] for k in range(nm) if combined[k][1] == 1)
    if nm <= 12:
        max_s = sum(ranks2[nm - m :])
        dp = [[0] * (max_s + 1) for _ in range(m + 1)]
        dp[0][0] = 1
        cur_max = 0
        for idx, r2 in enumerate(ranks2):
            hi_c = m if idx + 1 > m else idx + 1
            s_hi = max_s - r2 if cur_max > max_s - r2 else cur_max
            for c in range(hi_c, 0, -1):
                dst = dp[c]
                src = dp[c - 1]
                for s in range(s_hi, -1, -1):
                    v = src[s]
                    if v:
                        dst[s + r2] += v
            cur_max += r2
            if cur_max > max_s:
                cur_max = max_s
        dist = dp[m]
        total = comb(nm, m)
        ge = sum(dist[obs2:])
        le = sum(dist[: obs2 + 1])
        return min(1.0, 2.0 * (ge if ge < le else le) / total)
    obs = obs2 * 0.5
    u = obs - m * (m + 1) * 0.5
    mu = n * m * 0.5
    sigma = (n * m * (nm + 1) / 12.0) ** 0.5
    if sigma == 0:
        return 1.0
    z = abs(u - mu) / sigma
    return erfc(z / (2.0**0.5))


def _fast_median(vals: list[float]) -> float:
    n = len(vals)
    vals.sort()
    m = n >> 1
    return vals[m] if n & 1 else 0.5 * (vals[m - 1] + vals[m])


def diff_groups(
    base_runs: list[dict],
    cand_runs: list[dict],
    min_delta_pct: float = 10.0,
    ignore_clock_drift: bool = False,
    alpha: float = 0.05,
    allow_overflow: bool = False,
) -> DiffResult:
    reasons = []
    if not base_runs or not cand_runs:
        return DiffResult("INCONCLUSIVE", EXIT_INCONCLUSIVE, ["empty_run_group"], [], [], [], [])

    n, m = len(base_runs), len(cand_runs)
    multi = n > 1 or m > 1
    if multi:
        min_p = 2.0 / comb(n + m, n)
        if min_p > alpha:
            return DiffResult(
                "INCONCLUSIVE",
                EXIT_INCONCLUSIVE,
                [f"insufficient_runs({n}v{m}: min_p={min_p:.3f} > alpha={alpha}; use >=4 per side, recommended 5)"],
                [],
                [],
                [],
                [],
            )

    warnings = []
    for i, s in enumerate(base_runs):
        reasons.extend(_check_run_integrity(f"base[{i}]", s, warnings, allow_overflow=allow_overflow))
    for i, s in enumerate(cand_runs):
        reasons.extend(_check_run_integrity(f"cand[{i}]", s, warnings, allow_overflow=allow_overflow))
    eff = [max(float(r.get("effective_sample_pct") or r.get("sample_pct", 100)), 0.01) for r in (*base_runs, *cand_runs)]
    launches = [
        round(sum(k["count"] for k in r.get("kernels", {}).values()) * 100 / e) for r, e in zip((*base_runs, *cand_runs), eff)
    ]
    for i, r in enumerate((*base_runs, *cand_runs)):
        if r.get("unclean_exit", 0) and launches[i] < 0.8 * max(launches):
            label = f"base[{i}]" if i < n else f"cand[{i - n}]"
            reasons.append(f"{label}: truncated_run({launches[i]} of {max(launches)} launches)")

    skip_clk = ignore_clock_drift or multi
    ref_env = base_runs[0].get("env", {})
    for i, s in enumerate(base_runs[1:], 1):
        for d in compare_env(ref_env, s.get("env", {}), ignore_clock_drift=skip_clk, ignore_power_cap=multi):
            reasons.append(f"ENV_DRIFT(base[{i}]: {d})")
    for i, s in enumerate(cand_runs):
        for d in compare_env(ref_env, s.get("env", {}), ignore_clock_drift=skip_clk, ignore_power_cap=multi):
            reasons.append(f"ENV_DRIFT(cand[{i}]: {d})")
    sample_pcts = {r.get("sample_pct", 100) for r in base_runs + cand_runs}
    if len(sample_pcts) > 1:
        reasons.append(f"sample_pct_mismatch({sorted(sample_pcts)})")
    elif next(iter(sample_pcts)) < 100:
        warnings.append(f"SAMPLED({next(iter(sample_pcts))}%)")
    if any(r.get("budget_throttled_ms", 0) for r in (*base_runs, *cand_runs)):
        warnings.append(f"BUDGET_THROTTLED({min(eff):.1f}%-{max(eff):.1f}% of the run recorded)")
        if max(eff) > 2 * min(eff):
            reasons.append(f"effective_sample_pct_mismatch({min(eff):.1f} vs {max(eff):.1f})")
    if multi:
        if any(r.get("env", {}).get("throttle_reasons", 0) & 0x4 for r in base_runs + cand_runs):
            warnings.append("POWER_CAP_THROTTLE(0x4)")
        for clk in ("sm_clock_mhz", "mem_clock_mhz"):
            bvals = [r.get("env", {}).get(clk, 0) for r in base_runs if r.get("env", {}).get(clk, 0) > 0]
            cvals = [r.get("env", {}).get(clk, 0) for r in cand_runs if r.get("env", {}).get(clk, 0) > 0]
            if bvals and cvals:
                bm, cm = median(bvals), median(cvals)
                if bm > 0 and abs(cm - bm) / bm > 0.05:
                    warnings.append(f"CLOCK_SHIFT({clk}: {int(bm)} -> {int(cm)}; interleave runs)")

    b_kernels = [r.get("kernels", {}) for r in base_runs]
    c_kernels = [r.get("kernels", {}) for r in cand_runs]
    b_keys = set(b_kernels[0]).intersection(*b_kernels[1:]) if len(b_kernels) > 1 else set(b_kernels[0])
    c_keys = set(c_kernels[0]).intersection(*c_kernels[1:]) if len(c_kernels) > 1 else set(c_kernels[0])
    shared = b_keys & c_keys
    if not reasons and not shared:
        reasons.append("no_common_kernels")
    if reasons:
        return DiffResult("INCONCLUSIVE", EXIT_INCONCLUSIVE, reasons, [], [], [], [], warnings)

    def _ksum(k: dict) -> float:
        s = k.get("sum_ns")
        return s if s is not None else k["p50_ns"] * k.get("count", 1)

    regressions, improvements = [], []
    if not multi:
        bk0, ck0 = b_kernels[0], c_kernels[0]
        for name in shared:
            bm, cm = bk0[name], ck0[name]
            bp, cp = bm["p50_ns"], cm["p50_ns"]
            regressed = False
            if bp > 0:
                pct = ((cp - bp) / bp) * 100.0
                if abs(pct) >= min_delta_pct:
                    row = {
                        "kernel": name,
                        "metric": "p50_ns",
                        "base_p50_ns": int(bp),
                        "cand_p50_ns": int(cp),
                        "delta_pct": round(pct, 2),
                        "p_value": 0.0,
                        "base_runs": 1,
                        "cand_runs": 1,
                        "base_count": int(bm["count"]),
                        "cand_count": int(cm["count"]),
                    }
                    if pct >= min_delta_pct:
                        regressions.append(row)
                        regressed = True
                    else:
                        improvements.append(row)
            if not regressed:
                bsum, csum = _ksum(bm), _ksum(cm)
                if bsum > 0 and csum > bsum:
                    spct = ((csum - bsum) / bsum) * 100.0
                    if spct >= min_delta_pct:
                        regressions.append({
                            "kernel": name,
                            "metric": "sum_ns",
                            "base_p50_ns": int(bp),
                            "cand_p50_ns": int(cp),
                            "base_sum_ns": int(bsum),
                            "cand_sum_ns": int(csum),
                            "delta_pct": round(spct, 2),
                            "p_value": 0.0,
                            "base_runs": 1,
                            "cand_runs": 1,
                            "base_count": int(bm["count"]),
                            "cand_count": int(cm["count"]),
                        })
                        regressed = True
            if not regressed:
                bp99, cp99 = bm.get("p99_ns", 0), cm.get("p99_ns", 0)
                if bp99 > 0 and cp99 - bp99 >= 1000:
                    p99_pct = ((cp99 - bp99) / bp99) * 100.0
                    if p99_pct >= max(min_delta_pct, 25.0):
                        regressions.append({
                            "kernel": name,
                            "metric": "p99_ns",
                            "base_p50_ns": int(bp),
                            "cand_p50_ns": int(cp),
                            "base_p99_ns": int(bp99),
                            "cand_p99_ns": int(cp99),
                            "delta_pct": round(p99_pct, 2),
                            "p_value": 0.0,
                            "base_runs": 1,
                            "cand_runs": 1,
                            "base_count": int(bm["count"]),
                            "cand_count": int(cm["count"]),
                        })
    else:
        p99_thresh = max(min_delta_pct, 25.0)
        b_odd = n & 1
        c_odd = m & 1
        b_mid = n >> 1
        c_mid = m >> 1
        for name in shared:
            b_items = [k[name] for k in b_kernels]
            c_items = [k[name] for k in c_kernels]
            bs = [x["p50_ns"] for x in b_items]
            cs = [x["p50_ns"] for x in c_items]
            bs.sort()
            cs.sort()
            bp = bs[b_mid] if b_odd else 0.5 * (bs[b_mid - 1] + bs[b_mid])
            cp = cs[c_mid] if c_odd else 0.5 * (cs[c_mid - 1] + cs[c_mid])
            regressed = False
            if bp > 0:
                pct = ((cp - bp) / bp) * 100.0
                if abs(pct) >= min_delta_pct:
                    p_val = _mw_u_pvalue(bs, cs)
                    if p_val <= alpha:
                        row = {
                            "kernel": name,
                            "metric": "p50_ns",
                            "base_p50_ns": int(bp),
                            "cand_p50_ns": int(cp),
                            "delta_pct": round(pct, 2),
                            "p_value": round(p_val, 4),
                            "base_runs": n,
                            "cand_runs": m,
                            "base_count": int(_fast_median([x["count"] for x in b_items])),
                            "cand_count": int(_fast_median([x["count"] for x in c_items])),
                        }
                        if pct >= min_delta_pct:
                            regressions.append(row)
                            regressed = True
                        else:
                            improvements.append(row)
            if not regressed:
                bsums = [x["sum_ns"] if "sum_ns" in x else x["p50_ns"] * x.get("count", 1) for x in b_items]
                csums = [x["sum_ns"] if "sum_ns" in x else x["p50_ns"] * x.get("count", 1) for x in c_items]
                bsums.sort()
                csums.sort()
                bsum = bsums[b_mid] if b_odd else 0.5 * (bsums[b_mid - 1] + bsums[b_mid])
                csum = csums[c_mid] if c_odd else 0.5 * (csums[c_mid - 1] + csums[c_mid])
                if bsum > 0 and csum > bsum:
                    spct = ((csum - bsum) / bsum) * 100.0
                    if spct >= min_delta_pct:
                        p_val = _mw_u_pvalue(bsums, csums)
                        if p_val <= alpha:
                            regressions.append({
                                "kernel": name,
                                "metric": "sum_ns",
                                "base_p50_ns": int(bp),
                                "cand_p50_ns": int(cp),
                                "base_sum_ns": int(bsum),
                                "cand_sum_ns": int(csum),
                                "delta_pct": round(spct, 2),
                                "p_value": round(p_val, 4),
                                "base_runs": n,
                                "cand_runs": m,
                                "base_count": int(_fast_median([x["count"] for x in b_items])),
                                "cand_count": int(_fast_median([x["count"] for x in c_items])),
                            })
                            regressed = True
            if not regressed:
                bp99s = [x.get("p99_ns", 0) for x in b_items]
                cp99s = [x.get("p99_ns", 0) for x in c_items]
                bp99s.sort()
                cp99s.sort()
                bp99 = bp99s[b_mid] if b_odd else 0.5 * (bp99s[b_mid - 1] + bp99s[b_mid])
                cp99 = cp99s[c_mid] if c_odd else 0.5 * (cp99s[c_mid - 1] + cp99s[c_mid])
                if bp99 > 0 and cp99 - bp99 >= 1000:
                    p99_pct = ((cp99 - bp99) / bp99) * 100.0
                    if p99_pct >= p99_thresh:
                        p_val = _mw_u_pvalue(bp99s, cp99s)
                        if p_val <= alpha:
                            regressions.append({
                                "kernel": name,
                                "metric": "p99_ns",
                                "base_p50_ns": int(bp),
                                "cand_p50_ns": int(cp),
                                "base_p99_ns": int(bp99),
                                "cand_p99_ns": int(cp99),
                                "delta_pct": round(p99_pct, 2),
                                "p_value": round(p_val, 4),
                                "base_runs": n,
                                "cand_runs": m,
                                "base_count": int(_fast_median([x["count"] for x in b_items])),
                                "cand_count": int(_fast_median([x["count"] for x in c_items])),
                            })

    added = sorted(c_keys - b_keys)
    removed = sorted(b_keys - c_keys)
    base_total_ns = _fast_median([sum(_ksum(v) for v in bk.values()) for bk in b_kernels])
    if base_total_ns > 0 and added:
        for name in added:
            csums = [_ksum(k[name]) for k in c_kernels]
            csum = _fast_median(csums[:])
            impact_pct = (csum / base_total_ns) * 100.0
            if impact_pct >= min_delta_pct:
                cp = _fast_median([float(k[name]["p50_ns"]) for k in c_kernels])
                regressions.append({
                    "kernel": name,
                    "metric": "added_kernel",
                    "base_p50_ns": 0,
                    "cand_p50_ns": int(cp),
                    "cand_sum_ns": int(csum),
                    "delta_pct": round(impact_pct, 2),
                    "p_value": 0.0,
                    "base_runs": n,
                    "cand_runs": m,
                    "base_count": 0,
                    "cand_count": int(median([k[name]["count"] for k in c_kernels])),
                })

    regressions.sort(key=lambda r: r["delta_pct"], reverse=True)
    improvements.sort(key=lambda r: r["delta_pct"])
    status = "FAIL" if regressions else "PASS"
    code = EXIT_REGRESSION if regressions else EXIT_OK
    return DiffResult(status, code, [], regressions, improvements, added, removed, warnings)


def diff_summaries(
    base: dict,
    cand: dict,
    min_delta_pct: float = 10.0,
    ignore_clock_drift: bool = False,
    allow_overflow: bool = False,
) -> DiffResult:
    return diff_groups(
        [base],
        [cand],
        min_delta_pct=min_delta_pct,
        ignore_clock_drift=ignore_clock_drift,
        allow_overflow=allow_overflow,
    )
