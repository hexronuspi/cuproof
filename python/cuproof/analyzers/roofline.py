import csv
from functools import lru_cache
import heapq
import io
import re
import shutil
import subprocess

from .. import CauseNode, analyzer

_GPU_PEAKS = (
    ("B200", 2250.0, 8000.0),
    ("B100", 1750.0, 8000.0),
    ("H200 NVL", 835.0, 4800.0),
    ("H200", 989.0, 4800.0),
    ("H100 NVL", 835.0, 3900.0),
    ("H100 PCIE", 756.0, 2000.0),
    ("H100", 989.0, 3350.0),
    ("A100 PCIE 40GB", 312.0, 1555.0),
    ("A100 40GB", 312.0, 1555.0),
    ("A100 SXM4 40GB", 312.0, 1555.0),
    ("A100 80GB PCIE", 312.0, 1935.0),
    ("A100 PCIE", 312.0, 1935.0),
    ("A100", 312.0, 2039.0),
    ("L40S", 362.0, 864.0),
    ("L40", 181.0, 864.0),
    ("L4", 121.0, 300.0),
    ("A40", 149.7, 696.0),
    ("A30", 165.0, 933.0),
    ("A10G", 125.0, 600.0),
    ("A10", 125.0, 600.0),
    ("5090 LAPTOP", 90.7, 896.0),
    ("5090", 209.5, 1792.0),
    ("5080 LAPTOP", 70.3, 896.0),
    ("5080", 112.6, 960.0),
    ("5070 TI LAPTOP", 52.3, 672.0),
    ("5070 TI", 87.9, 896.0),
    ("5070 LAPTOP", 43.3, 384.0),
    ("5070", 61.7, 672.0),
    ("5060 TI", 47.4, 448.0),
    ("5060 LAPTOP", 33.2, 384.0),
    ("5060", 38.4, 448.0),
    ("4090 LAPTOP", 79.4, 576.0),
    ("4090", 165.2, 1008.0),
    ("4080 SUPER", 104.4, 736.0),
    ("4080 LAPTOP", 67.7, 432.0),
    ("4080", 97.5, 717.0),
    ("4070 TI SUPER", 88.2, 672.0),
    ("4070 TI", 80.2, 504.0),
    ("4070 SUPER", 71.0, 504.0),
    ("4070 LAPTOP", 40.1, 256.0),
    ("4070", 58.3, 504.0),
    ("4060 TI", 44.1, 288.0),
    ("4060 LAPTOP", 29.1, 256.0),
    ("4060", 30.2, 272.0),
    ("4050 LAPTOP", 24.3, 192.0),
    ("3090 TI", 80.0, 1008.0),
    ("3090", 71.0, 936.0),
    ("3080 TI", 68.2, 912.0),
    ("3080", 59.5, 760.0),
    ("3070 TI", 43.5, 608.0),
    ("3070", 40.6, 448.0),
    ("3060 TI", 32.4, 448.0),
    ("3060", 25.5, 360.0),
    ("T4", 65.0, 300.0),
    ("V100 PCIE", 112.0, 900.0),
    ("V100", 125.0, 900.0),
)

_VARIANT_RE = re.compile(r"(?<![A-Z0-9])(LAPTOP|MOBILE|MAX Q|TI|SUPER|PCIE|NVL|D)(?![A-Z0-9])")
_NON_ALNUM_RE = re.compile(r"[^A-Z0-9]+")
_GPU_PEAKS_COMPILED = tuple(
    (re.compile(rf"(?<![A-Z0-9]){re.escape(k)}(?![A-Z0-9])"), frozenset(_VARIANT_RE.findall(k)), tf, gb)
    for k, tf, gb in _GPU_PEAKS
)


def _gpu_peaks(ctx, target: dict | None = None) -> tuple[float | None, float | None]:
    if isinstance(target, dict) and "peak_tflops" in target and "peak_gbs" in target:
        return float(target["peak_tflops"]), float(target["peak_gbs"])
    cal = ctx.summary.get("calibration") if ctx and isinstance(ctx.summary, dict) else None
    if isinstance(cal, dict) and cal.get("peak_tflops") and cal.get("peak_gbs"):
        return float(cal["peak_tflops"]), float(cal["peak_gbs"])
    return peaks_for(str((ctx.summary.get("env") or {}).get("gpu_name", "")) if ctx else "")


@lru_cache(maxsize=64)
def peaks_for(name: str) -> tuple[float | None, float | None]:
    norm = _NON_ALNUM_RE.sub(" ", name.upper()).strip()
    name_vars = frozenset(_VARIANT_RE.findall(norm))
    for rx, kvars, tflops, gbs in _GPU_PEAKS_COMPILED:
        if kvars == name_vars and rx.search(norm):
            return tflops, gbs
    return None, None


def _measure_ncu_bound(cmd: list[str]) -> CauseNode | None:
    ncu = shutil.which("ncu")
    if not ncu:
        return None
    metrics = "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed"
    p = subprocess.run([ncu, "--csv", "--metrics", metrics, *cmd], capture_output=True, text=True)
    if p.returncode != 0:
        return None
    sm_pct = dram_pct = None
    for row in csv.DictReader(io.StringIO(p.stdout)):
        mname = row.get("Metric Name", "")
        val_s = (row.get("Metric Value") or "").replace(",", "")
        try:
            val = float(val_s)
        except ValueError:
            continue
        if "sm__throughput" in mname:
            sm_pct = val
        elif "dram__throughput" in mname:
            dram_pct = val
    if sm_pct is None or dram_pct is None:
        return None
    bound = "COMPUTE_BOUND" if sm_pct >= dram_pct else "MEMORY_BOUND"
    return CauseNode(
        "roofline",
        f"{bound} (measured via ncu: SM={sm_pct:.1f}% peak, DRAM={dram_pct:.1f}% peak)",
        "CONFIRMED",
        {"bound": bound, "sm_pct": sm_pct, "dram_pct": dram_pct},
    )


@analyzer("roofline", cost="tier1")
def roofline_analyzer(target, ctx) -> CauseNode | list[CauseNode] | None:
    peak_tflops, peak_gbs = _gpu_peaks(ctx, target if isinstance(target, dict) else None)
    ridge = (peak_tflops * 1e3) / peak_gbs if (peak_tflops and peak_gbs) else None
    if isinstance(target, dict):
        dur_s = target.get("duration_ns", 0) * 1e-9
        flops = target.get("flops", 0)
        nbytes = target.get("bytes", 0)
        if dur_s > 0 and (flops > 0 or nbytes > 0):
            ai = flops / nbytes if nbytes > 0 else float("inf")
            achieved_gbs = (nbytes / dur_s) / 1e9 if nbytes > 0 else 0.0
            achieved_tflops = (flops / dur_s) / 1e12 if flops > 0 else 0.0
            if ridge is None:
                bound = "UNKNOWN"
                summary = f"UNKNOWN (AI={ai:.1f} FLOP/B, unknown GPU peaks, {achieved_gbs:.1f} GB/s, {achieved_tflops:.2f} TFLOP/s)"
            else:
                bound = "MEMORY_BOUND" if ai < ridge else "COMPUTE_BOUND"
                summary = f"{bound} (AI={ai:.1f} FLOP/B, ridge={ridge:.1f}, {achieved_gbs:.1f} GB/s, {achieved_tflops:.2f} TFLOP/s)"
            return CauseNode(
                "roofline",
                summary,
                "SUSPECTED",
                {"bound": bound, "ai": ai, "ridge": ridge, "gbs": achieved_gbs, "tflops": achieved_tflops},
            )
        if target.get("replay_cmd"):
            measured = _measure_ncu_bound(target["replay_cmd"])
            if measured is not None:
                return measured
        if not ctx or not isinstance(ctx.summary, dict) or not ctx.summary.get("kernels"):
            return None
    kernels = ctx.summary.get("kernels", {}) if ctx and isinstance(ctx.summary, dict) else {}
    if not kernels:
        return None
    total_ns = sum(int(v.get("sum_ns") or int(v.get("p50_ns", 0)) * int(v.get("count", 0))) for v in kernels.values())
    if total_ns <= 0:
        return None
    ranked = heapq.nlargest(
        5,
        kernels.items(),
        key=lambda kv: int(kv[1].get("sum_ns") or int(kv[1].get("p50_ns", 0)) * int(kv[1].get("count", 0))),
    )
    nodes: list[CauseNode] = []
    counters = ctx.summary.get("pm_counters") or {}
    ridge_txt = f"ridge={ridge:.1f} FLOP/B" if ridge is not None else "ridge=unknown"
    for kname, stats in ranked:
        ksum = int(stats.get("sum_ns") or int(stats.get("p50_ns", 0)) * int(stats.get("count", 0)))
        share = round(100.0 * ksum / total_ns, 1)
        p50_ns = int(stats.get("p50_ns", 0))
        p50_us = p50_ns / 1e3
        cnt = int(stats.get("count", 0))
        fast = p50_ns < 5000 and cnt > 50
        pm = counters.get(kname, {})
        bound = pm.get("bound") or ("LAUNCH_LATENCY_BOUND" if fast else "NEEDS_COUNTERS")
        reason = "p50 < 5us launch floor" if fast else "record with --pm-sampling, or pass --bundle with ncu installed"
        if pm:
            reason = "measured: " + ", ".join(f"{k}={v:.1f}" for k, v in pm.items() if isinstance(v, float)) + f", {pm['samples']} samples"
        detail = f"{bound} ({reason}; {ridge_txt})"
        nodes.append(
            CauseNode(
                "roofline",
                f"{kname}: {share}% GPU time ({cnt} launches, p50={p50_us:.1f}us, {detail})",
                "CONFIRMED" if pm.get("enough_samples") else "SUSPECTED",
                {
                    "kernel": kname,
                    "share_pct": share,
                    "count": cnt,
                    "p50_ns": p50_ns,
                    "sum_ns": ksum,
                    "bound": bound,
                    "peak_tflops": peak_tflops,
                    "peak_gbs": peak_gbs,
                    "ridge": round(ridge, 2) if ridge is not None else None,
                    **({"counters": pm} if pm else {}),
                },
            )
        )
    return nodes
