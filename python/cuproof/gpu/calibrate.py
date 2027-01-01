import json
import os
from pathlib import Path
from statistics import median
import subprocess

from ..core.native import find_lib, lib


def detect_outliers_mad(
    values: list[float],
    min_gap_pct: float = 5.0,
    z_thresh: float = 3.5,
    higher_is_worse: bool = True,
) -> list[dict]:
    valid = [(i, v) for i, v in enumerate(values) if v > 0]
    if len(valid) < 3:
        return []
    med = median(v for _, v in valid)
    mad = median(abs(v - med) for _, v in valid)
    limit = max(z_thresh * 1.4826 * mad, (min_gap_pct / 100.0) * med)
    outliers = []
    for idx, val in valid:
        slow_delta = (val - med) if higher_is_worse else (med - val)
        if slow_delta > limit:
            outliers.append(
                {
                    "index": idx,
                    "value": val,
                    "median": med,
                    "delta_pct": round((val - med) / med * 100.0, 2),
                }
            )
    return outliers


def cupti_launch_cost_ns() -> float:
    exe, shm = str(find_lib("cuproof-calibrate")), f"/cuproof-cost-{os.getpid()}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CUPROOF_") and k != "CUDA_INJECTION64_PATH"}
    injected = {**env, "CUPROOF_SHM": shm, "CUPROOF_SHM_CREATE": "1", "CUDA_INJECTION64_PATH": str(find_lib("libcuproof_inject.so"))}
    try:
        bare, traced = (
            float(subprocess.check_output([exe, "--launch-cost"], env=e, text=True, timeout=20)) for e in (env, injected)
        )
    finally:
        lib().cuproof_ring_unlink(shm.encode())
    return max(traced - bare, 100.0)


def run_calibrate(out_path: str | None = None, min_gap_pct: float = 5.0, repeats: int = 15) -> dict:
    probe_exe = find_lib("cuproof-calibrate")
    probe_data = json.loads(subprocess.check_output([str(probe_exe), str(repeats)], text=True))

    gemm_results = {}
    try:
        gemm_exe = find_lib("cuproof-gemm")
        for dt in ("fp16", "bf16", "fp8", "fp4"):
            gemm_results[dt] = json.loads(subprocess.check_output([str(gemm_exe), dt], text=True))
    except FileNotFoundError:
        pass

    for gpu in probe_data.get("gpus", []):
        gpu["slow_sms"] = detect_outliers_mad(
            gpu.get("sm_p50_ns", []), min_gap_pct=min_gap_pct, higher_is_worse=True
        )

    gpus = probe_data.get("gpus", [])
    slow_gpus = detect_outliers_mad(
        [g.get("hbm_gbs", 0.0) for g in gpus], min_gap_pct=min_gap_pct, higher_is_worse=False
    )
    report = {
        "gpus": gpus,
        "p2p": probe_data.get("p2p", []),
        "gemm": gemm_results,
        "slow_gpus": slow_gpus,
        "min_gap_pct": min_gap_pct,
    }
    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2) + "\n")
    return report
