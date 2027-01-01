import subprocess

from ..analyzers.roofline import peaks_for
from .verify import run_replay


_EVENT_OVERHEAD_NS = 10_000


def project(res: dict) -> dict:
    here, source = peaks_for(res["gpu_name"])[0], peaks_for(res["source_gpu_name"])[0]
    live, p50 = res["source_duration_ns"], res["p50_ns"]
    checked = res["has_ref"] and not res["redacted"]
    return {
        "device": res["device"],
        "gpu_name": res["gpu_name"],
        "sm_arch": res["sm_arch"],
        "code": res["code"],
        "p50_ns": p50,
        "speedup_vs_source_gpu": round(live / p50, 3) if live and p50 else None,
        "speedup_reliable": min(live, p50) >= 10 * _EVENT_OVERHEAD_NS,
        "tflops_ratio": round(here / source, 3) if here and source else None,
        "bitwise_match": res["bitwise_match"] if checked else None,
        "max_abs_err": res["max_abs_err"] if checked else None,
        **({"jit": res["jit"]} if "jit" in res else {}),
    }


#un-tested: more than one GPU, and replay on an SM version other than the source's
def compare_gpus(bundle: str, devices: list[int], trials: int = 20, dtype: str = "bytes") -> dict:
    rows, source = [], {}
    for d in devices:
        try:
            res = run_replay(bundle, device=d, trials=trials, dtype=dtype, l2_flush=False)
            source = {"gpu_name": res["source_gpu_name"], "sm_arch": res["source_sm_arch"], "duration_ns": res["source_duration_ns"], "kernel": res["kernel"]}
            rows.append(project(res))
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            rows.append({"device": d, "error": str(exc)})
    return {"source": source, "devices": rows}
