from dataclasses import dataclass
import json
import os
import random
from statistics import median
import subprocess

from .. import CauseNode
from ..analysis.diff import _mw_u_pvalue
from ..core.native import find_lib


@dataclass
class VerifyResult:
    status: str
    speedup_pct: float
    ci95_low_pct: float
    ci95_high_pct: float
    p_value: float
    base_p50_ns: float
    cand_p50_ns: float
    max_abs_err: float
    has_nan: bool | None


def _bootstrap_ci95(base: list[float], cand: list[float], iters: int = 500) -> tuple[float, float]:
    rng = random.Random(42)
    choices = rng.choices
    nb, nc = len(base), len(cand)
    mb, mc = nb >> 1, nc >> 1
    odd_b, odd_c = nb & 1, nc & 1
    deltas = []
    append = deltas.append
    for _ in range(iters):
        sb = choices(base, k=nb)
        sb.sort()
        bm = sb[mb] if odd_b else 0.5 * (sb[mb - 1] + sb[mb])
        if bm > 0:
            sc = choices(cand, k=nc)
            sc.sort()
            cm = sc[mc] if odd_c else 0.5 * (sc[mc - 1] + sc[mc])
            append((bm - cm) / bm * 100.0)
    deltas.sort()
    return round(deltas[int(0.025 * len(deltas))], 2), round(deltas[int(0.975 * len(deltas))], 2)


def run_replay(
    bundle_path: str,
    key: str | None = None,
    trials: int = 20,
    warmup: int = 5,
    l2_flush: bool = True,
    dtype: str = "bytes",
    override_block: str | None = None,
    override_grid: str | None = None,
    override_smem: int | None = None,
    override_cluster: str | None = None,
    module: str | None = None,
    kernel: str | None = None,
    describe: bool = False,
    from_ptx: bool = False,
    device: int | None = None,
    timeout_s: float = 30.0,
) -> dict:
    exe = find_lib("cuproof-replay")
    cmd = [str(exe), bundle_path, "--trials", str(trials), "--warmup", str(warmup), "--dtype", dtype]
    if not l2_flush:
        cmd.append("--no-l2-flush")
    if override_block:
        cmd += ["--override-block", override_block]
    if override_grid:
        cmd += ["--override-grid", override_grid]
    if override_smem is not None:
        cmd += ["--override-smem", str(override_smem)]
    if override_cluster:
        cmd += ["--override-cluster", override_cluster]
    if module:
        cmd += ["--module", module]
    if kernel:
        cmd += ["--kernel", kernel]
    if describe:
        cmd.append("--describe")
    if from_ptx:
        cmd.append("--from-ptx")
    if device is not None:
        cmd += ["--device", str(device)]
    env = None
    if key is not None:
        env = os.environ.copy()
        env["CUPROOF_BUNDLE_KEY"] = key
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or f"cuproof-replay exited with {proc.returncode}"
        raise RuntimeError(msg)
    return json.loads(proc.stdout)


def interleaved_replay_pair(
    bundle_path: str,
    key: str | None = None,
    trials: int = 20,
    dtype: str = "bytes",
    rounds: int = 4,
    timeout_s: float = 30.0,
    **overrides,
) -> tuple[dict, dict]:
    r = max(1, min(rounds, trials))
    per_round = max(1, trials // r)
    base_times: list[float] = []
    cand_times: list[float] = []
    base_agg: dict | None = None
    cand_agg: dict | None = None

    def _merge(agg: dict | None, cur: dict) -> dict:
        if agg is None:
            return dict(cur)
        agg["max_abs_err"] = max(float(agg.get("max_abs_err", 0.0)), float(cur.get("max_abs_err", 0.0)))
        for k in ("has_nan", "new_nan"):
            if cur.get(k) is not None:
                agg[k] = bool(agg.get(k)) or bool(cur[k])
        agg["bitwise_match"] = bool(agg.get("bitwise_match", True)) and bool(cur.get("bitwise_match", False))
        agg["has_ref"] = bool(agg.get("has_ref", False)) and bool(cur.get("has_ref", False))
        agg["redacted"] = bool(agg.get("redacted", False)) or bool(cur.get("redacted", False))
        return agg

    common = {k: overrides.pop(k) for k in ("device", "warmup", "l2_flush", "from_ptx", "cupti_cost_ns") if k in overrides}
    for _ in range(r):
        b_res = run_replay(
            bundle_path, key=key, trials=per_round, dtype=dtype, timeout_s=timeout_s, **common
        )
        c_res = run_replay(
            bundle_path,
            key=key,
            trials=per_round,
            dtype=dtype,
            timeout_s=timeout_s,
            **common,
            **overrides,
        )
        base_agg = _merge(base_agg, b_res)
        cand_agg = _merge(cand_agg, c_res)
        base_times.extend(b_res["times_ns"])
        cand_times.extend(c_res["times_ns"])
    assert base_agg is not None and cand_agg is not None
    base_agg["times_ns"] = base_times
    base_agg["p50_ns"] = median(base_times) if base_times else 0.0
    cand_agg["times_ns"] = cand_times
    cand_agg["p50_ns"] = median(cand_times) if cand_times else 0.0
    return base_agg, cand_agg


def verify_replay(
    base_res: dict,
    cand_res: dict,
    atol: float = 1e-4,
    min_gain_pct: float = 2.0,
    alpha: float = 0.05,
    cause: CauseNode | None = None,
) -> VerifyResult:
    if cand_res.get("redacted") or not cand_res.get("has_ref"):
        return VerifyResult(
            "UNVERIFIED_NO_REF",
            0.0,
            0.0,
            0.0,
            1.0,
            base_res["p50_ns"],
            cand_res["p50_ns"],
            cand_res.get("max_abs_err", 0.0),
            cand_res.get("has_nan"),
        )
    bad_nan = bool(cand_res["new_nan"]) if "new_nan" in cand_res else bool(cand_res.get("has_nan"))
    bad_bytes = cand_res.get("dtype") == "bytes" and not cand_res.get("bitwise_match")
    if bad_nan or bad_bytes or cand_res.get("max_abs_err", 0.0) > atol:
        return VerifyResult(
            "REJECTED_ACCURACY",
            0.0,
            0.0,
            0.0,
            1.0,
            base_res["p50_ns"],
            cand_res["p50_ns"],
            cand_res.get("max_abs_err", 0.0),
            cand_res.get("has_nan"),
        )
    bt, ct = base_res["times_ns"], cand_res["times_ns"]
    bp, cp = median(bt), median(ct)
    gain = ((bp - cp) / bp) * 100.0 if bp > 0 else 0.0
    lo, hi = _bootstrap_ci95(bt, ct)
    p_val = _mw_u_pvalue(bt, ct)
    confirmed = gain >= min_gain_pct and lo > 0.0 and p_val <= alpha
    if confirmed and cause is not None:
        cause.confidence = "CONFIRMED"
    return VerifyResult(
        "CONFIRMED" if confirmed else "NO_EFFECT",
        round(gain, 2),
        lo,
        hi,
        round(p_val, 4),
        bp,
        cp,
        cand_res.get("max_abs_err", 0.0),
        cand_res.get("has_nan"),
    )


def verify_code_diff(
    repo_dir: str,
    patch_text: str,
    build_cmd: list[str] | None = None,
    bench_cmd: list[str] | None = None,
    min_gain_pct: float = 2.0,
    alpha: float = 0.05,
    cause: CauseNode | None = None,
    timeout_s: float = 300.0,
) -> VerifyResult:
    from pathlib import Path
    import shutil
    import tempfile

    if not bench_cmd:
        raise ValueError("verify_code_diff requires bench_cmd")
    root = Path(repo_dir).resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        for name in (*dirnames, *filenames):
            p = Path(dirpath) / name
            if p.is_symlink():
                target = p.resolve()
                if target != root and root not in target.parents:
                    raise PermissionError(f"symlink escapes repo_dir: {p}")
    tmp = tempfile.mkdtemp(prefix="cuproof_diff_verify_")
    try:
        base_work = os.path.join(tmp, "base")
        cand_work = os.path.join(tmp, "cand")
        shutil.copytree(root, base_work, symlinks=True)
        shutil.copytree(root, cand_work, symlinks=True)
        if build_cmd:
            subprocess.run(build_cmd, cwd=base_work, capture_output=True, text=True, check=True, timeout=timeout_s)
        base_out = subprocess.run(bench_cmd, cwd=base_work, capture_output=True, text=True, check=True, timeout=timeout_s)
        base_res = json.loads(base_out.stdout)

        ap = subprocess.run(
            ["patch", "-p1"], input=patch_text, cwd=cand_work, capture_output=True, text=True, timeout=timeout_s
        )
        if ap.returncode != 0:
            raise RuntimeError(f"patch failed: {ap.stderr.strip() or ap.stdout.strip()}")
        if build_cmd:
            subprocess.run(build_cmd, cwd=cand_work, capture_output=True, text=True, check=True, timeout=timeout_s)
        cand_out = subprocess.run(bench_cmd, cwd=cand_work, capture_output=True, text=True, check=True, timeout=timeout_s)
        cand_res = json.loads(cand_out.stdout)
        return verify_replay(
            base_res, cand_res, min_gain_pct=min_gain_pct, alpha=alpha, cause=cause
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
