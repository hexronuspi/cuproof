from dataclasses import dataclass
import json
import math
import subprocess

from .. import CauseNode, Suggestion
from ..core.native import find_lib


@dataclass(frozen=True)
class ModelGate:
    max_kl: float = 0.01
    min_top1: float = 0.995
    max_ppl_delta: float = 0.05


@dataclass
class MaskVerifyResult:
    status: str
    kl_div: float
    top1_agreement: float
    ppl_delta: float
    speedup_pct: float
    masked_params: list[str]


def _softmax(row: list[float]) -> list[float]:
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def evaluate_model_gate(
    base_logits: list[list[float]],
    cand_logits: list[list[float]],
    gate: ModelGate | None = None,
    targets: list[int] | None = None,
) -> tuple[bool, float, float, float]:
    g = gate or ModelGate()
    n = len(base_logits)
    if n != len(cand_logits) or n == 0:
        return False, float("inf"), 0.0, float("inf")
    exp = math.exp
    log = math.log
    kl_sum = 0.0
    agree = 0
    base_nll = 0.0
    cand_nll = 0.0
    min_log_p = log(1e-12)
    for i in range(n):
        rb = base_logits[i]
        rc = cand_logits[i]
        m = len(rb)
        if m != len(rc) or m == 0:
            return False, float("inf"), 0.0, float("inf")
        mb = max(rb)
        mc = max(rc)
        tb = rb.index(mb)
        tc = rc.index(mc)
        if tb == tc:
            agree += 1
        exps_b = [exp(v - mb) for v in rb]
        sb = sum(exps_b) or 1.0
        sc = sum(exp(v - mc) for v in rc) or 1.0
        inv_sb = 1.0 / sb
        log_sb = mb + log(sb)
        log_sc = mc + log(sc)
        diff_ls = log_sc - log_sb
        c_floor = log_sc + min_log_p
        p_thresh = 1e-12 * sb
        kl_row = 0.0
        for eb, b_val, c_val in zip(exps_b, rb, rc):
            if eb > p_thresh:
                if c_val >= c_floor:
                    kl_row += eb * (b_val - c_val + diff_ls)
                else:
                    kl_row += eb * (b_val - log_sb - min_log_p)
        kl_sum += kl_row * inv_sb
        tgt = targets[i] if targets is not None else tb
        lp_b = rb[tgt] - log_sb
        lp_c = rc[tgt] - log_sc
        base_nll -= lp_b if lp_b > min_log_p else min_log_p
        cand_nll -= lp_c if lp_c > min_log_p else min_log_p
    kl = kl_sum / n
    top1 = agree / n
    ppl_delta = abs(exp(cand_nll / n) - exp(base_nll / n))
    ok = kl <= g.max_kl and top1 >= g.min_top1 and ppl_delta <= g.max_ppl_delta
    return ok, round(kl, 6), round(top1, 6), round(ppl_delta, 6)


def apply_weight_mask(weights: dict, suggestion: Suggestion) -> dict:
    out = {}
    for k, v in weights.items():
        if isinstance(v, list):
            out[k] = [row[:] if isinstance(row, list) else row for row in v]
        elif hasattr(v, "clone"):
            out[k] = v.clone()
        elif hasattr(v, "copy"):
            out[k] = v.copy()
        else:
            out[k] = v
    if suggestion.target not in out:
        return out
    slc = suggestion.value["slice"]
    fill = float(suggestion.value.get("value", 0.0))
    arr = out[suggestion.target]
    if isinstance(arr, list):
        if isinstance(slc, int):
            arr[slc] = [fill] * len(arr[slc]) if isinstance(arr[slc], list) else fill
        elif isinstance(slc, slice):
            for idx in range(*slc.indices(len(arr))):
                arr[idx] = [fill] * len(arr[idx]) if isinstance(arr[idx], list) else fill
    else:
        arr[slc] = fill
    return out


def verify_weight_mask(
    weights: dict,
    suggestions: list[Suggestion],
    eval_fn=None,
    gate: ModelGate | None = None,
    min_gain_pct: float = 1.0,
    cause: CauseNode | None = None,
) -> MaskVerifyResult:
    masked = weights
    names = []
    for s in suggestions:
        if s.target not in weights:
            return MaskVerifyResult("INVALID_TARGET", float("inf"), 0.0, float("inf"), 0.0, [s.target])
        masked = apply_weight_mask(masked, s)
        names.append(s.target)
    if eval_fn is None:
        return MaskVerifyResult("UNVERIFIED_NO_EVAL", float("inf"), 0.0, float("inf"), 0.0, names)
    base_res = eval_fn(weights)
    cand_res = eval_fn(masked)
    ok, kl, top1, ppl = evaluate_model_gate(
        base_res["logits"], cand_res["logits"], gate=gate, targets=base_res.get("targets")
    )
    bt, ct = float(base_res.get("latency_ns", 0.0)), float(cand_res.get("latency_ns", 0.0))
    gain = ((bt - ct) / bt * 100.0) if bt > 0 else 0.0
    if not ok:
        status = "REJECTED_ACCURACY"
    elif bt > 0 and gain >= min_gain_pct:
        status = "CONFIRMED"
        if cause is not None:
            cause.confidence = "CONFIRMED"
    else:
        status = "NO_EFFECT"
    return MaskVerifyResult(status, kl, top1, ppl, round(gain, 2), names)


def run_gpu_stats(weights_path: str, groups: int = 1, acts_path: str | None = None, eps: float = 1e-6) -> dict:
    exe = find_lib("cuproof-stats")
    cmd = [str(exe), "--weights", weights_path, "--groups", str(groups), "--eps", str(eps)]
    if acts_path:
        cmd += ["--acts", acts_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"cuproof-stats exited {proc.returncode}")
    return json.loads(proc.stdout)


def find_dead_groups(
    stats_report: dict,
    param_name: str,
    min_zero_frac: float = 0.95,
    max_l2: float = 1e-4,
) -> list[CauseNode]:
    nodes = []
    for g in stats_report.get("groups", []):
        if g.get("zero_frac", 0.0) >= min_zero_frac or g.get("l2", 0.0) <= max_l2:
            idx = int(g["group"])
            nodes.append(
                CauseNode(
                    analyzer="tensor_stats",
                    summary=f"{param_name}[{idx}] appears dead (zero_frac={g['zero_frac']:.3f}, l2={g['l2']:.3g})",
                    confidence="SUSPECTED",
                    evidence=g,
                    suggestions=[Suggestion.mask_weights(param_name, idx, 0.0)],
                )
            )
    return nodes
