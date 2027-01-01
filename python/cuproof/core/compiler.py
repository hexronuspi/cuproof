import re
from dataclasses import dataclass

OP_MAP = {">": 1, ">=": 2, "<": 3, "<=": 4}
METRIC_DURATION_NS = 1
METRIC_BASELINE_RATIO = 2
METRIC_NAN_DETECTED = 3
METRIC_LOSS_SPIKE = 4
METRIC_COLLECTIVE_STALL = 5
METRIC_GPU_IDLE_GAP = 6

_RE_RATIO = re.compile(r"^\s*duration_ns\s*(>=|<=|>|<)\s*([0-9]+(?:\.[0-9]+)?)\s*\*\s*baseline\.p50_ns\s*$")
_RE_CONST = re.compile(r"^\s*duration_ns\s*(>=|<=|>|<)\s*([0-9]+)\s*$")


@dataclass(frozen=True)
class CompiledPredicate:
    rule_id: int
    name_glob: str
    op: int
    metric: int
    threshold_ns: int
    ratio: float
    tier: str = "TIER 0 (CUPTI + <=0.10 us/kernel)"


def compile_predicate(rule_id: int, name_glob: str, where: str | None) -> CompiledPredicate:
    if not where:
        return CompiledPredicate(rule_id, name_glob, 2, METRIC_DURATION_NS, 0, 0.0)
    if m := _RE_RATIO.match(where):
        return CompiledPredicate(rule_id, name_glob, OP_MAP[m.group(1)], METRIC_BASELINE_RATIO, 0, float(m.group(2)))
    if m := _RE_CONST.match(where):
        return CompiledPredicate(rule_id, name_glob, OP_MAP[m.group(1)], METRIC_DURATION_NS, int(m.group(2)), 0.0)
    raise ValueError(f"unsupported fast-path predicate: {where!r}")


def compile_trigger(rule_id: int, spec) -> CompiledPredicate:
    if spec.kind == "kernel_end":
        return compile_predicate(rule_id, spec.name, spec.where)
    if spec.kind == "nan_detected":
        return CompiledPredicate(rule_id, spec.name, 2, METRIC_NAN_DETECTED, 0, 0.0)
    if spec.kind == "step_loss_spike":
        return CompiledPredicate(rule_id, spec.name, 1, METRIC_LOSS_SPIKE, 0, float(spec.threshold))
    if spec.kind == "collective_stall":
        return CompiledPredicate(
            rule_id, spec.name, 2, METRIC_COLLECTIVE_STALL, int(float(spec.threshold) * 1e6), 0.0
        )
    if spec.kind == "gpu_idle_gap":
        return CompiledPredicate(
            rule_id, "*", 2, METRIC_GPU_IDLE_GAP, int(float(spec.threshold) * 1e6), 0.0
        )
    raise ValueError(f"unsupported trigger kind: {spec.kind!r}")
