from dataclasses import dataclass, field
import itertools
from typing import Callable
import warnings

_RULE_REGISTRY: list["RuleSpec"] = []
_ANALYZER_REGISTRY: dict[str, "AnalyzerSpec"] = {}
_CAPTURE_SEQ = itertools.count(1)


@dataclass(frozen=True)
class TriggerSpec:
    kind: str
    name: str = "*"
    where: str | None = None
    threshold: float = 0.0


@dataclass
class RuleSpec:
    rule_id: int
    name: str
    when: TriggerSpec
    fn: Callable


@dataclass(frozen=True)
class CaptureResult:
    status: str
    bundle_path: str | None = None
    kernel_name: str = ""


@dataclass(frozen=True)
class Suggestion:
    kind: str
    target: str
    value: object

    @staticmethod
    def config(target: str, value: object) -> "Suggestion":
        return Suggestion("config", target, value)

    @staticmethod
    def code_diff(target: str, patch: str) -> "Suggestion":
        return Suggestion("code_diff", target, patch)

    @staticmethod
    def mask_weights(param: str, slc: object, value: float = 0.0) -> "Suggestion":
        return Suggestion("mask_weights", param, {"slice": slc, "value": value})

    @staticmethod
    def training_config(target: str, value: object) -> "Suggestion":
        return Suggestion("training_config", target, value)


@dataclass
class CauseNode:
    analyzer: str
    summary: str
    confidence: str = "SUSPECTED"
    evidence: dict = field(default_factory=dict)
    suggestions: list[Suggestion] = field(default_factory=list)


@dataclass
class AnalyzerSpec:
    name: str
    cost: str
    fn: Callable


@dataclass
class TriggerEvent:
    event_id: int
    rule_id: int
    kernel_name: str
    duration_ns: int
    baseline_p50_ns: int


@dataclass
class RuleContext:
    reports: list[dict] = field(default_factory=list)
    ci_failed: bool = False
    summary: dict = field(default_factory=dict)
    baseline: dict = field(default_factory=dict)
    pending_captures: list[dict] = field(default_factory=list)
    _capture_callbacks: dict[str, Callable] = field(default_factory=dict)

    def emit_report(self, **kwargs):
        self.reports.append(kwargs)

    def fail_ci(self, reason: str = "rule triggered"):
        self.ci_failed = True
        self.reports.append({"ci_failed": True, "reason": reason})

    def arm_capture_next(
        self,
        name_glob: str,
        min_duration_ns: int = 0,
        timeout_launches: int = 100000,
        max_mb: int = 256,
        save: str | None = None,
        on_capture: Callable[[CaptureResult], None] | None = None,
    ) -> dict:
        req_id = f"cap_{next(_CAPTURE_SEQ)}"
        req = {
            "id": req_id,
            "name_glob": name_glob,
            "min_duration_ns": int(min_duration_ns),
            "timeout_launches": int(timeout_launches),
            "max_bytes": int(max_mb) << 20,
            "save": save,
            "callback_name": getattr(on_capture, "__qualname__", None),
        }
        self.pending_captures.append(req)
        if on_capture is not None:
            self._capture_callbacks[req_id] = on_capture
        return req

    def explain(self, target, analyzers: list[str | Callable] | None = None) -> list[CauseNode]:
        from . import analyzers as _builtin

        _ = _builtin
        selected = analyzers if analyzers is not None else ["env", "roofline", "memory"]
        nodes: list[CauseNode] = []
        for item in selected:
            if callable(item):
                fn = item
            elif item in _ANALYZER_REGISTRY:
                fn = _ANALYZER_REGISTRY[item].fn
            else:
                raise KeyError(f"unknown analyzer: {item!r}")
            res = fn(target, self)
            if isinstance(res, list):
                nodes.extend(n for n in res if n is not None)
            elif res is not None:
                nodes.append(res)
        return nodes

    def verify(
        self,
        target,
        suggestions: list[Suggestion] | Suggestion,
        atol: float | None = None,
        trials: int = 20,
        dtype: str = "bytes",
        min_gain_pct: float = 2.0,
        model_gate=None,
        eval_fn: Callable | None = None,
        build_cmd: list[str] | None = None,
        bench_cmd: list[str] | None = None,
        cause: CauseNode | None = None,
    ):
        from .gpu.ablation import verify_weight_mask
        from .gpu.verify import interleaved_replay_pair, verify_code_diff, verify_replay

        slist = [suggestions] if isinstance(suggestions, Suggestion) else list(suggestions)
        if not slist:
            return None
        first = slist[0]
        if first.kind == "mask_weights":
            return verify_weight_mask(
                target,
                slist,
                eval_fn=eval_fn,
                gate=model_gate,
                min_gain_pct=min_gain_pct,
                cause=cause,
            )
        if first.kind == "code_diff":
            return verify_code_diff(
                target,
                str(first.value),
                build_cmd=build_cmd,
                bench_cmd=bench_cmd,
                min_gain_pct=min_gain_pct,
                cause=cause,
            )
        if atol is not None and dtype == "bytes":
            warnings.warn(
                "atol is ignored when dtype='bytes'; pass a float dtype such as dtype='fp32'",
                UserWarning,
                stacklevel=2,
            )
        bundle = target.bundle_path if isinstance(target, CaptureResult) else str(target)
        overrides = {s.target: s.value for s in slist if s.kind == "config"}
        base, cand = interleaved_replay_pair(
            bundle,
            trials=trials,
            dtype=dtype,
            override_block=overrides.get("block"),
            override_grid=overrides.get("grid"),
            override_smem=overrides.get("smem"),
        )
        return verify_replay(
            base,
            cand,
            atol=1e-4 if atol is None else atol,
            min_gain_pct=min_gain_pct,
            cause=cause,
        )


def kernel_end(name: str = "*", where: str | None = None) -> TriggerSpec:
    return TriggerSpec("kernel_end", name=name, where=where)


def nan_detected(tensor: str = "loss") -> TriggerSpec:
    return TriggerSpec("nan_detected", name=tensor)


def step_loss_spike(factor: float = 3.0) -> TriggerSpec:
    return TriggerSpec("step_loss_spike", name="loss", threshold=factor)


def collective_stall(min_ms: float = 10.0, name: str = "*nccl*") -> TriggerSpec:
    return TriggerSpec("collective_stall", name=name, threshold=min_ms)


def gpu_idle_gap(min_ms: float = 5.0) -> TriggerSpec:
    return TriggerSpec("gpu_idle_gap", name="*", threshold=min_ms)


def rule(when: TriggerSpec):
    def wrap(fn: Callable):
        spec = RuleSpec(len(_RULE_REGISTRY) + 1, fn.__name__, when, fn)
        _RULE_REGISTRY.append(spec)
        return fn

    return wrap


def analyzer(name: str, cost: str = "tier0"):
    def wrap(fn: Callable):
        _ANALYZER_REGISTRY[name] = AnalyzerSpec(name, cost, fn)
        return fn

    return wrap


def registered_rules() -> list[RuleSpec]:
    return list(_RULE_REGISTRY)


def registered_analyzers() -> dict[str, AnalyzerSpec]:
    return dict(_ANALYZER_REGISTRY)


def clear_rules():
    _RULE_REGISTRY.clear()


from .analysis.diff import diff_summaries

__all__ = [
    "AnalyzerSpec",
    "CaptureResult",
    "CauseNode",
    "RuleContext",
    "RuleSpec",
    "Suggestion",
    "TriggerEvent",
    "TriggerSpec",
    "analyzer",
    "clear_rules",
    "collective_stall",
    "diff_summaries",
    "gpu_idle_gap",
    "kernel_end",
    "nan_detected",
    "registered_analyzers",
    "registered_rules",
    "rule",
    "step_loss_spike",
]
