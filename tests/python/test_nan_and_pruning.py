import math
from pathlib import Path
import struct

import cuproof
from cuproof.gpu.ablation import ModelGate, find_dead_groups, run_gpu_stats
from cuproof.core.compiler import compile_trigger
from cuproof.gpu.numerical import CheckpointManager, fp32_intervention, trace_backward_taint


def test_planted_fp8_nan_confirmed_under_10s(tmp_path: Path):
    ckpt = CheckpointManager(str(tmp_path / "ckpts"), max_keep=2)
    ckpt.save(10, {"scale": 1.0, "x": 200.0})

    def step_fn(step, state):
        val = state["x"] * (4.0 if step == 12 else 1.0)
        return {"step": step, "val": val, "fp8_out": float("nan") if val > 448.0 else val}

    hit = ckpt.replay_to_bad_kernel(12, step_fn, lambda l: math.isnan(l["fp8_out"]))
    assert hit is not None and hit["bad_step"] == 12

    events = [
        {"event_id": 1, "name": "embed", "inputs": [10], "outputs": [20], "has_nan": False},
        {"event_id": 2, "name": "fp8_gemm", "inputs": [20], "outputs": [30], "has_nan": True},
        {"event_id": 3, "name": "layernorm", "inputs": [30], "outputs": [40], "has_nan": True},
        {"event_id": 4, "name": "loss", "inputs": [40], "outputs": [50], "has_nan": True},
    ]
    taint = trace_backward_taint(events, 4)
    assert taint["patient_zero"]["name"] == "fp8_gemm"

    overwrite_events = [
        {"event_id": 1, "name": "old_nan", "inputs": [], "outputs": [30], "has_nan": True},
        {"event_id": 2, "name": "clean_write", "inputs": [], "outputs": [30], "has_nan": False},
        {"event_id": 3, "name": "new_nan", "inputs": [30], "outputs": [40], "has_nan": True},
    ]
    taint2 = trace_backward_taint(overwrite_events, 3)
    assert taint2["patient_zero"]["name"] == "new_nan"

    cause = cuproof.CauseNode("numerical", "FP8 overflow in fp8_gemm")
    res = fp32_intervention(
        lambda x: float("nan") if x > 448.0 else x,
        lambda x: float(x),
        hit["launch"]["val"],
        cause=cause,
    )
    assert res.status == "CONFIRMED"
    assert res.elapsed_s < 10.0
    assert cause.confidence == "CONFIRMED"


def test_planted_dead_head_confirmed_prunable_on_gpu(tmp_path: Path):
    weights = [
        [1.0, -0.5, 0.8, 0.2],
        [1e-5, 1e-5, 1e-5, 1e-5],
        [0.7, 0.4, -0.9, 0.3],
        [-0.6, 0.9, 0.1, -0.4],
    ]
    acts = [[1.0] * 4 for _ in range(4)]
    wf = tmp_path / "w.f32"
    xf = tmp_path / "x.f32"
    wf.write_bytes(struct.pack("<16f", *[v for row in weights for v in row]))
    xf.write_bytes(struct.pack("<16f", *[v for row in acts for v in row]))

    stats = run_gpu_stats(str(wf), groups=4, acts_path=str(xf))
    causes = find_dead_groups(stats, "layer0.attn.heads")
    assert len(causes) == 1
    assert causes[0].evidence["group"] == 1
    assert causes[0].confidence == "SUSPECTED"

    def eval_fn(wmap):
        heads = wmap["layer0.attn.heads"]
        logits = [[sum(heads[h][c] for h in range(4)) for c in range(4)]]
        active = sum(1 for row in heads if any(abs(v) > 0 for v in row))
        return {"logits": logits, "latency_ns": 1000.0 * active}

    ctx = cuproof.RuleContext()
    ver = ctx.verify(
        {"layer0.attn.heads": weights},
        causes[0].suggestions,
        model_gate=ModelGate(max_kl=0.01, min_top1=0.995, max_ppl_delta=0.05),
        eval_fn=eval_fn,
        cause=causes[0],
    )
    assert ver.status == "CONFIRMED"
    assert causes[0].confidence == "CONFIRMED"
    assert ver.kl_div == 0.0

    bad = ctx.verify(
        {"layer0.attn.heads": weights},
        [cuproof.Suggestion.mask_weights("typo.param", 1, 0.0)],
        eval_fn=eval_fn,
    )
    assert bad.status == "INVALID_TARGET"

    no_gain = ctx.verify(
        {"layer0.attn.heads": weights},
        causes[0].suggestions,
        eval_fn=lambda w: {"logits": [[1.0, 2.0]], "latency_ns": 1000.0},
    )
    assert no_gain.status == "NO_EFFECT"


def test_memory_analyzer_and_triggers():
    assert compile_trigger(1, cuproof.nan_detected()).metric == 3
    assert compile_trigger(2, cuproof.step_loss_spike(4.0)).ratio == 4.0
    assert compile_trigger(3, cuproof.collective_stall(15.0)).threshold_ns == 15_000_000
    assert compile_trigger(4, cuproof.gpu_idle_gap(5.0)).threshold_ns == 5_000_000

    ctx = cuproof.RuleContext(
        summary={"alloc": {"alloc_count": 300, "free_count": 10, "current_bytes": 64 << 20, "peak_bytes": 512 << 20, "steady_allocs": 12}},
        baseline={"alloc": {"peak_bytes": 256 << 20}},
    )
    nodes = ctx.explain(None, analyzers=["memory"])
    assert len(nodes) >= 2
    assert any("steady state" in n.summary for n in nodes)


def test_arm_capture_next_queues_request():
    ctx1 = cuproof.RuleContext()
    ctx2 = cuproof.RuleContext()
    seen = []
    req1 = ctx1.arm_capture_next("attn*", min_duration_ns=50000, on_capture=lambda r: seen.append(r))
    req2 = ctx2.arm_capture_next("attn*", min_duration_ns=50000, on_capture=lambda r: seen.append(r))
    assert req1["id"] != req2["id"]
    assert req1["name_glob"] == "attn*"
    assert len(ctx1.pending_captures) == 1
    assert req1["id"] in ctx1._capture_callbacks
