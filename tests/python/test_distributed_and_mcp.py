import json
from pathlib import Path
import sys

import cuproof
from cuproof.analyzers.host_bubble import correlate_host_samples, detect_gpu_idle_gaps
from cuproof.distributed import attribute_nccl_straggler, calibrate_fleet, diff_ranks
from cuproof.integrations.mcp_server import handle_request
from cuproof.analysis.provenance import diff_provenance, parse_triton_meta, parse_xla_hlo


def test_nccl_straggler_attribution_8_ranks():
    traces = {}
    for r in range(8):
        start = 10_000_000 if r != 5 else 25_000_000
        dur = 20_000_000 if r != 5 else 5_000_000
        traces[r] = [{"name": "ncclDevKernel_AllReduce", "comm_id": "dp", "seq": 0, "start_ns": start, "duration_ns": dur}]
    reps = attribute_nccl_straggler(traces, min_gap_ms=2.0)
    assert len(reps) == 1
    assert reps[0].straggler_rank == 5
    assert sorted(reps[0].waiting_ranks) == [0, 1, 2, 3, 4, 6, 7]
    assert reps[0].cause.confidence == "SUSPECTED"


def test_cross_rank_diff_and_fleet_calibration():
    summaries = {
        r: {"kernels": {"attn_fwd": {"p50_ns": 100_000 if r != 3 else 145_000}}}
        for r in range(8)
    }
    res = diff_ranks(summaries, min_gap_pct=10.0)
    assert res["status"] == "FAIL"
    assert res["slow_rank_kernels"]["attn_fwd"][0]["rank"] == 3

    fleet = [
        {"node": f"n{i}", "gpus": [{"device": 0, "hbm_gbs": 300.0 if i != 6 else 180.0}], "p2p": []}
        for i in range(8)
    ]
    frep = calibrate_fleet(fleet, min_gap_pct=5.0)
    assert frep["status"] == "FAIL"
    assert frep["slow_gpus"][0]["node"] == "n6"


def test_provenance_and_host_bubble():
    base = parse_triton_meta({"name": "flash_attn", "num_warps": 4, "num_stages": 3})
    cand = parse_triton_meta({"name": "flash_attn", "num_warps": 8, "num_stages": 2})
    node = diff_provenance(base, cand)
    assert node is not None and "num_warps" in node.evidence["changes"]

    hlo = '%fused = f32[64] fusion(%p0), kind=kLoop, metadata={op_name="mlp/dense" source_file="m.py" source_line=42}'
    parsed = parse_xla_hlo(hlo)
    assert len(parsed) == 1 and parsed[0]["metadata"]["source_file"] == "m.py"

    events = [
        {"name": "k1", "start_ns": 1_000_000, "duration_ns": 500_000},
        {"name": "k2", "start_ns": 12_000_000, "duration_ns": 500_000},
    ]
    gaps = detect_gpu_idle_gaps(events, min_gap_ms=5.0)
    causes = correlate_host_samples(gaps, [{"ts_ns": 5_000_000, "stack": "dataloader.__next__"}])
    assert len(causes) == 1 and "dataloader" in causes[0].summary


def test_code_diff_verify(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    script = repo / "bench.py"
    script.write_text(
        'import json\nprint(json.dumps({"p50_ns": 1000.0, "times_ns": [1000.0]*10, "has_ref": True, "max_abs_err": 0.0, "has_nan": False}))\n'
    )
    patch = (
        "--- a/bench.py\n"
        "+++ b/bench.py\n"
        "@@ -1,2 +1,2 @@\n"
        " import json\n"
        '-print(json.dumps({"p50_ns": 1000.0, "times_ns": [1000.0]*10, "has_ref": True, "max_abs_err": 0.0, "has_nan": False}))\n'
        '+print(json.dumps({"p50_ns": 700.0, "times_ns": [700.0]*10, "has_ref": True, "max_abs_err": 0.0, "has_nan": False}))\n'
    )
    ctx = cuproof.RuleContext()
    ver = ctx.verify(
        str(repo),
        cuproof.Suggestion.code_diff("bench.py", patch),
        bench_cmd=[sys.executable, "bench.py"],
    )
    assert ver.status == "CONFIRMED"
    assert ver.speedup_pct == 30.0


def test_mcp_server_loop(tmp_path: Path):
    from cuproof.cli import main as cli_main
    from cuproof.core.native import find_lib

    init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "cuproof"
    assert handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in tools["result"]["tools"]}
    assert {"read_summary", "diff_runs", "explain_run", "replay_bundle", "verify_fix", "calibrate"} <= names

    bench = find_lib("bench_cuda")
    log = tmp_path / "run.cplog"
    bundle = tmp_path / "k.cprepro"
    rc = cli_main(
        ["run", "--out", str(log), "--capture-kernel", "*work_kernel*", "--capture-out", str(bundle), "--", str(bench), "20"]
    )
    assert rc == 0 and bundle.exists()

    s_resp = handle_request(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read_summary", "arguments": {"path": str(log)}}}
    )
    summary = json.loads(s_resp["result"]["content"][0]["text"])
    assert summary["kernels"]

    v_resp = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "verify_fix",
                "arguments": {"bundle": str(bundle), "override_block": "128,1,1", "trials": 5},
            },
        }
    )
    v_out = json.loads(v_resp["result"]["content"][0]["text"])
    assert v_out["base"]["has_ref"] is True
    assert v_out["verify"]["status"] in {"CONFIRMED", "NO_EFFECT", "REJECTED_ACCURACY"}
