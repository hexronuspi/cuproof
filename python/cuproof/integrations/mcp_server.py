import json
import os
from pathlib import Path
import sys

from ..gpu.calibrate import run_calibrate
from ..analysis.diff import diff_groups
from ..core.native import read_events, read_summary
from ..gpu.verify import interleaved_replay_pair, run_replay, verify_code_diff, verify_replay

TOOLS = [
    {
        "name": "list_runs",
        "description": "List .cplog and .cprepro files in the configured store directory",
        "inputSchema": {"type": "object", "properties": {"dir": {"type": "string"}}},
    },
    {
        "name": "read_summary",
        "description": "Read a .cplog summary JSON",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
    {
        "name": "diff_runs",
        "description": "Compare baseline and candidate .cplog runs",
        "inputSchema": {
            "type": "object",
            "properties": {
                "base": {"type": "array", "items": {"type": "string"}},
                "cand": {"type": "array", "items": {"type": "string"}},
                "min_delta_pct": {"type": "number"},
            },
            "required": ["base", "cand"],
        },
    },
    {
        "name": "explain_run",
        "description": "Run cuproof analyzers on a .cplog summary",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "baseline_path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "replay_bundle",
        "description": "Replay a .cprepro bundle with optional launch overrides",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle": {"type": "string"},
                "trials": {"type": "integer"},
                "dtype": {"type": "string"},
                "override_block": {"type": "string"},
                "override_grid": {"type": "string"},
                "override_smem": {"type": "integer"},
            },
            "required": ["bundle"],
        },
    },
    {
        "name": "verify_fix",
        "description": "Verify a launch override against a .cprepro bundle",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle": {"type": "string"},
                "dtype": {"type": "string"},
                "override_block": {"type": "string"},
                "override_grid": {"type": "string"},
                "override_smem": {"type": "integer"},
                "trials": {"type": "integer"},
                "atol": {"type": "number"},
            },
            "required": ["bundle"],
        },
    },
    {
        "name": "verify_code_diff",
        "description": "Apply a patch in an isolated copy and verify speedup",
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo_dir": {"type": "string"},
                "patch": {"type": "string"},
                "build_cmd": {"type": "array", "items": {"type": "string"}},
                "bench_cmd": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["repo_dir", "patch", "bench_cmd"],
        },
    },
    {
        "name": "calibrate",
        "description": "Run GPU SM/HBM/L2/GEMM calibration",
        "inputSchema": {"type": "object", "properties": {"repeats": {"type": "integer"}}},
    },
]


def _resolve_store_path(path_str: str) -> str:
    store_env = os.environ.get("CUPROOF_STORE")
    p = Path(path_str)
    if not store_env:
        return str(p.resolve())
    store = Path(store_env).resolve()
    target = (store / p).resolve() if not p.is_absolute() else p.resolve()
    if target != store and store not in target.parents:
        raise PermissionError(f"path outside CUPROOF_STORE: {path_str}")
    return str(target)


def _call_tool(name: str, args: dict) -> dict:
    if name == "list_runs":
        root = Path(_resolve_store_path(args.get("dir") or os.environ.get("CUPROOF_STORE") or "."))
        logs = sorted(str(p) for p in root.glob("*.cplog"))
        bundles = sorted(str(p) for p in root.glob("*.cprepro"))
        return {"store": str(root), "cplogs": logs, "bundles": bundles}
    if name == "read_summary":
        return read_summary(_resolve_store_path(args["path"]))
    if name == "diff_runs":
        bases = [read_summary(_resolve_store_path(p)) for p in args["base"]]
        cands = [read_summary(_resolve_store_path(p)) for p in args["cand"]]
        return diff_groups(bases, cands, min_delta_pct=float(args.get("min_delta_pct", 10.0))).__dict__
    if name == "explain_run":
        from .. import RuleContext

        log_path = _resolve_store_path(args["path"])
        summary = read_summary(log_path)
        summary["events_path"] = log_path
        hs = Path(f"{log_path}.host_samples.json")
        if hs.exists():
            try:
                summary["host_samples"] = json.loads(hs.read_text())
            except Exception:
                pass
        cs = Path(f"{log_path}.counters.json")
        if cs.exists():
            try:
                summary["counters"] = json.loads(cs.read_text())
            except Exception:
                pass
        base = read_summary(_resolve_store_path(args["baseline_path"])) if args.get("baseline_path") else {}
        ctx = RuleContext(summary=summary, baseline=base)
        nodes = ctx.explain(None, analyzers=["env", "roofline", "memory", "host_bubble"])
        return {"causes": [n.__dict__ for n in nodes]}
    if name == "replay_bundle":
        return run_replay(
            _resolve_store_path(args["bundle"]),
            trials=max(1, min(int(args.get("trials", 20)), 500)),
            dtype=str(args.get("dtype", "bytes")),
            override_block=args.get("override_block"),
            override_grid=args.get("override_grid"),
            override_smem=args.get("override_smem"),
        )
    if name == "verify_fix":
        trials = max(1, min(int(args.get("trials", 20)), 500))
        dtype = str(args.get("dtype", "bytes"))
        atol = args.get("atol")
        if atol is not None and dtype == "bytes":
            raise ValueError("atol needs dtype (e.g. fp32, bf16); the default compares exact bytes")
        base, cand = interleaved_replay_pair(
            _resolve_store_path(args["bundle"]),
            trials=trials,
            dtype=dtype,
            override_block=args.get("override_block"),
            override_grid=args.get("override_grid"),
            override_smem=args.get("override_smem"),
        )
        ver = verify_replay(base, cand, atol=float(atol if atol is not None else 1e-4))
        return {"base": base, "candidate": cand, "verify": ver.__dict__}
    if name == "verify_code_diff":
        if os.environ.get("CUPROOF_MCP_ALLOW_EXEC") != "1":
            raise PermissionError("verify_code_diff disabled; set CUPROOF_MCP_ALLOW_EXEC=1 to allow")
        ver = verify_code_diff(
            _resolve_store_path(args["repo_dir"]),
            args["patch"],
            build_cmd=args.get("build_cmd"),
            bench_cmd=args["bench_cmd"],
        )
        return ver.__dict__
    if name == "calibrate":
        return run_calibrate(repeats=max(1, min(int(args.get("repeats", 10)), 100)))
    raise ValueError(f"unknown tool: {name}")


def handle_request(req: dict) -> dict | None:
    if "id" not in req:
        return None
    rid = req["id"]
    method = req.get("method", "")
    params = req.get("params") or {}
    try:
        if method == "ping":
            result = {}
        elif method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "cuproof", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            }
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            out = _call_tool(params["name"], params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": json.dumps(out)}]}
        else:
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}}
        return {"jsonrpc": "2.0", "id": rid, "result": result}
    except Exception as exc:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32000, "message": str(exc)}}


def serve_stdio():
    if not os.environ.get("CUPROOF_STORE"):
        os.environ["CUPROOF_STORE"] = str(Path.cwd().resolve())
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("request must be a JSON object")
        except Exception as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"parse error: {exc}"}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
