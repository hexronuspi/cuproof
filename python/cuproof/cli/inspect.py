import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from ..core.native import bundle_binary, find_lib, iter_event_batches, iter_events, lib, merge_cplogs, read_summary
from ..analysis.pm_counters import read_counters
from .common import EXIT_INCONCLUSIVE, _by_rank


def cmd_export(args) -> int:
    from ..integrations.metrics import render_prometheus, serve_metrics

    c = lib()
    if args.perfetto:
        if c.cuproof_cplog_export_perfetto(args.cplog.encode(), args.perfetto.encode()) != 0:
            print("error: perfetto export failed", file=sys.stderr)
            return 1
    if args.parquet:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            print("error: pyarrow required for --parquet export", file=sys.stderr)
            return 1
        writer = None
        try:
            for batch in iter_event_batches(args.cplog, telemetry=True):
                tbl = pa.Table.from_pylist(batch)
                if writer is None:
                    writer = pq.ParquetWriter(args.parquet, tbl.schema)
                writer.write_table(tbl)
            if writer is None:
                summary = read_summary(args.cplog)
                rows = [{"kernel": k, **v} for k, v in summary.get("kernels", {}).items()]
                pq.write_table(pa.Table.from_pylist(rows), args.parquet)
        finally:
            if writer is not None:
                writer.close()
    if args.prometheus:
        Path(args.prometheus).write_text(render_prometheus(read_summary(args.cplog)))
    if args.prometheus_port:
        serve_metrics(lambda: render_prometheus(read_summary(args.cplog)), "127.0.0.1", args.prometheus_port)
    return 0


def cmd_straggler(args) -> int:
    from ..analysis.diff import _check_run_integrity
    from ..distributed import analyze_parallelism, attribute_nccl_straggler
    from ..distributed.parallel import parse_comm

    def _is_coll(e: dict) -> bool:
        return "nccl" in str(e.get("kernel") or e.get("name") or "").lower() or bool(e.get("is_collective"))

    def _collect_colls(cplog_p: str) -> list[dict]:
        return [e for e in iter_events(cplog_p, telemetry=True) if e["kind"] == 2 or _is_coll(e)]

    try:
        if len(args.ranks) == 1:
            s0 = read_summary(args.ranks[0])
            traces: dict[int, list[dict]] = {}
            for ev in iter_events(args.ranks[0]):
                bucket = traces.setdefault(int(ev.get("device_id", 0)), [])
                if _is_coll(ev):
                    bucket.append(ev)
            summaries = {dev: s0 for dev in traces}
        else:
            items = _by_rank(args.ranks)
            summaries = {rk: s for rk, (_, s) in items.items()}
            traces = {rk: _collect_colls(p) for rk, (p, _) in items.items()}
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    reasons: list[str] = []
    if len(traces) < 2:
        reasons.append("need at least 2 ranks")
    for idx, s in summaries.items():
        reasons.extend(_check_run_integrity(f"rank[{idx}]", s))
    coll_counts = [
        sum(
            1
            for e in evs
            if "nccl" in str(e.get("kernel") or e.get("name") or "").lower() or e.get("is_collective")
        )
        for evs in traces.values()
    ]
    if not any(coll_counts):
        reasons.append("no_collectives_recorded")
    elif len(set(coll_counts)) > 1 and not any(parse_comm(e.get("comm_id") or "")[1] for evs in traces.values() for e in evs):
        reasons.append(f"collective_count_mismatch({coll_counts})")
    if reasons:
        print(json.dumps({"status": "INCONCLUSIVE", "reasons": reasons, "stragglers": []}, indent=2))
        return EXIT_INCONCLUSIVE
    reps = attribute_nccl_straggler(traces, min_gap_ms=args.min_gap_ms)
    out = [
        {
            "comm_id": r.comm_id,
            "seq": r.collective_seq,
            "straggler_rank": r.straggler_rank,
            "waiting_ranks": r.waiting_ranks,
            "arrival_skew_ms": r.arrival_skew_ms,
            "max_stall_ms": r.max_stall_ms,
            "summary": r.cause.summary,
            "confidence": r.cause.confidence,
        }
        for r in reps
    ]
    nodes = {rk: 0 if len(args.ranks) == 1 else rk // max(1, args.ranks_per_node) for rk in traces}
    causes = analyze_parallelism(traces, nodes, args.min_gap_ms)
    causes["findings"] = causes["findings"][: args.top]
    bad = bool(out or causes["findings"])
    print(json.dumps({"status": "FAIL" if bad else "PASS", "stragglers": out, "root_causes": causes}, indent=2))
    return 1 if (args.fail_on_straggler and bad) else 0


def _sample_counters(cmd: list[str]) -> dict:
    with tempfile.TemporaryDirectory(prefix="cuproof_pm_") as tmp:
        out = f"{tmp}/pm.cplog"
        py_root = str(Path(__file__).resolve().parents[2])
        subprocess.run(
            [sys.executable, "-m", "cuproof.cli", "run", "--pm-sampling", "--host-stacks", "off", "--out", out, "--", *cmd],
            stdout=subprocess.DEVNULL,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (py_root, os.environ.get("PYTHONPATH"))))},
        )
        return read_counters(out) or {"kernels": {}, "errors": ["PM sampling: the measured command produced no log"]}


def cmd_explain(args) -> int:
    from .. import RuleContext

    try:
        summary = read_summary(args.cplog)
        summary["events_path"] = args.cplog
        hs_path = Path(f"{args.cplog}.host_samples.json")
        if hs_path.exists():
            summary["host_samples"] = json.loads(hs_path.read_text())
        base = read_summary(args.baseline) if args.baseline else {}
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    ctx = RuleContext(summary=summary, baseline=base)
    an = args.analyzers or ["env", "roofline", "memory", "host_bubble"]
    target = None
    if args.replay_cmd:
        target = {"replay_cmd": shlex.split(args.replay_cmd)}
    elif args.bundle:
        trials = "20" if args.hardware_counters else "1"
        target = {"replay_cmd": [str(find_lib("cuproof-replay")), args.bundle, "--trials", trials, "--warmup", "0"]}
    counters = read_counters(args.cplog)
    if args.hardware_counters and not (counters or {}).get("kernels"):
        if target:
            counters = _sample_counters(target["replay_cmd"])
        if not (counters or {}).get("kernels"):
            errors = (counters or {}).get("errors") or ["no hardware counters: record with cuproof run --pm-sampling, or pass --bundle or --replay-cmd"]
            print("error: " + "; ".join(errors), file=sys.stderr)
            return EXIT_INCONCLUSIVE
    if counters and counters["kernels"]:
        summary["pm_counters"], target = counters["kernels"], None
    nodes = ctx.explain(target, analyzers=an)
    print(json.dumps({"causes": [n.__dict__ for n in nodes]}, indent=2))
    return 0


def cmd_merge(args) -> int:
    merge_cplogs(args.cplogs, args.out)
    print(json.dumps({"merged": len(args.cplogs), "out": args.out}))
    return 0


def cmd_verify(args) -> int:
    if args.key:
        os.environ["CUPROOF_TRUSTED_KEYS"] = args.key
    signer = read_summary(args.cplog)["signer"]
    print(json.dumps({"signed": bool(signer), "signer": signer, "trusted": bool(os.environ.get("CUPROOF_TRUSTED_KEYS"))}))
    return 0 if signer else 1


def cmd_serving(args) -> int:
    from ..serving import analyze_request_trace, format_serving_markdown, load_spans

    if args.merge_nodes:
        from ..serving.kv_cache import format_merged_markdown, merge_nodes

        if len(args.spans or []) != 2:
            raise ValueError("--merge-nodes needs --spans PREFILL_SPANS DECODE_SPANS")
        res = merge_nodes(*((load_spans(s, expand=False), iter_events(p)) for p, s in zip(args.merge_nodes, args.spans)))
        print(format_merged_markdown(res) if args.format == "markdown" else json.dumps(res, indent=2))
        return 0
    if not args.cplog:
        raise ValueError("provide a .cplog, or --merge-nodes PREFILL DECODE")
    procs = read_summary(args.cplog).get("procs")
    spans = load_spans(args.spans[0], expand=False) if args.spans else None
    res = analyze_request_trace(
        iter_events(args.cplog), request_id=args.request, spans=spans, top_k=args.top, procs=procs
    )
    print(format_serving_markdown(res) if args.format == "markdown" else json.dumps(res, indent=2))
    return 0


def cmd_kernels(args) -> int:
    from ..analysis.attribution import attach_sources, triton_cache_sources

    key = os.environ.get("CUPROOF_BUNDLE_KEY")
    blobs = [bundle_binary(p, key) if p.endswith(".cprepro") else Path(p).read_bytes() for p in args.binary]
    triton = triton_cache_sources(args.triton_cache) if args.triton_cache else None
    print(json.dumps(attach_sources(read_summary(args.cplog), blobs, triton)["kernels"], indent=2))
    return 0
