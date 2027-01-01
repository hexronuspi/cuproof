import json
from pathlib import Path
import sys

from ..core.native import display_name, read_summary
from .common import EXIT_INCONCLUSIVE, _by_rank


def cmd_diff(args) -> int:
    from ..analysis.baseline import load_baseline
    from ..analysis.diff import diff_groups
    from ..distributed import diff_ranks

    if args.ranks:
        try:
            rank_map = {rk: s for rk, (_, s) in _by_rank(args.ranks).items()}
        except Exception as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INCONCLUSIVE
        out = diff_ranks(rank_map, min_gap_pct=args.min_delta)
        print(json.dumps(out, indent=2))
        return out["exit_code"] if args.ci_gate else 0
    base_paths = args.base if args.base else ([args.pos_base] if args.pos_base else [])
    cand_paths = args.cand if args.cand else ([args.pos_cand] if args.pos_cand else [])
    if not base_paths or not cand_paths:
        print("error: provide BASE CAND or --base ... --cand ...", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    try:
        bases = [load_baseline(p) for p in base_paths]
        cands = [read_summary(p) for p in cand_paths]
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    res = diff_groups(
        bases,
        cands,
        min_delta_pct=args.min_delta,
        ignore_clock_drift=args.ignore_clock_drift,
        allow_overflow=args.allow_overflow,
    )
    if args.format == "markdown":
        lines = [f"## cuproof Regression Gate: **{res.status}**", ""]
        if res.reasons:
            lines.append("Reasons: " + ", ".join(res.reasons))
        if res.warnings:
            lines.append("Warnings: " + ", ".join(res.warnings))
        if res.regressions:
            lines.append("| Kernel | Base p50 (ns) | Cand p50 (ns) | Delta | p-value |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for row in res.regressions:
                lines.append(
                    f"| `{display_name(row['kernel'])}` | {row['base_p50_ns']} | {row['cand_p50_ns']} | "
                    f"+{row['delta_pct']}% | {row['p_value']} |"
                )
        elif not res.reasons:
            lines.append("No kernel regressions detected.")
        print("\n".join(lines))
    else:
        print(json.dumps(res.__dict__, indent=2))
    return res.exit_code if args.ci_gate else 0


def cmd_baseline(args) -> int:
    from ..analysis.baseline import promote_baseline

    if args.action == "promote":
        promote_baseline(args.cplog, args.out)
        print(f"promoted {args.cplog} -> {args.out}")
        return 0
    return 1


def cmd_provenance(args) -> int:
    from ..analysis.provenance import diff_provenance, parse_triton_meta, parse_xla_hlo

    b_text = Path(args.base).read_text()
    c_text = Path(args.cand).read_text()
    if args.kind == "xla":
        b_meta = {"compiler": "xla", "fusions": parse_xla_hlo(b_text)}
        c_meta = {"compiler": "xla", "fusions": parse_xla_hlo(c_text)}
    else:
        b_meta = parse_triton_meta(json.loads(b_text))
        c_meta = parse_triton_meta(json.loads(c_text))
    node = diff_provenance(b_meta, c_meta)
    print(json.dumps(node.__dict__ if node else {"changes": {}}, indent=2))
    return 0


def cmd_nan_trace(args) -> int:
    from ..gpu.numerical import trace_backward_taint

    raw = Path(args.events).read_text().strip()
    events = json.loads(raw) if raw.startswith("[") else [json.loads(line) for line in raw.splitlines() if line.strip()]
    res = trace_backward_taint(events, args.target_event)
    print(json.dumps(res or {}, indent=2))
    return 0 if res else 1
