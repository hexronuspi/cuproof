import json
import os
from pathlib import Path
import sys

from .common import EXIT_INCONCLUSIVE


def cmd_canary(args) -> int:
    from ..gpu.canary import serve_canary

    return serve_canary(args.every_s, args.webhook, args.taint_file, args.rounds, args.simulate_fault)


def cmd_calibrate(args) -> int:
    from ..gpu.calibrate import run_calibrate
    from ..distributed import calibrate_fleet

    if args.fleet:
        node_reports = [json.loads(Path(p).read_text()) for p in args.fleet]
        rep = calibrate_fleet(node_reports, min_gap_pct=args.min_gap)
        print(json.dumps(rep, indent=2))
        return 1 if (args.fail_on_outlier and rep["status"] == "FAIL") else 0
    rep = run_calibrate(out_path=args.out, min_gap_pct=args.min_gap, repeats=args.repeats)
    print(json.dumps(rep, indent=2))
    has_outlier = bool(rep.get("slow_gpus")) or any(g.get("slow_sms") for g in rep.get("gpus", []))
    return 1 if (args.fail_on_outlier and has_outlier) else 0


def cmd_replay(args) -> int:
    from ..gpu.verify import interleaved_replay_pair, run_replay, verify_replay

    if args.atol is not None and args.dtype == "bytes":
        print("error: --atol needs --dtype (e.g. fp32, bf16); the default compares exact bytes", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    try:
        if args.compare_gpus:
            from ..gpu.compare_gpus import compare_gpus

            rows = compare_gpus(args.bundle, [int(d) for d in args.devices.split(",")], args.trials, args.dtype)
            print(json.dumps(rows, indent=2))
            return 0 if all("error" not in r for r in rows["devices"]) else 1
        if args.override_block or args.override_grid or args.override_smem is not None:
            base, cand = interleaved_replay_pair(
                args.bundle,
                trials=args.trials,
                dtype=args.dtype,
                override_block=args.override_block,
                override_grid=args.override_grid,
                override_smem=args.override_smem,
            )
            ver = verify_replay(base, cand, atol=1e-4 if args.atol is None else args.atol)
            print(json.dumps({"base": base, "candidate": cand, "verify": ver.__dict__}, indent=2))
            return 0 if ver.status == "CONFIRMED" else 1
        base = run_replay(args.bundle, trials=args.trials, dtype=args.dtype, from_ptx=args.from_ptx)
        print(json.dumps(base, indent=2))
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCONCLUSIVE


def cmd_autotune(args) -> int:
    from ..gpu.autotune import autotune, format_report, load_spec

    if args.atol is not None and args.dtype == "bytes":
        print("error: --atol needs --dtype (e.g. fp32, bf16); the default compares exact bytes", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    if bool(args.triton) != bool(args.triton_spec):
        print("error: --triton and --triton-spec must be provided together", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    try:
        spec = load_spec(args.triton_spec) if args.triton else None
        res = autotune(args.bundle, args.dtype, 1e-4 if args.atol is None else args.atol, args.top, args.trials, args.triton, spec)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    print(json.dumps(res, indent=2) if args.json else format_report(res))
    return 0 if any(r["verify"]["status"] == "CONFIRMED" for r in res["ranking"]) else 1


def cmd_sdc(args) -> int:
    from ..gpu.numerical import sdc_check

    res = sdc_check(args.bundle, repeats=args.repeats)
    print(json.dumps(res.__dict__, indent=2))
    return 0 if res.status == "CLEAN" else 1


def cmd_fp32_check(args) -> int:
    from ..gpu.verify import run_replay

    lo = run_replay(args.low_bundle, trials=2, dtype=args.dtype)
    hi = run_replay(args.fp32_bundle, trials=2, dtype="fp32")
    confirmed = bool(lo.get("has_nan")) and not bool(hi.get("has_nan"))
    status = "CONFIRMED" if confirmed else ("ALGORITHMIC_NAN" if lo.get("has_nan") else "NOT_REPRODUCED")
    print(json.dumps({"status": status, "low_prec_has_nan": lo.get("has_nan"), "fp32_has_nan": hi.get("has_nan")}, indent=2))
    return 0 if status == "CONFIRMED" else 1


def cmd_mcp(args) -> int:
    from ..integrations.mcp_server import serve_stdio

    if args.store:
        os.environ["CUPROOF_STORE"] = args.store
    serve_stdio()
    return 0
