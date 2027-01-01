import argparse
import subprocess
import sys

from .common import EXIT_INCONCLUSIVE
from .compare import cmd_baseline, cmd_diff, cmd_nan_trace, cmd_provenance
from .gpu import cmd_autotune, cmd_calibrate, cmd_canary, cmd_fp32_check, cmd_mcp, cmd_replay, cmd_sdc
from .inspect import cmd_explain, cmd_export, cmd_kernels, cmd_merge, cmd_serving, cmd_straggler, cmd_verify
from .run import cmd_agent, cmd_run, cmd_ui, cmd_webhook


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cuproof")
    sub = p.add_subparsers(dest="sub", required=True)

    r = sub.add_parser("run")
    ag = sub.add_parser("agent")
    for q in (r, ag):
        q.add_argument("--mode", choices=["flight-recorder", "record"], default="flight-recorder")
        q.add_argument("--out", default="trace.cplog")
        q.add_argument("--rules", default=None)
        q.add_argument("--baseline", default=None)
        q.add_argument("--report", default=None)
        q.add_argument("--capture-kernel", default=None)
        q.add_argument("--capture-out", default=None)
        q.add_argument("--max-snapshot-mb", type=int, default=256)
        q.add_argument("--redact-tensors", action="store_true")
        q.add_argument("--capacity", type=int, default=1 << 16)
        q.add_argument("--warmup", type=int, default=20)
        q.add_argument("--window", type=int, default=4096)
        q.add_argument("--rule-timeout-ms", type=int, default=5000)
        q.add_argument("--flush-timeout-s", type=float, default=60.0)
        q.add_argument("--stop-timeout-s", type=float, default=20.0)
        q.add_argument("--sample", type=int, default=100)
        q.add_argument("--multi-process", action="store_true")
        q.add_argument("--serving-out", default=None)
        q.add_argument("--canary-idle-s", type=float, default=0.0)
        q.add_argument("--snapshot-interval-s", type=float, default=0.0)
        q.add_argument("--alert-jsonl", default=None)
        q.add_argument("--alert-webhook", default=None)
    ag.set_defaults(pm_sampling=False)
    ag.add_argument("--listen", default="0.0.0.0")
    ag.add_argument("--port", type=int, default=9464)
    wh = sub.add_parser("webhook")
    wh.add_argument("--image", required=True)
    wh.add_argument("--cert", required=True)
    wh.add_argument("--key", required=True)
    wh.add_argument("--port", type=int, default=8443)
    r.add_argument("--max-overhead-pct", type=float, default=0.0)
    r.add_argument("--host-stacks", choices=["auto", "ebpf", "perf", "poll", "off"], default="auto")
    r.add_argument("--parallelism", action="store_true")
    r.add_argument("--pm-sampling", action="store_true")
    r.add_argument("--pm-sampling-hz", type=int, default=2000)
    r.add_argument("--nan-probe-every", type=int, default=0)
    r.add_argument("cmd", nargs=argparse.REMAINDER)

    d = sub.add_parser("diff")
    d.add_argument("pos_base", nargs="?")
    d.add_argument("pos_cand", nargs="?")
    d.add_argument("--base", nargs="+", default=None)
    d.add_argument("--cand", nargs="+", default=None)
    d.add_argument("--ranks", nargs="+", default=None)
    d.add_argument("--min-delta", type=float, default=10.0)
    d.add_argument("--ci-gate", action="store_true")
    d.add_argument("--ignore-clock-drift", action="store_true")
    d.add_argument("--allow-overflow", action="store_true")
    d.add_argument("--format", choices=["json", "markdown"], default="json")

    b = sub.add_parser("baseline")
    b.add_argument("action", choices=["promote"])
    b.add_argument("cplog")
    b.add_argument("--out", required=True)

    e = sub.add_parser("export")
    e.add_argument("cplog")
    e.add_argument("--perfetto", default=None)
    e.add_argument("--parquet", default=None)
    e.add_argument("--prometheus", default=None)
    e.add_argument("--prometheus-port", type=int, default=0)

    cn = sub.add_parser("canary")
    cn.add_argument("--every-s", type=float, default=0.0)
    cn.add_argument("--rounds", type=int, default=1)
    cn.add_argument("--webhook", default=None)
    cn.add_argument("--taint-file", default=None)
    cn.add_argument("--simulate-fault", choices=["fp16", "bf16", "fp8_e4m3", "vector"], default=None)

    cal = sub.add_parser("calibrate")
    cal.add_argument("--out", default=None)
    cal.add_argument("--min-gap", type=float, default=5.0)
    cal.add_argument("--repeats", type=int, default=15)
    cal.add_argument("--fleet", nargs="+", default=None)
    cal.add_argument("--fail-on-outlier", action="store_true")

    rep = sub.add_parser("replay")
    rep.add_argument("bundle")
    rep.add_argument("--trials", type=int, default=20)
    rep.add_argument("--dtype", default="bytes")
    rep.add_argument("--override-block", default=None)
    rep.add_argument("--override-grid", default=None)
    rep.add_argument("--override-smem", type=int, default=None)
    rep.add_argument("--atol", type=float, default=None)
    rep.add_argument("--from-ptx", action="store_true")
    rep.add_argument("--compare-gpus", action="store_true")
    rep.add_argument("--devices", default="0")

    at = sub.add_parser("autotune")
    at.add_argument("bundle")
    at.add_argument("--dtype", default="bytes")
    at.add_argument("--atol", type=float, default=None)
    at.add_argument("--top", type=int, default=5)
    at.add_argument("--trials", type=int, default=20)
    at.add_argument("--triton", metavar="FILE.py:KERNEL", default=None)
    at.add_argument("--triton-spec", metavar="JSON", default=None)
    at.add_argument("--json", action="store_true")

    ex = sub.add_parser("explain")
    ex.add_argument("cplog")
    ex.add_argument("--baseline", default=None)
    ex.add_argument("--analyzers", nargs="+", default=None)
    ex.add_argument("--bundle", default=None)
    ex.add_argument("--replay-cmd", default=None)
    ex.add_argument("--hardware-counters", action="store_true")

    pr = sub.add_parser("provenance")
    pr.add_argument("base")
    pr.add_argument("cand")
    pr.add_argument("--kind", choices=["triton", "xla"], default="triton")

    nt = sub.add_parser("nan-trace")
    nt.add_argument("events")
    nt.add_argument("--target-event", type=int, required=True)

    sd = sub.add_parser("sdc")
    sd.add_argument("bundle")
    sd.add_argument("--repeats", type=int, default=5)

    fp = sub.add_parser("fp32-check")
    fp.add_argument("low_bundle")
    fp.add_argument("fp32_bundle")
    fp.add_argument("--dtype", default="fp8")

    st = sub.add_parser("straggler")
    st.add_argument("ranks", nargs="+")
    st.add_argument("--min-gap-ms", type=float, default=1.0)
    st.add_argument("--fail-on-straggler", action="store_true")
    st.add_argument("--ranks-per-node", type=int, default=1)
    st.add_argument("--top", type=int, default=50)

    mg = sub.add_parser("merge")
    mg.add_argument("cplogs", nargs="+")
    mg.add_argument("--out", required=True)

    vf = sub.add_parser("verify")
    vf.add_argument("cplog")
    vf.add_argument("--key", default=None, help="public key the log must be signed with")

    sv = sub.add_parser("serving")
    sv.add_argument("cplog", nargs="?")
    sv.add_argument("--spans", nargs="+", default=None)
    sv.add_argument("--merge-nodes", nargs=2, metavar=("PREFILL", "DECODE"), default=None)
    sv.add_argument("--request", default=None)
    sv.add_argument("--top", type=int, default=5)
    sv.add_argument("--format", choices=["json", "markdown"], default="json")

    kn = sub.add_parser("kernels")
    kn.add_argument("cplog")
    kn.add_argument("--binary", nargs="+", default=[])
    kn.add_argument("--triton-cache", default=None)

    mc = sub.add_parser("mcp")
    mc.add_argument("--store", default=None)

    ui = sub.add_parser("ui")
    ui.add_argument("--store", action="append", default=None)
    ui.add_argument("--remote", action="append", default=None)
    ui.add_argument("--shm", action="append", default=None)
    ui.add_argument("--host", default="127.0.0.1")
    ui.add_argument("--port", type=int, default=3000)
    ui.add_argument("--token", default="")
    return p


_HANDLERS = {
    "run": cmd_run,
    "agent": cmd_agent,
    "webhook": cmd_webhook,
    "diff": cmd_diff,
    "baseline": cmd_baseline,
    "export": cmd_export,
    "canary": cmd_canary,
    "calibrate": cmd_calibrate,
    "replay": cmd_replay,
    "autotune": cmd_autotune,
    "explain": cmd_explain,
    "provenance": cmd_provenance,
    "nan-trace": cmd_nan_trace,
    "sdc": cmd_sdc,
    "fp32-check": cmd_fp32_check,
    "straggler": cmd_straggler,
    "merge": cmd_merge,
    "verify": cmd_verify,
    "serving": cmd_serving,
    "kernels": cmd_kernels,
    "mcp": cmd_mcp,
    "ui": cmd_ui,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _HANDLERS[args.sub](args)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_INCONCLUSIVE
