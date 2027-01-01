import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time

from ..core.compiler import compile_trigger
from ..analysis.host_sampler import HostSampler, pick_tier
from ..core.native import find_lib, lib, read_summary
from ..analysis.pm_counters import read_counters
from ..worker import load_rules_module
from .common import EXIT_INCONCLUSIVE, _spawn_worker


def cmd_run(args) -> int:
    if args.sample < 1 or args.sample > 100:
        print("error: --sample must be between 1 and 100", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    if args.rules and args.sample < 100:
        print("error: --sample < 100 cannot be combined with --rules (rules require full recording)", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    if args.max_overhead_pct < 0 or (args.max_overhead_pct and (args.rules or args.sample < 100)):
        print("error: --max-overhead-pct must be positive and cannot be combined with --rules or --sample", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    if args.pm_sampling:
        if not 1000 <= args.pm_sampling_hz <= 5000:
            print("error: --pm-sampling-hz must be between 1000 and 5000", file=sys.stderr)
            return EXIT_INCONCLUSIVE
        args.mode = "record"
    if bool(args.capture_kernel) != bool(args.capture_out):
        print("error: --capture-kernel and --capture-out must be provided together", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        print("error: missing command to run (use: cuproof run [opts] -- <cmd>)", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    if args.capture_out and Path(args.capture_out).is_dir():
        print(f"error: --capture-out {args.capture_out} is a directory", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    if args.serving_out:
        so_chk = Path(args.serving_out).resolve()
        if so_chk.is_dir():
            print(f"error: --serving-out {args.serving_out} is a directory", file=sys.stderr)
            return EXIT_INCONCLUSIVE
        if not so_chk.parent.is_dir() or not os.access(str(so_chk.parent), os.W_OK):
            print(f"error: --serving-out directory is missing or not writable: {so_chk.parent}", file=sys.stderr)
            return EXIT_INCONCLUSIVE
    if args.rules:
        try:
            loaded = load_rules_module(args.rules)
            if len(loaded) > 64:
                print(f"error: too many rules ({len(loaded)} > 64 max)", file=sys.stderr)
                return EXIT_INCONCLUSIVE
            for r in loaded:
                compile_trigger(r.rule_id, r.when)
        except Exception as exc:
            print(f"error: invalid rules {args.rules}: {exc}", file=sys.stderr)
            return EXIT_INCONCLUSIVE

    c = lib()
    shm = f"/cuproof-{os.getpid()}"
    mode_id = 1 if args.mode == "record" else 0
    handle = c.cuproof_ring_create(shm.encode(), args.capacity, mode_id)
    if not handle:
        detail = "check /dev/shm free space (need ~40 MiB per ring)"
        if args.capacity < 64 or (args.capacity & (args.capacity - 1)) != 0:
            detail = "capacity must be power of 2 >= 64"
        elif Path("/dev/shm").is_dir():
            try:
                st = os.statvfs("/dev/shm")
                avail_mb = (st.f_bavail * st.f_frsize) >> 20
                detail = f"/dev/shm has {avail_mb} MiB free (need ~40 MiB per ring)"
            except OSError:
                pass
        print(f"error: failed to create shm {shm} ({detail})", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    c.cuproof_ring_close(handle)

    tmp_report = None
    report_path = args.report
    raw_cap = None
    wp = None
    wp_start = 0.0
    worker_crashed = False
    interrupted = False
    retcode = 0
    proc = None
    terminated = False
    sampler = None
    prev_term = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_sig, _frame):
        nonlocal terminated
        terminated = True
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        if not report_path:
            fd, tmp_report = tempfile.mkstemp(prefix="cuproof_status_", suffix=".json")
            os.close(fd)
            report_path = tmp_report

        if args.capture_kernel and args.capture_out:
            raw_dir = Path(args.capture_out).parent
            shm_p = Path("/dev/shm")
            if shm_p.is_dir():
                try:
                    st = os.statvfs(str(shm_p))
                    if st.f_bavail * st.f_frsize >= (args.max_snapshot_mb << 20) + (16 << 20):
                        raw_dir = shm_p
                except OSError:
                    pass
            raw_cap = str(raw_dir / f"cuproof_raw_{os.getpid()}.rawcap")
        os.environ.pop("CUPROOF_RAW_KEY", None)
        if os.environ.get("CUPROOF_BUNDLE_KEY"):
            os.environ["CUPROOF_RAW_KEY"] = secrets.token_hex(32)
        ctx = mp.get_context("spawn")
        ready_ev = ctx.Event()
        wp_start = time.monotonic()
        wp = _spawn_worker(ctx, args, shm, report_path, raw_cap=raw_cap, ready_ev=ready_ev)

        env = os.environ.copy()
        env["CUDA_INJECTION64_PATH"] = str(find_lib("libcuproof_inject.so"))
        env["CUPROOF_SHM"] = shm
        env["CUPROOF_SAMPLE_PCT"] = str(args.sample)
        host_tier = pick_tier(args.host_stacks)
        if host_tier in ("perf", "ebpf"):
            env.setdefault("PYTHONPERFSUPPORT", "1")
        if args.max_overhead_pct:
            from ..gpu.calibrate import cupti_launch_cost_ns

            env["CUPROOF_MAX_OVERHEAD_PCT"] = str(args.max_overhead_pct)
            env["CUPROOF_CUPTI_NS"] = f"{cupti_launch_cost_ns():.1f}"
        if args.multi_process:
            env["CUPROOF_MULTI_PROC"] = "1"
        if args.serving_out:
            so = Path(args.serving_out).resolve()
            pid_pat = re.compile(rf"^{re.escape(so.stem)}\.p[0-9]+{re.escape(so.suffix)}(\.spans\.jsonl(\.old)?)?$")
            if so.parent.is_dir():
                for old in so.parent.iterdir():
                    if pid_pat.match(old.name):
                        old.unlink(missing_ok=True)
            env["CUPROOF_SERVING_OUT"] = str(so)
        if args.parallelism:
            env["CUPROOF_PARALLELISM"] = "1"
        if args.pm_sampling:
            env["CUPROOF_PM_SAMPLING_HZ"] = str(args.pm_sampling_hz)
        if args.nan_probe_every:
            env["CUPROOF_NAN_PROBE_EVERY"] = str(args.nan_probe_every)
            env["CUPROOF_NAN_OUT"] = f"{args.out}.nan"
        if args.serving_out or args.parallelism or args.nan_probe_every:
            pkg_root = Path(__file__).resolve().parents[1]
            hook_dir = str(pkg_root / "autohook")
            py_root = str(pkg_root.parent)
            prev_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = os.pathsep.join(x for x in (hook_dir, py_root, prev_pp) if x)
        if args.rules or raw_cap:
            env["CUPROOF_ENABLE_TRACKING"] = "1"
        if raw_cap:
            env["CUPROOF_CAPTURE_KERNEL"] = args.capture_kernel
            env["CUPROOF_CAPTURE_RAW"] = raw_cap
            env["CUPROOF_CAPTURE_MAX_MB"] = str(args.max_snapshot_mb)
        if args.capture_out:
            Path(args.capture_out).unlink(missing_ok=True)
        Path(f"{args.out}.counters.json").unlink(missing_ok=True)
        try:
            proc = subprocess.Popen(cmd, env=env)
        except OSError as exc:
            print(f"error: failed to start command {cmd[0]!r}: {exc}", file=sys.stderr)
            retcode = EXIT_INCONCLUSIVE
            proc = None
        if proc is not None and host_tier != "off":
            sampler = HostSampler(proc.pid, shm, host_tier).start()
        while proc is not None and proc.poll() is None:
            if not wp.is_alive() and wp.exitcode != 0:
                worker_crashed = True
                ready_ev = ctx.Event()
                wp_start = time.monotonic()
                wp = _spawn_worker(ctx, args, shm, report_path, restarted=True, raw_cap=raw_cap, ready_ev=ready_ev)
            try:
                proc.wait(timeout=0.05)
            except subprocess.TimeoutExpired:
                pass
        if proc is not None:
            retcode = proc.returncode
    except KeyboardInterrupt:
        interrupted = True
        if proc is not None:
            if terminated and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=args.stop_timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        retcode = 143 if terminated else 130
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        if sampler is not None:
            sampler.save(f"{args.out}.host_samples.json")
        if wp is not None:
            if wp.is_alive():
                ready_ev.wait(timeout=max(0.0, 2.0 - (time.monotonic() - wp_start)))
            if wp.is_alive():
                os.kill(wp.pid, signal.SIGTERM)
                wp.join(timeout=args.flush_timeout_s)
            if wp.is_alive():
                os.kill(wp.pid, signal.SIGKILL)
                wp.join()
        c.cuproof_ring_unlink(shm.encode())
        if wp is None and tmp_report and Path(tmp_report).exists():
            Path(tmp_report).unlink()

    if wp is None:
        return retcode or EXIT_INCONCLUSIVE
    try:
        if worker_crashed or wp.exitcode != 0 or not Path(report_path).exists():
            print(f"error: cuproof-worker failed (exit={wp.exitcode})", file=sys.stderr)
            return EXIT_INCONCLUSIVE
        rep = json.loads(Path(report_path).read_text())
        for item in rep["reports"]:
            if isinstance(item, dict) and "oom_report" in item:
                print(f"GPU out of memory ({item['cause']}) at {item['layer'] or 'unknown layer'}: see {item['oom_report']}", file=sys.stderr)
    finally:
        if tmp_report and Path(tmp_report).exists():
            Path(tmp_report).unlink()

    if rep.get("capture_error"):
        if raw_cap:
            Path(raw_cap).unlink(missing_ok=True)
        print(f"error: {rep['capture_error']}", file=sys.stderr)
        return EXIT_INCONCLUSIVE

    if raw_cap:
        try:
            if Path(raw_cap).exists():
                bkey = os.environ.get("CUPROOF_BUNDLE_KEY", "")
                rc_pkg = c.cuproof_package_raw_capture(
                    raw_cap.encode(),
                    args.capture_out.encode(),
                    bkey.encode() if bkey else None,
                    1 if args.redact_tensors else 0,
                )
                if rc_pkg != 0:
                    print("error: failed packaging captured .cprepro bundle", file=sys.stderr)
                    return EXIT_INCONCLUSIVE
            elif not Path(args.capture_out).exists():
                cap_st = 0
                if Path(args.out).exists():
                    try:
                        cap_st = read_summary(args.out).get("capture_status", 0)
                    except Exception:
                        pass
                if cap_st == 5:
                    print(
                        f"warning: capture skipped — kernel buffers exceeded --max-snapshot-mb {args.max_snapshot_mb}",
                        file=sys.stderr,
                    )
                elif cap_st == 7:
                    print(
                        f"warning: capture skipped — {args.capture_kernel!r} uses extra-buffer launch parameters (e.g. cuBLASLt/nvjet) not yet supported",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"warning: no matching kernel captured for --capture-kernel {args.capture_kernel!r}",
                        file=sys.stderr,
                    )
        finally:
            Path(raw_cap).unlink(missing_ok=True)

    summary = {}
    if Path(args.out).exists():
        try:
            summary = read_summary(args.out)
        except Exception:
            return EXIT_INCONCLUSIVE

    if summary.get("unclean_exit", 0) > 0:
        print("warning: profiled process exited without clean shutdown; the last kernels may be missing", file=sys.stderr)
    elif summary.get("cupti_missing_buffers", 0) > 0:
        print(
            f"warning: {summary['cupti_missing_buffers']} CUPTI buffer(s) missing (another CUPTI profiler may be active); trace is incomplete",
            file=sys.stderr,
        )
    if args.pm_sampling and (pm := read_counters(args.out)):
        for err in pm["errors"] or ([] if pm["samples"] else ["PM sampling: the run ended before any sample was taken"]):
            print(f"warning: {err}", file=sys.stderr)
    if summary.get("hist_overflow_count", 0) > 0:
        print(
            f"warning: {summary['hist_overflow_count']} kernel(s) exceeded the 4,096 histogram limit and have no per-kernel stats",
            file=sys.stderr,
        )
    if summary.get("name_overflow_count", 0) > 0:
        print(
            f"warning: {summary['name_overflow_count']} kernel name(s) exceeded the 8 MiB name table and have no per-kernel stats",
            file=sys.stderr,
        )
    bundles = [] if args.redact_tensors else [args.capture_out, *rep.get("captured_bundles", [])]
    for bundle in dict.fromkeys(b for b in bundles if b and Path(b).exists()):
        from ..gpu.verify import run_replay

        try:
            chk = run_replay(bundle, trials=1, warmup=0, l2_flush=False, timeout_s=10.0)
            if chk.get("has_ref") and not chk.get("bitwise_match", False):
                print(
                    f"warning: captured bundle {bundle} did not match reference output on replay (kernel may use __device__ globals or untracked memory)",
                    file=sys.stderr,
                )
        except Exception as exc:
            print(f"warning: captured bundle {bundle} failed replay self-check: {exc}", file=sys.stderr)
    if args.sample < 100 and not summary.get("kernels"):
        print(f"warning: sampled run (--sample {args.sample}) recorded 0 kernels", file=sys.stderr)

    stolen_bufs = summary.get("cupti_missing_buffers", 0) > 2 * summary.get("unclean_exit", 0)
    if args.rules and (
        summary.get("cupti_status", 0) != 1
        or summary.get("dropped_events", 0) > 0
        or summary.get("cupti_dropped", 0) > 0
        or stolen_bufs
        or summary.get("multi_process_skipped", 0) > 0
    ):
        return EXIT_INCONCLUSIVE

    if rep.get("rule_errors") or rep.get("dropped_triggers", 0) > 0 or summary.get("dropped_triggers", 0) > 0:
        return EXIT_INCONCLUSIVE
    if rep.get("ci_failed"):
        return 1
    return (143 if terminated else 130) if interrupted else retcode


def cmd_agent(args) -> int:
    from ..integrations.metrics import render_prometheus, serve_metrics

    c, shm = lib(), os.environ.get("CUPROOF_SHM", "/cuproof-agent")
    c.cuproof_ring_unlink(shm.encode())
    handle = c.cuproof_ring_create(shm.encode(), args.capacity, 1 if args.mode == "record" else 0)
    if not handle:
        print(f"error: failed to create shm {shm}; the shared /dev/shm volume needs about 40 MiB", file=sys.stderr)
        return EXIT_INCONCLUSIVE
    c.cuproof_ring_close(handle)
    Path(args.out).unlink(missing_ok=True)
    args.multi_process, args.snapshot_interval_s = True, args.snapshot_interval_s or 5.0
    ctx = mp.get_context("spawn")
    wp = _spawn_worker(ctx, args, shm, args.report or f"{args.out}.report.json")

    def _stop(_sig, _frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _stop)

    def _metrics():
        if not wp.is_alive():
            raise RuntimeError("worker exited")
        return render_prometheus(read_summary(args.out) if Path(args.out).exists() else {})

    try:
        serve_metrics(_metrics, args.listen, args.port)
    finally:
        wp.terminate()
        wp.join(args.flush_timeout_s)
        c.cuproof_ring_unlink(shm.encode())
    return wp.exitcode or 0


def cmd_webhook(args) -> int:
    from ..integrations.webhook import serve_webhook

    serve_webhook(args.image, args.cert, args.key, args.port)
    return 0


def cmd_ui(args) -> int:
    from ..ui import serve_ui

    serve_ui(
        stores=args.store,
        remotes=args.remote,
        shm_names=args.shm,
        host=args.host,
        port=args.port,
        token=args.token,
    )
    return 0
