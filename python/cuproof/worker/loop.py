from collections import deque
import ctypes
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time

from .. import TriggerEvent
from ..gpu.canary import IdleCanary, alert
from ..core.compiler import compile_trigger
from ..core.native import TriggerToken, lib, merge_cplogs
from ..analysis.pm_counters import write_counters
from ..memory.vram import VramTracker, write_report
from .alerts import _send_webhook
from .rules import RuleRunner, load_rules_module

OOM_RULE_ID = 0xFFFFFFFE
_CAP_STATUS = {
    2: "CAPTURED",
    3: "TIMEOUT",
    4: "NOT_REPRODUCED",
    5: "TOO_LARGE",
    7: "UNSUPPORTED_LAUNCH",
}


def run_worker(
    shm_name: str,
    mode: str,
    out_cplog: str,
    rules_path: str | None = None,
    warmup_steps: int = 20,
    rule_timeout_ms: int = 5000,
    flight_window: int = 4096,
    report_path: str | None = None,
    restarted: bool = False,
    baseline_path: str | None = None,
    capture_raw: str | None = None,
    capture_out: str | None = None,
    redact_tensors: bool = False,
    multi_process: bool = False,
    snapshot_interval_s: float = 0.0,
    alert_jsonl: str | None = None,
    alert_webhook: str | None = None,
    ready_ev=None,
    canary_idle_s: float = 0.0,
    pm_sampling: bool = False,
) -> dict:
    stop_requested = False

    def _on_term(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, _on_term)

    c = lib()
    handle = c.cuproof_ring_open(shm_name.encode())
    if not handle:
        if ready_ev is not None:
            ready_ev.set()
        raise RuntimeError(f"worker failed to open shm {shm_name}")
    if ready_ev is not None:
        ready_ev.set()

    baseline_data = {}
    if baseline_path:
        from ..analysis.baseline import load_baseline

        baseline_data = load_baseline(baseline_path)

    _cached_sum: dict = {}
    _cached_sum_ts = 0.0

    def _live_summary() -> dict:
        nonlocal _cached_sum, _cached_sum_ts
        now = time.monotonic()
        if _cached_sum and (now - _cached_sum_ts) < 0.05:
            return _cached_sum
        ptr = c.cuproof_ring_live_summary_json(handle)
        if not ptr:
            return {}
        try:
            _cached_sum = json.loads(ctypes.string_at(ptr).decode())
            _cached_sum_ts = now
            return _cached_sum
        finally:
            c.cuproof_free_str(ptr)

    reports, rule_errors, webhook_errors = [], [], []
    webhook_lock = threading.Lock()
    webhook_sem = threading.Semaphore(8)
    ci_failed = False
    runner = None
    child_rings: dict[str, int] = {}
    vram: dict[int, VramTracker] = {}
    canary = IdleCanary(c, every_s=canary_idle_s) if canary_idle_s > 0 else None
    compiled_preds: list = []
    sent_reports = 0
    sent_errors = 0
    alert_fh = open(alert_jsonl, "a", encoding="utf-8") if alert_jsonl else None

    def _emit_alerts():
        nonlocal sent_reports, sent_errors
        new_items = []
        while sent_reports < len(reports):
            new_items.append({"ts": time.time(), "kind": "report", "data": reports[sent_reports]})
            sent_reports += 1
        while sent_errors < len(rule_errors):
            new_items.append({"ts": time.time(), "kind": "rule_error", "data": rule_errors[sent_errors]})
            sent_errors += 1
        if not new_items:
            return
        for item in new_items:
            line = json.dumps(item)
            if alert_fh is not None:
                alert_fh.write(line + "\n")
            if alert_webhook and webhook_sem.acquire(blocking=False):
                def _deliver(data: bytes = line.encode()):
                    try:
                        _send_webhook(alert_webhook, data, webhook_errors, webhook_lock)
                    finally:
                        webhook_sem.release()

                threading.Thread(target=_deliver, daemon=True).start()
        if alert_fh is not None:
            alert_fh.flush()

    def _poll_vram():
        for i, h in enumerate((handle, *child_rings.values())):
            tracker = vram.get(h) or vram.setdefault(h, VramTracker(c, h, restarted))
            seen = tracker.oom_count
            if tracker.poll():
                path = write_report(tracker.report, out_cplog + (f".p{i}" if i else ""))
                if tracker.oom_count > seen:
                    reports.append({"oom_report": path, **{k: tracker.report[k] for k in ("cause", "requested_bytes", "layer", "step")}})
                    _emit_alerts()

    def _discover_children():
        if not multi_process:
            return
        prefix = f"{shm_name.lstrip('/')}-p"
        try:
            names = os.listdir("/dev/shm")
        except OSError:
            return
        for fname in names:
            if not fname.startswith(prefix):
                continue
            sub = f"/{fname}"
            if sub in child_rings:
                continue
            ch = c.cuproof_ring_open(sub.encode())
            if not ch:
                continue
            if mode == "record":
                c.cuproof_ring_set_spill(ch, f"{out_cplog}.{fname}.spill".encode())
            if compiled_preds:
                for idx, cp in enumerate(compiled_preds):
                    c.cuproof_ring_stage_predicate(
                        ch, idx, cp.rule_id, cp.op, cp.metric, cp.threshold_ns, cp.ratio, cp.name_glob.encode()
                    )
                c.cuproof_ring_publish_predicates(ch, len(compiled_preds), warmup_steps)
            child_rings[sub] = ch

    def _write_atomic_report(res_obj: dict):
        if not report_path:
            return
        tmp_r = f"{report_path}.tmp"
        Path(tmp_r).write_text(json.dumps(res_obj, indent=2) + "\n")
        os.replace(tmp_r, report_path)

    def _write_snapshot():
        tmp_out = f"{out_cplog}.snap.tmp"
        if not child_rings:
            if c.cuproof_ring_snapshot_cplog(handle, tmp_out.encode(), flight_window) == 0:
                os.replace(tmp_out, out_cplog)
        else:
            parts = []
            ok = True
            p0 = f"{out_cplog}.snap.0.tmp"
            if c.cuproof_ring_snapshot_cplog(handle, p0.encode(), flight_window) == 0:
                parts.append(p0)
            else:
                ok = False
            for idx, ch in enumerate(child_rings.values(), 1):
                pi = f"{out_cplog}.snap.{idx}.tmp"
                if c.cuproof_ring_snapshot_cplog(ch, pi.encode(), flight_window) == 0:
                    parts.append(pi)
                else:
                    ok = False
            try:
                if ok and parts:
                    merge_cplogs(parts, tmp_out)
                    os.replace(tmp_out, out_cplog)
                elif not ok:
                    print("warning: periodic snapshot skipped because one or more process rings failed to write", file=sys.stderr)
            finally:
                for p in parts:
                    Path(p).unlink(missing_ok=True)
        _write_atomic_report(
            {
                "reports": reports,
                "rule_errors": rule_errors,
                "ci_failed": ci_failed,
                "dropped_triggers": runner.dropped_triggers if runner else 0,
                "capture_error": capture_error,
                "captured_bundles": captured_bundles,
            }
        )

    try:
        if restarted:
            c.cuproof_ring_mark_restarted(handle)
        if mode == "record":
            if c.cuproof_ring_set_spill(handle, f"{out_cplog}.spill".encode()) != 0:
                raise RuntimeError(f"failed to open spill file for {out_cplog}")

        if rules_path:
            if not restarted:
                compiled_preds = [compile_trigger(r.rule_id, r.when) for r in load_rules_module(rules_path)]
                for idx, cp in enumerate(compiled_preds):
                    c.cuproof_ring_stage_predicate(
                        handle, idx, cp.rule_id, cp.op, cp.metric, cp.threshold_ns, cp.ratio, cp.name_glob.encode()
                    )
                c.cuproof_ring_publish_predicates(handle, len(compiled_preds), warmup_steps)
            runner = RuleRunner(rules_path, rule_timeout_ms / 1000.0)

        tok = TriggerToken()
        tok_ref = ctypes.byref(tok)
        name_buf = ctypes.create_string_buffer(512)
        bkey = os.environ.get("CUPROOF_BUNDLE_KEY", "")
        pkg_threads: list[threading.Thread] = []
        cli_pkg_started = False
        capture_error: str | None = None
        captured_bundles: list[str] = []
        active_cap_req: dict | None = None
        cap_reqs: list[dict] = []
        rearm_reqs: deque[dict] = deque()
        all_handles: list[int] = [handle]

        def _pick_raw_dir(need_bytes: int) -> Path:
            shm_p = Path("/dev/shm")
            if shm_p.is_dir():
                try:
                    st = os.statvfs(str(shm_p))
                    if st.f_bavail * st.f_frsize >= need_bytes + (16 << 20):
                        return shm_p
                except OSError:
                    pass
            return Path(out_cplog).parent

        def _run_pkg(raw_p: str, out_p: str, req: dict | None = None):
            nonlocal capture_error
            try:
                rc = c.cuproof_package_raw_capture(
                    raw_p.encode(),
                    out_p.encode(),
                    bkey.encode() if bkey else None,
                    1 if redact_tensors else 0,
                )
                if rc != 0:
                    capture_error = f"failed packaging .cprepro bundle to {out_p}"
                elif req is not None and runner is not None:
                    min_dur = int(req.get("min_duration_ns", 0))
                    if min_dur > 0 and not redact_tensors:
                        from ..gpu.verify import run_replay

                        try:
                            rep_res = run_replay(out_p, key=bkey or None, trials=1, warmup=0, l2_flush=False)
                        except Exception as exc:
                            Path(out_p).unlink(missing_ok=True)
                            capture_error = f"replay check failed for {out_p}: {exc}"
                            runner.submit_capture_done(
                                req["id"], "NOT_REPRODUCED", None, req["name_glob"], req.get("callback_name")
                            )
                            return
                        if float(rep_res.get("p50_ns", 0.0)) < min_dur:
                            Path(out_p).unlink(missing_ok=True)
                            retries = int(req.get("retries", 0))
                            if not stop_requested and retries < 5:
                                req["retries"] = retries + 1
                                rearm_reqs.append(req)
                            else:
                                runner.submit_capture_done(
                                    req["id"], "NOT_REPRODUCED", None, req["name_glob"], req.get("callback_name")
                                )
                            return
                    captured_bundles.append(out_p)
                    runner.submit_capture_done(
                        req["id"], "CAPTURED", out_p, req["name_glob"], req.get("callback_name")
                    )
            finally:
                Path(raw_p).unlink(missing_ok=True)

        def _package_if_ready():
            nonlocal active_cap_req, cli_pkg_started
            if pkg_threads:
                pkg_threads[:] = [t for t in pkg_threads if t.is_alive()]
            while rearm_reqs:
                cap_reqs.insert(0, rearm_reqs.popleft())
            if active_cap_req is None and (not capture_raw or not capture_out or cli_pkg_started):
                return
            if active_cap_req is not None:
                ready_handles = [h_cur for h_cur in all_handles if c.cuproof_ring_take_capture_ready(h_cur)]
                raw_map = active_cap_req.get("raws") or {}
                chosen_raw = next(
                    (
                        raw_map.get(h_cur, active_cap_req["raw"])
                        for h_cur in ready_handles
                        if Path(raw_map.get(h_cur, active_cap_req["raw"])).exists()
                    ),
                    None,
                )
                if chosen_raw is not None:
                    req = active_cap_req
                    active_cap_req = None
                    for h_cur in ready_handles:
                        rp = raw_map.get(h_cur, req["raw"])
                        if rp != chosen_raw:
                            Path(rp).unlink(missing_ok=True)
                    t = threading.Thread(target=_run_pkg, args=(chosen_raw, req["save"], req), daemon=True)
                    t.start()
                    pkg_threads.append(t)
                else:
                    sts = [(h_cur, c.cuproof_ring_capture_status(h_cur)) for h_cur in all_handles]
                    active_sts = [
                        s for h_cur, s in sts if len(sts) == 1 or c.cuproof_ring_head(h_cur) > 0 or s in (3, 4, 5, 7)
                    ]
                    if active_sts and all(s in (3, 4, 5, 7) for s in active_sts):
                        req = active_cap_req
                        active_cap_req = None
                        if runner is not None:
                            runner.submit_capture_done(
                                req["id"], _CAP_STATUS[active_sts[0]], None, req["name_glob"], req.get("callback_name")
                            )
            if not capture_raw or not capture_out or cli_pkg_started:
                return
            cli_ready = [h_cur for h_cur in all_handles if c.cuproof_ring_take_capture_ready(h_cur)]
            if cli_ready and Path(capture_raw).exists():
                cli_pkg_started = True
                t = threading.Thread(target=_run_pkg, args=(capture_raw, capture_out), daemon=True)
                t.start()
                pkg_threads.append(t)

        last_discover = 0.0
        last_snap = time.monotonic()
        is_record = mode == "record"
        is_flight = mode == "flight-recorder"
        drain_fn = c.cuproof_ring_drain_record
        pop_trig_fn = c.cuproof_ring_pop_trigger
        while True:
            now_m = time.monotonic()
            if multi_process and (now_m - last_discover) >= 0.02:
                prev_n = len(child_rings)
                _discover_children()
                if len(child_rings) != prev_n:
                    all_handles = [handle, *child_rings.values()]
                last_discover = now_m
            _package_if_ready()
            if cap_reqs and active_cap_req is None:
                req = cap_reqs.pop(0)
                save_p = req.get("save") or f"{out_cplog}.{req['id']}.cprepro"
                raw_base = _pick_raw_dir(req["max_bytes"]) / f"cuproof_raw_{os.getpid()}_{req['id']}"
                req["save"] = save_p
                req["raw"] = f"{raw_base}.rawcap"
                req["raws"] = {}
                for idx, h_cur in enumerate(all_handles):
                    hp = f"{raw_base}.rawcap" if len(all_handles) == 1 else f"{raw_base}.h{idx}.rawcap"
                    req["raws"][h_cur] = hp
                    c.cuproof_ring_arm_capture(
                        h_cur,
                        req["name_glob"].encode(),
                        req["timeout_launches"],
                        req["min_duration_ns"],
                        req["max_bytes"],
                        hp.encode(),
                    )
                active_cap_req = req
            drained = 0
            if is_record:
                for h_cur in all_handles:
                    drained += drain_fn(h_cur, 16384)
            popped_trig = 0
            for h_cur in all_handles:
                while pop_trig_fn(h_cur, tok_ref, name_buf, 512):
                    popped_trig += 1
                    if is_flight:
                        c.cuproof_ring_flush_window(h_cur, flight_window)
                    if runner is not None and tok.rule_id != OOM_RULE_ID:
                        runner.submit(
                            TriggerEvent(
                                tok.event_id,
                                tok.rule_id,
                                name_buf.value.decode(errors="replace"),
                                tok.duration_ns,
                                tok.baseline_p50_ns,
                            ),
                            summary=_live_summary(),
                            baseline=baseline_data,
                        )
            _poll_vram()
            if canary is not None and (res := canary.poll(all_handles)):
                reports.append({"canary": res["status"], "gpus": res["gpus"]})
                if res["status"] == "CORRUPT":
                    ci_failed = True
                    alert(res, alert_webhook)
            if runner is not None:
                ci_failed = runner.poll(reports, rule_errors, cap_reqs) or ci_failed
                _emit_alerts()
            if snapshot_interval_s > 0.0 and (now_m - last_snap) >= snapshot_interval_s:
                _write_snapshot()
                last_snap = now_m
            if stop_requested:
                prev_n = len(child_rings)
                _discover_children()
                if len(child_rings) != prev_n:
                    all_handles = [handle, *child_rings.values()]
                _poll_vram()
                _package_if_ready()
                if active_cap_req is not None and runner is not None:
                    runner.submit_capture_done(
                        active_cap_req["id"],
                        "TIMEOUT",
                        None,
                        active_cap_req["name_glob"],
                        active_cap_req.get("callback_name"),
                    )
                    active_cap_req = None
                while cap_reqs and runner is not None:
                    rem = cap_reqs.pop(0)
                    runner.submit_capture_done(
                        rem["id"], "TIMEOUT", None, rem["name_glob"], rem.get("callback_name")
                    )
                if mode == "record":
                    for h_cur in [handle, *child_rings.values()]:
                        while c.cuproof_ring_drain_record(h_cur, 4096) > 0:
                            pass
                break
            if drained == 0 and popped_trig == 0:
                time.sleep(0.002)

        for t in pkg_threads:
            t.join()
        while rearm_reqs and runner is not None:
            rem = rearm_reqs.popleft()
            runner.submit_capture_done(
                rem["id"], "NOT_REPRODUCED", None, rem["name_glob"], rem.get("callback_name")
            )

        if runner is not None:
            has_cb = any(m.get("kind") == "capture_done" for m in runner.queue) or runner.inflight_rule == -1
            wait_s = 60.0 if has_cb else max(2.0, rule_timeout_ms / 1000.0)
            ci_failed = runner.flush_and_close(reports, rule_errors, max_wait_s=wait_s) or ci_failed
            _emit_alerts()

        if not child_rings:
            if c.cuproof_ring_write_cplog(handle, out_cplog.encode(), flight_window) != 0:
                raise RuntimeError(f"failed writing {out_cplog}")
        else:
            parts = []
            try:
                p0 = f"{out_cplog}.part0"
                if c.cuproof_ring_write_cplog(handle, p0.encode(), flight_window) != 0:
                    raise RuntimeError(f"failed writing {p0}")
                parts.append(p0)
                for idx, ch in enumerate(child_rings.values(), 1):
                    pi = f"{out_cplog}.part{idx}"
                    if c.cuproof_ring_write_cplog(ch, pi.encode(), flight_window) != 0:
                        raise RuntimeError(f"failed writing {pi}")
                    parts.append(pi)
                merge_cplogs(parts, out_cplog)
            finally:
                for p in parts:
                    Path(p).unlink(missing_ok=True)
    finally:
        if alert_fh is not None:
            alert_fh.close()
        for sub, ch in child_rings.items():
            c.cuproof_ring_close(ch)
            c.cuproof_ring_unlink(sub.encode())
        c.cuproof_ring_close(handle)

    if pm_sampling:
        write_counters(out_cplog)
    with webhook_lock:
        wh_errs = list(webhook_errors)
    result = {
        "reports": reports,
        "rule_errors": rule_errors,
        "webhook_errors": wh_errs,
        "ci_failed": ci_failed,
        "dropped_triggers": runner.dropped_triggers if runner else 0,
        "capture_error": capture_error,
        "captured_bundles": captured_bundles,
    }
    if report_path:
        Path(report_path).write_text(json.dumps(result, indent=2) + "\n")
    return result
