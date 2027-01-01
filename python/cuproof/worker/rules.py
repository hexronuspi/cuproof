from collections import deque
import importlib.util
import multiprocessing as mp
import os
import signal
import time

from .. import CaptureResult, RuleContext, TriggerEvent, clear_rules, registered_rules


def _load_rules_with_mod(path: str):
    clear_rules()
    spec = importlib.util.spec_from_file_location("cuproof_user_rules", path)
    if not spec or not spec.loader:
        raise RuntimeError(f"cannot load rules: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return registered_rules(), mod


def load_rules_module(path: str):
    rules, _ = _load_rules_with_mod(path)
    return rules


def _rule_daemon_main(rules_path: str, conn):
    loaded, rules_mod = _load_rules_with_mod(rules_path)
    rules = {r.rule_id: r for r in loaded}
    pending_cbs: dict[str, tuple] = {}
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        if msg.get("kind") == "capture_done":
            cap_res = CaptureResult(msg["status"], msg.get("bundle_path"), msg.get("kernel_name", ""))
            cb, ctx = pending_cbs.pop(msg["req_id"], None) or (
                getattr(rules_mod, msg.get("callback_name") or "", None),
                RuleContext(),
            )
            if not callable(cb):
                conn.send(
                    {
                        "error": f"on_capture callback {msg['req_id']} lost after rule restart; "
                        "only a named top-level function in the rules file survives a rule crash"
                    }
                )
                continue
            ctx.reports.clear()
            ctx.ci_failed = False
            try:
                cb(cap_res)
                conn.send({"reports": ctx.reports, "ci_failed": ctx.ci_failed})
            except Exception as exc:
                conn.send({"error": repr(exc)})
            continue
        ev_dict = msg["event"]
        target = rules.get(ev_dict["rule_id"])
        if target is None:
            conn.send({"error": f"missing rule {ev_dict['rule_id']}"})
            continue
        ctx = RuleContext(summary=msg.get("summary", {}), baseline=msg.get("baseline", {}))
        try:
            target.fn(TriggerEvent(**ev_dict), ctx)
            for req_id, cb in ctx._capture_callbacks.items():
                pending_cbs[req_id] = (cb, ctx)
            conn.send(
                {
                    "reports": ctx.reports,
                    "ci_failed": ctx.ci_failed,
                    "pending_captures": ctx.pending_captures,
                }
            )
        except Exception as exc:
            conn.send({"error": repr(exc)})


class RuleRunner:
    def __init__(self, rules_path: str, timeout_s: float, max_queue: int = 64):
        self.rules_path = rules_path
        self.timeout_s = timeout_s
        self.max_queue = max_queue
        self.queue: deque[dict] = deque()
        self.dropped_triggers = 0
        self.proc = None
        self.conn = None
        self.inflight_rule: int | None = None
        self.inflight_start = 0.0
        self.inflight_timeout_s = timeout_s
        self._start()

    def _start(self):
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_rule_daemon_main, args=(self.rules_path, child))
        p.start()
        child.close()
        self.proc = p
        self.conn = parent

    def _kill_and_restart(self):
        if self.proc is not None:
            if self.proc.is_alive():
                os.kill(self.proc.pid, signal.SIGKILL)
            self.proc.join()
        if self.conn is not None:
            self.conn.close()
        self.inflight_rule = None
        self._start()

    def submit(self, ev: TriggerEvent, summary: dict | None = None, baseline: dict | None = None):
        if len(self.queue) >= self.max_queue:
            self.dropped_triggers += 1
            return
        self.queue.append({"event": ev.__dict__, "summary": summary or {}, "baseline": baseline or {}})

    def submit_capture_done(
        self,
        req_id: str,
        status: str,
        bundle_path: str | None,
        kernel_name: str = "",
        callback_name: str | None = None,
    ):
        self.queue.append(
            {
                "kind": "capture_done",
                "req_id": req_id,
                "status": status,
                "bundle_path": bundle_path,
                "kernel_name": kernel_name,
                "callback_name": callback_name,
            }
        )

    def poll(self, reports: list, rule_errors: list, pending_captures: list | None = None) -> bool:
        ci_failed = False
        if self.inflight_rule is not None:
            if self.conn.poll(0):
                try:
                    res = self.conn.recv()
                    if "error" in res:
                        rule_errors.append({"rule_id": self.inflight_rule, "error": res["error"]})
                    else:
                        reports.extend(res.get("reports", []))
                        ci_failed = bool(res.get("ci_failed"))
                        if pending_captures is not None:
                            pending_captures.extend(res.get("pending_captures", []))
                    self.inflight_rule = None
                except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
                    self.proc.join(timeout=0.1)
                    rule_errors.append({"rule_id": self.inflight_rule, "error": f"CRASHED(exit={self.proc.exitcode})"})
                    self._kill_and_restart()
            elif not self.proc.is_alive():
                rule_errors.append({"rule_id": self.inflight_rule, "error": f"CRASHED(exit={self.proc.exitcode})"})
                self._kill_and_restart()
            elif time.monotonic() - self.inflight_start > self.inflight_timeout_s:
                rule_errors.append({"rule_id": self.inflight_rule, "error": "TIMEOUT"})
                self._kill_and_restart()

        if self.inflight_rule is None and self.queue:
            msg = self.queue.popleft()
            is_cb = msg.get("kind") == "capture_done"
            self.inflight_rule = -1 if is_cb else msg["event"]["rule_id"]
            self.inflight_timeout_s = max(self.timeout_s, 60.0) if is_cb else self.timeout_s
            self.inflight_start = time.monotonic()
            try:
                self.conn.send(msg)
            except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
                rule_errors.append({"rule_id": self.inflight_rule, "error": "CRASHED(send)"})
                self._kill_and_restart()
        return ci_failed

    def flush_and_close(self, reports: list, rule_errors: list, max_wait_s: float = 2.0) -> bool:
        ci_failed = False
        deadline = time.monotonic() + max_wait_s
        while (self.inflight_rule is not None or self.queue) and time.monotonic() < deadline:
            ci_failed = self.poll(reports, rule_errors) or ci_failed
            time.sleep(0.005)
        self.dropped_triggers += len(self.queue) + (1 if self.inflight_rule is not None else 0)
        self.queue.clear()
        self.inflight_rule = None
        if self.proc is not None:
            if self.proc.is_alive():
                try:
                    self.conn.send(None)
                except Exception:
                    pass
                self.proc.join(timeout=0.5)
                if self.proc.is_alive():
                    os.kill(self.proc.pid, signal.SIGKILL)
                    self.proc.join()
            self.conn.close()
        return ci_failed


def run_rule_with_watchdog(rules_path: str, ev: TriggerEvent, timeout_s: float) -> dict:
    runner = RuleRunner(rules_path, timeout_s)
    reports, errors = [], []
    runner.submit(ev)
    ci_failed = False
    deadline = time.monotonic() + timeout_s + 1.0
    while time.monotonic() < deadline:
        ci_failed = runner.poll(reports, errors) or ci_failed
        if runner.inflight_rule is None and not runner.queue:
            break
        time.sleep(0.005)
    runner.flush_and_close(reports, errors, max_wait_s=0.1)
    if errors:
        return {"error": errors[0]["error"]}
    return {"reports": reports, "ci_failed": ci_failed}
