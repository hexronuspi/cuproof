import atexit
import os
from pathlib import Path
import time

from ..core.importhook import hook_imports
from .kv_cache import KvProbe, patch_mooncake, patch_nixl
from .tracker import RequestTracker, _anchored_time_ns


def _schedulers(engine) -> list:
    sched = getattr(engine, "scheduler", None)
    return list(sched) if isinstance(sched, (list, tuple)) else ([sched] if sched is not None else [engine])


def _req_prompt_tokens(req) -> int:
    for attr in ("num_prompt_tokens", "extend_input_len"):
        v = getattr(req, attr, None)
        if isinstance(v, int) and v > 0:
            return v
    for attr in ("prompt_token_ids", "origin_input_ids"):
        v = getattr(req, attr, None)
        if v is not None:
            try:
                n = len(v)
                if n > 0:
                    return n
            except TypeError:
                pass
    get_seqs = getattr(req, "get_seqs", None)
    if callable(get_seqs):
        seqs = get_seqs()
        if seqs:
            gpl = getattr(seqs[0], "get_prompt_len", None)
            if callable(gpl):
                n = int(gpl())
                if n > 0:
                    return n
    return 0


def _extract_vllm_state(engine) -> tuple[list[tuple[str, str, int]], list[tuple[str, int]]]:
    running: list[tuple[str, str, int]] = []
    waiting: list[tuple[str, int]] = []
    default_ph = "prefill" if getattr(engine, "is_prefill", False) else "decode"
    for s in _schedulers(engine):
        w = getattr(s, "waiting", None)
        if w:
            for req in w:
                rid = getattr(req, "request_id", None)
                if rid is None:
                    rid = getattr(req, "rid", len(waiting))
                waiting.append((rid if type(rid) is str else str(rid), _req_prompt_tokens(req)))
        rn = getattr(s, "running", None)
        if rn:
            for req in rn:
                rid = getattr(req, "request_id", None)
                if rid is None:
                    rid = getattr(req, "rid", len(running))
                if type(rid) is not str:
                    rid = str(rid)
                is_pf = getattr(req, "is_prefill", None)
                if is_pf is not None and callable(is_pf):
                    ph = "prefill" if is_pf() else "decode"
                else:
                    nct = getattr(req, "num_computed_tokens", None)
                    if nct is not None:
                        npt = getattr(req, "num_prompt_tokens", None)
                        ph = "prefill" if (npt is not None and nct < npt) else "decode"
                    else:
                        ph = default_ph
                running.append((rid, ph, _req_prompt_tokens(req) if ph == "prefill" else 0))
    return running, waiting


def _make_vllm_step_wrapper(orig_fn, get_tracker, bound_self=None):
    wait_since: dict[tuple[int, str], tuple[int, int]] = {}
    prompt_recorded: set[tuple[int, str]] = set()
    probe = KvProbe()
    _time_ns = _anchored_time_ns
    _mono_ns = time.monotonic_ns
    _getpid = os.getpid

    def _wrapped(*args, **kwargs):
        eng = bound_self if bound_self is not None else args[0]
        tracker = get_tracker()
        pid = _getpid()
        pre_run, pre_wait = _extract_vllm_state(eng)
        pre_wait_toks: dict[str, int] | None = None
        if pre_wait:
            now_wall, now_mono = _time_ns(), _mono_ns()
            pre_wait_toks = {}
            for rid, ptoks in pre_wait:
                pre_wait_toks[rid] = ptoks
                wk = (pid, rid)
                if wk not in wait_since:
                    wait_since[wk] = (now_wall, now_mono)
        has_pf = any(ph == "prefill" for _, ph, _ in pre_run)
        lid = tracker._phase_lid("prefill" if has_pf else "decode")
        if tracker._set_layer_id is not None:
            tracker._set_layer_id(lid)
        t0, m0 = _time_ns(), _mono_ns()
        try:
            res = orig_fn(*args, **kwargs)
        finally:
            t1, m1 = _time_ns(), _mono_ns()
            if tracker._set_layer_id is not None:
                tracker._set_layer_id(0)
        tracker.record_kv(probe.vllm(_schedulers(eng)))
        if not pre_wait and not wait_since and not has_pf:
            scheds = _schedulers(eng)
            if not any(getattr(s, "waiting", None) for s in scheds) and sum(
                len(getattr(s, "running", None) or ()) for s in scheds
            ) == len(pre_run):
                if pre_run:
                    tracker._record_batch([rid for rid, _, _ in pre_run], "decode", t0, t1, max(0, m1 - m0), 0)
                return res
        post_run, post_wait = _extract_vllm_state(eng)
        if not pre_wait and not post_wait and not wait_since and not has_pf and len(pre_run) == len(post_run):
            if pre_run:
                tracker._record_batch([rid for rid, _, _ in pre_run], "decode", t0, t1, max(0, m1 - m0), 0)
            return res

        pre_ids = {rid for rid, _, _ in pre_run}
        post_run_ids = {rid for rid, _, _ in post_run}
        post_wait_ids = {rid for rid, _ in post_wait}

        newly_started: list[tuple[str, str, int]] = [
            (rid, "prefill", ptoks or (pre_wait_toks.get(rid, 0) if pre_wait_toks else 0))
            for rid, _, ptoks in post_run
            if rid not in pre_ids
        ]
        new_ids = {rid for rid, _, _ in newly_started}
        for rid, ptoks in pre_wait:
            if rid not in post_wait_ids and rid not in pre_ids and rid not in new_ids:
                newly_started.append((rid, "prefill", ptoks))
                new_ids.add(rid)

        for rid, _, _ in newly_started:
            ws = wait_since.pop((pid, rid), None)
            if ws is not None:
                tracker._record_items([(rid, "queue")], ws[0], t0, max(0, m0 - ws[1]), 0)

        live_ids = post_wait_ids | post_run_ids
        if wait_since:
            for k in [k for k in wait_since if k[0] == pid and k[1] not in live_ids]:
                del wait_since[k]

        step_items: list[tuple[str, str, int]] = []
        for rid, ph, ptoks in pre_run + newly_started:
            if ph == "prefill" and ptoks > 0:
                pk = (pid, rid)
                if pk not in prompt_recorded:
                    prompt_recorded.add(pk)
                    step_items.append((rid, ph, ptoks))
                else:
                    step_items.append((rid, ph, 0))
            else:
                step_items.append((rid, ph, 0))
        if len(prompt_recorded) > 10000:
            prompt_recorded.difference_update({k for k in prompt_recorded if k[0] == pid and k[1] not in live_ids})
        if step_items:
            tracker._record_items(step_items, t0, t1, max(0, m1 - m0), 0)
        return res

    return _wrapped


def _make_sglang_batch_wrapper(orig_fn, get_tracker, bound_self=None, pending=None):
    wait_since: dict[tuple[int, str], tuple[int, int]] = {}
    prompt_recorded: set[tuple[int, str]] = set()
    probe = KvProbe()
    _time_ns = _anchored_time_ns
    _mono_ns = time.monotonic_ns
    _getpid = os.getpid

    def _scan_waiting(sched, pid: int, wall: int, mono: int) -> set[str]:
        wq = getattr(sched, "waiting_queue", None)
        if wq is None:
            wq = getattr(sched, "waiting", ())
        wids: set[str] = set()
        for i, r in enumerate(wq or ()):
            rid = getattr(r, "rid", None)
            if rid is None:
                rid = getattr(r, "request_id", i)
            if type(rid) is not str:
                rid = str(rid)
            wids.add(rid)
            wk = (pid, rid)
            if wk not in wait_since:
                wait_since[wk] = (wall, mono)
        return wids

    def _wrapped(*args, **kwargs):
        sched = bound_self if bound_self is not None else (args[0] if args else None)
        batch = args[0] if bound_self is not None else args[1]
        pid = _getpid()
        if sched is not None and (getattr(sched, "waiting_queue", None) or getattr(sched, "waiting", None)):
            _scan_waiting(sched, pid, _time_ns(), _mono_ns())
        reqs = getattr(batch, "reqs", ()) or ()
        if not reqs:
            return orig_fn(*args, **kwargs)
        tracker = get_tracker()
        fm = getattr(batch, "forward_mode", None)
        is_ext = fm.is_extend() if hasattr(fm, "is_extend") and callable(fm.is_extend) else str(fm).lower().endswith("extend")
        ph = "prefill" if is_ext else "decode"
        tracker.record_kv(probe.sglang(sched, batch, is_ext))
        lid = tracker._phase_lid(ph)
        if tracker._set_layer_id is not None:
            tracker._set_layer_id(lid)
        t0, m0 = _time_ns(), _mono_ns()
        if not is_ext:
            rids_fast: list[str] = []
            for i, r in enumerate(reqs):
                rid = getattr(r, "rid", None)
                if rid is None:
                    rid = getattr(r, "request_id", i)
                rids_fast.append(rid if type(rid) is str else str(rid))
            try:
                res = orig_fn(*args, **kwargs)
            finally:
                t1, m1 = _time_ns(), _mono_ns()
                if tracker._set_layer_id is not None:
                    tracker._set_layer_id(0)
            if pending is not None:
                if len(pending) > 256:
                    pending.pop(next(iter(pending)))
                pending[(pid, id(res) if res is not None else id(batch))] = (rids_fast, None, t0, m0)
            else:
                tracker._record_batch(rids_fast, "decode", t0, t1, max(0, m1 - m0), 0)
            if sched is not None and (wait_since or getattr(sched, "waiting_queue", None) or getattr(sched, "waiting", None)):
                post_wids = _scan_waiting(sched, pid, t1, m1)
                if wait_since:
                    for k in [k for k in wait_since if k[0] == pid and k[1] not in post_wids]:
                        del wait_since[k]
            return res
        for i, r in enumerate(reqs):
            rid = getattr(r, "rid", None)
            if rid is None:
                rid = getattr(r, "request_id", i)
            if type(rid) is not str:
                rid = str(rid)
            if (pid, rid) in prompt_recorded:
                continue
            ws = wait_since.pop((pid, rid), None)
            qdur = max(0, m0 - ws[1]) if ws is not None else 0
            qstart = ws[0] if ws is not None else t0
            ts_obj = getattr(r, "time_stats", None)
            q_s = 0.0
            if ts_obj is not None:
                gq = getattr(ts_obj, "get_queueing_time", None)
                if callable(gq):
                    try:
                        q_s = float(gq())
                    except Exception:
                        q_s = 0.0
                if q_s <= 0.0:
                    q_s = float(getattr(ts_obj, "queue_duration_s", 0.0) or 0.0)
                if q_s <= 0.0:
                    wq_t = float(getattr(ts_obj, "wait_queue_entry_time", 0.0) or 0.0)
                    if wq_t > 0.0:
                        q_s = time.perf_counter() - wq_t
            if 0.0 < q_s < 86400.0:
                ts_qdur = int(q_s * 1e9)
                if ts_qdur > qdur:
                    qdur = ts_qdur
                    qstart = max(0, t0 - qdur)
            elif qdur == 0:
                ct = getattr(r, "queue_time_start", None)
                if ct is None:
                    ct = getattr(r, "created_time", None)
                if isinstance(ct, (int, float)) and ct > 1e9:
                    qs = int(ct * 1e9)
                    cdur = t0 - qs
                    if 0 <= cdur < 86_400_000_000_000:
                        qdur = cdur
                        qstart = qs
            if qdur > 0:
                tracker._record_items([(rid, "queue")], qstart, t0, qdur, 0)
        items: list[tuple[str, str, int]] = []
        batch_ids: set[str] = set()
        for i, r in enumerate(reqs):
            rid = getattr(r, "rid", None)
            if rid is None:
                rid = getattr(r, "request_id", i)
            if type(rid) is not str:
                rid = str(rid)
            batch_ids.add(rid)
            ptoks = _req_prompt_tokens(r)
            if ptoks > 0:
                pk = (pid, rid)
                if pk not in prompt_recorded:
                    prompt_recorded.add(pk)
                    items.append((rid, ph, ptoks))
                else:
                    items.append((rid, ph, 0))
            else:
                items.append((rid, ph, 0))
        try:
            res = orig_fn(*args, **kwargs)
        finally:
            t1, m1 = _time_ns(), _mono_ns()
            if tracker._set_layer_id is not None:
                tracker._set_layer_id(0)
        if pending is not None:
            if len(pending) > 256:
                pending.pop(next(iter(pending)))
            pending[(pid, id(res) if res is not None else id(batch))] = (None, items, t0, m0)
        else:
            tracker._record_items(items, t0, t1, max(0, m1 - m0), 0)
        if sched is not None:
            post_wids = _scan_waiting(sched, pid, t1, m1)
            if wait_since:
                for k in [k for k in wait_since if k[0] == pid and k[1] not in post_wids]:
                    del wait_since[k]
            if len(prompt_recorded) > 10000:
                live = post_wids | batch_ids
                prompt_recorded.difference_update({k for k in prompt_recorded if k[0] == pid and k[1] not in live})
        return res

    return _wrapped


def _make_sglang_result_wrapper(orig_fn, get_tracker, pending, bound_self=None):
    _time_ns = _anchored_time_ns
    _mono_ns = time.monotonic_ns
    _getpid = os.getpid
    last_end: dict[int, tuple[int, int]] = {}
    last_req_end: dict[tuple[int, str], int] = {}

    def _wrapped(*args, **kwargs):
        batch = args[0] if bound_self is not None else (args[1] if len(args) > 1 else kwargs.get("batch"))
        result = args[1] if bound_self is not None else (args[2] if len(args) > 2 else kwargs.get("result"))
        res = orig_fn(*args, **kwargs)
        pid = _getpid()
        entry = pending.pop((pid, id(result)), None) if result is not None else None
        if entry is None and batch is not None:
            entry = pending.pop((pid, id(batch)), None)
        if entry is not None:
            rids_fast, items, t0, m0 = entry
            t1, m1 = _time_ns(), _mono_ns()
            tr = get_tracker()
            prev = last_end.get(pid)
            if prev is not None:
                if items is not None and m0 < prev[1]:
                    pf_rids = [rid for rid, ph, _ in items if ph == "prefill"]
                    if pf_rids:
                        tr._record_batch(pf_rids, "queue", t0, prev[0], prev[1] - m0, 0)
                if t0 < prev[0]:
                    t0 = prev[0]
                if m0 < prev[1]:
                    m0 = prev[1]
            last_end[pid] = (t1, m1)
            dur = max(0, m1 - m0)
            if rids_fast is not None:
                gaps: list[int] = []
                same = True
                first_gap = -1
                for rid in rids_fast:
                    rk = (pid, rid)
                    prev_rm = last_req_end.get(rk)
                    gap = (m0 - prev_rm) if (prev_rm is not None and 0 < m0 - prev_rm < 60_000_000_000) else 0
                    last_req_end[rk] = m1
                    if first_gap < 0:
                        first_gap = gap
                    elif gap != first_gap:
                        same = False
                    gaps.append(gap)
                if same:
                    tr._record_batch(rids_fast, "decode", t0, t1, dur + max(0, first_gap), 0)
                else:
                    by_gap: dict[int, list[str]] = {}
                    for rid, gap in zip(rids_fast, gaps):
                        by_gap.setdefault(gap, []).append(rid)
                    for gap, gr in by_gap.items():
                        tr._record_batch(gr, "decode", t0, t1, dur + gap, 0)
            else:
                for rid, _, _ in items:
                    last_req_end[(pid, rid)] = m1
                tr._record_items(items, t0, t1, dur, 0)
            if len(last_req_end) > 10000:
                cutoff = m1 - 60_000_000_000
                for k in [k for k, v in last_req_end.items() if v < cutoff]:
                    del last_req_end[k]
        return res

    return _wrapped


_AUTO_TARGETS = {
    "vllm.engine.llm_engine": ("LLMEngine", ("step", "step_with_batch_queue")),
    "vllm.v1.engine.core": ("EngineCore", ("step", "step_with_batch_queue")),
    "sglang.srt.managers.scheduler": ("Scheduler", ("run_batch", "process_batch_result")),
    "nixl._api": ("nixl_agent", patch_nixl),
    "mooncake.engine": ("TransferEngine", patch_mooncake),
}


def _patch_serving_class(mod, cls_name: str, methods, get_tracker) -> bool:
    cls = getattr(mod, cls_name, None)
    if cls is None or getattr(cls, "_cuproof_patched", False):
        return False
    if callable(methods):
        methods(cls, get_tracker, _anchored_time_ns)
        cls._cuproof_patched = True
        return True
    patched = False
    has_sg_res = "process_batch_result" in methods and callable(getattr(cls, "process_batch_result", None))
    sg_pending = {} if has_sg_res else None
    for method_name in methods:
        orig = getattr(cls, method_name, None)
        if not callable(orig):
            continue
        if method_name in ("step", "step_with_batch_queue"):
            setattr(cls, method_name, _make_vllm_step_wrapper(orig, get_tracker))
        elif method_name == "run_batch":
            setattr(cls, method_name, _make_sglang_batch_wrapper(orig, get_tracker, pending=sg_pending))
        elif method_name == "process_batch_result":
            setattr(cls, method_name, _make_sglang_result_wrapper(orig, get_tracker, sg_pending))
        patched = True
    if patched:
        setattr(cls, "_cuproof_patched", True)
    return patched


def install_serving_autohook(out_path: str, flush_interval_s: float = 0.0) -> RequestTracker:
    base_p = Path(out_path)
    by_pid: dict[int, RequestTracker] = {}

    def _get_tracker() -> RequestTracker:
        pid = os.getpid()
        tr = by_pid.get(pid)
        if tr is None:
            per_pid = base_p.with_name(f"{base_p.stem}.p{pid}{base_p.suffix}")
            tr = (
                RequestTracker(str(per_pid), max_spans=1, flush_interval_s=0.0)
                if flush_interval_s <= 0.0
                else RequestTracker(str(per_pid), flush_interval_s=flush_interval_s)
            )
            by_pid[pid] = tr

            def _safe_save(t=tr):
                try:
                    if t.requests or t._raw_spans or (t._jsonl_path and t._jsonl_path.exists()):
                        t.save()
                except OSError:
                    pass

            atexit.register(_safe_save)
        return tr

    root_tr = _get_tracker()
    hook_imports(
        {
            name: lambda mod, cls=cls, meths=meths: _patch_serving_class(mod, cls, meths, _get_tracker)
            for name, (cls, meths) in _AUTO_TARGETS.items()
        }
    )
    return root_tr


def instrument_serving_engine(engine, tracker: RequestTracker):
    get_tr = lambda: tracker
    for meth in ("step", "step_with_batch_queue"):
        orig = getattr(engine, meth, None)
        if callable(orig):
            setattr(engine, meth, _make_vllm_step_wrapper(orig, get_tr, bound_self=engine))
    if hasattr(engine, "run_batch") and callable(engine.run_batch):
        has_res = hasattr(engine, "process_batch_result") and callable(engine.process_batch_result)
        sg_pending = {} if has_res else None
        engine.run_batch = _make_sglang_batch_wrapper(
            engine.run_batch, get_tr, bound_self=engine, pending=sg_pending
        )
        if has_res:
            engine.process_batch_result = _make_sglang_result_wrapper(
                engine.process_batch_result, get_tr, sg_pending, bound_self=engine
            )
    return tracker
