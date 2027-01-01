import json
from pathlib import Path
import time

from helpers import BENCH, FAULT, cli, needs_gpu
import pytest

from cuproof.core.native import merge_cplogs, read_events, read_summary
from cuproof.serving import RequestTracker, analyze_request_trace
from cuproof.torch_hook import TorchTracker


@needs_gpu
def test_multi_process_records_all_processes(tmp_path):
    out = tmp_path / "mp_all.cplog"
    r = cli(
        "run",
        "--multi-process",
        "--mode",
        "record",
        "--out",
        out,
        "--",
        "sh",
        "-c",
        f"{BENCH} 600 200 & {BENCH} 600 200 & wait",
    )
    assert r.returncode == 0 and out.exists()
    s = read_summary(str(out))
    assert s["multi_process_skipped"] == 0
    assert s["kernels"]["_Z11work_kernelPfi"]["count"] == 1400


@needs_gpu
def test_merge_cli_combines_cplogs(tmp_path):
    a, b, m = tmp_path / "a.cplog", tmp_path / "b.cplog", tmp_path / "m.cplog"
    assert cli("run", "--mode", "record", "--out", a, "--", BENCH, 200, 100).returncode == 0
    assert cli("run", "--mode", "record", "--out", b, "--", BENCH, 300, 100).returncode == 0
    assert cli("merge", a, b, "--out", m).returncode == 0
    s = read_summary(str(m))
    assert s["kernels"]["_Z11work_kernelPfi"]["count"] == 700
    assert len(read_events(str(m))) == 700


@needs_gpu
def test_periodic_snapshot_and_live_alerts(tmp_path):
    out = tmp_path / "snap.cplog"
    alerts = tmp_path / "alerts.jsonl"
    rules = tmp_path / "r.py"
    rules.write_text(
        "import cuproof\n"
        "@cuproof.rule(when=cuproof.kernel_end('*', where='duration_ns > 200000'))\n"
        "def r(e, ctx): ctx.emit_report(k=e.kernel_name, d=e.duration_ns)\n"
    )
    r = cli(
        "run",
        "--multi-process",
        "--mode",
        "record",
        "--rules",
        rules,
        "--out",
        out,
        "--snapshot-interval-s",
        "0.2",
        "--alert-jsonl",
        alerts,
        "--",
        "sh",
        "-c",
        f"{FAULT} mixed 500 && sleep 0.25 && {FAULT} mixed 500",
    )
    assert r.returncode == 0 and out.exists() and alerts.exists()
    lines = [json.loads(ln) for ln in alerts.read_text().splitlines() if ln.strip()]
    assert len(lines) >= 1 and lines[0]["kind"] == "report"


def test_request_phase_breakdown_and_cli(tmp_path):
    tr = RequestTracker(str(tmp_path / "spans.json"))
    with tr.phase("req-1", "queue"):
        time.sleep(0.002)
    with tr.phase("req-1", "prefill", tokens=128):
        time.sleep(0.005)
    with tr.phase("req-1", "decode", tokens=1):
        time.sleep(0.001)
    tr.save()

    events = [
        {"name": "flash_attn_prefill", "layer": "req:req-1:prefill", "duration_ns": 4_000_000, "timestamp_ns": 100},
        {"name": "rmsnorm", "layer": "req:req-1:prefill", "duration_ns": 500_000, "timestamp_ns": 200},
        {"name": "decode_gemv", "layer": "req:req-1:decode", "duration_ns": 600_000, "timestamp_ns": 300},
    ]
    res = analyze_request_trace(events, spans=json.loads((tmp_path / "spans.json").read_text()))
    assert res["request_count"] == 1
    slow = res["slowest_request"]
    assert slow["request_id"] == "req-1"
    assert slow["dominant_phase"] == "prefill"
    assert slow["top_kernels"][0]["kernel"] == "flash_attn_prefill"
    assert slow["ttft_ms"] > slow["decode_ms"]


def test_watch_nan_detects_first_bad_layer(tmp_path):
    class _Leaf:
        def __init__(self, val):
            self.val = val
            self.hooks = []

        def children(self):
            return iter(())

        def register_forward_hook(self, fn):
            self.hooks.append(fn)
            return type("H", (), {"remove": lambda self: None})()

        def __call__(self):
            for h in self.hooks:
                h(self, (), self.val)
            return self.val

    class _Model:
        def __init__(self):
            self.a = _Leaf(1.0)
            self.b = _Leaf(float("nan"))

        def named_modules(self):
            return [("", self), ("layer0", self.a), ("layer1_nan", self.b)]

    seen = []
    tr = TorchTracker(out_dir=str(tmp_path))
    m = _Model()
    tr.watch_nan(m, on_nan=seen.append)
    m.a()
    assert not seen
    m.b()
    assert len(seen) == 1 and seen[0]["module"] == "layer1_nan"
    assert (tmp_path / "nan_events.jsonl").exists()


def test_watch_nan_replays_the_input_of_the_failing_call(tmp_path, monkeypatch):
    class _Mod:
        def __init__(self, leaf=None):
            self.leaf, self.pre, self.post = leaf, [], []

        def children(self):
            return iter([self.leaf] if self.leaf else [])

        def named_modules(self):
            return [("", self), ("shared", self.leaf)]

        def register_forward_pre_hook(self, fn):
            self.pre.append(fn)

        def register_forward_hook(self, fn):
            self.post.append(fn)

        def __call__(self, *inp):
            for h in self.pre:
                h(self, inp)
            if self.leaf:
                out = [self.leaf(x) for x in inp]
            else:
                replayed.append(inp[0])
                out = float("nan") if inp[0] == 1.0 else inp[0]
            for h in self.post:
                h(self, inp, out)
            return out

    fake = type("L", (), {"__getattr__": lambda self, _n: lambda *_a: 1})()
    monkeypatch.setenv("CUPROOF_SHM", "/fake")
    monkeypatch.setattr("cuproof.core.native.lib", lambda: fake)
    replayed = []
    m = _Mod(_Mod())
    TorchTracker().watch_nan(m, capture_out=str(tmp_path / "x.cprepro"))
    m(1.0, 2.0)
    assert replayed == [1.0, 2.0, 1.0]


def test_packaging_and_action_files_exist():
    root = Path(__file__).resolve().parents[2]
    lic = (root / "LICENSE").read_text()
    assert "Apache License" in lic and "Version 2.0, January 2004" in lic
    assert (root / "README.md").exists()
    act = (root / "action.yml").read_text()
    assert "github.action_path" in act and "cuproof diff" in act


def test_batched_serving_and_name_table_bound():
    from cuproof.serving import format_serving_markdown, instrument_serving_engine

    tr = RequestTracker()
    with tr.track_batch(["r1", "r2"], "decode", tokens=1):
        time.sleep(0.002)
    spans = tr.spans
    t_mid = (spans[0]["start_ns"] + spans[0]["end_ns"]) // 2
    res = analyze_request_trace(
        [{"kernel": "decode_gemv", "duration_ns": 1_000_000, "timestamp_ns": t_mid}],
        spans={"requests": tr.requests, "spans": spans},
    )
    assert res["request_count"] == 2
    assert all(r["top_kernels"][0]["total_ms"] == 0.5 for r in res["requests"])
    assert "## cuproof Serving Breakdown" in format_serving_markdown(res)
    assert len(tr._phase_lids) <= 3

    class _Eng:
        running = [type("R", (), {"request_id": "auto1"})()]
        is_prefill = True

        def step(self):
            return "ok"

    eng = _Eng()
    instrument_serving_engine(eng, tr)
    assert eng.step() == "ok" and "auto1" in tr.requests


@needs_gpu
def test_serving_matches_real_gpu_recording(tmp_path):
    out = tmp_path / "real_srv.cplog"
    spans_p = tmp_path / "spans.json"
    tr = RequestTracker(str(spans_p))
    with tr.phase("real-req", "prefill", tokens=64):
        r = cli("run", "--mode", "record", "--out", out, "--", BENCH, 50, 2000)
    assert r.returncode == 0
    tr.save()
    res = analyze_request_trace(read_events(str(out)), spans=json.loads(spans_p.read_text()))
    assert res["request_count"] == 1
    top = res["slowest_request"]["top_kernels"]
    assert len(top) >= 1 and top[0]["kernel"] == "_Z11work_kernelPfi" and top[0]["count"] >= 50


def test_broken_webhook_redacts_secret_and_does_not_loop():
    import threading
    from cuproof.worker import _send_webhook

    errs: list[str] = []
    lock = threading.Lock()
    for _ in range(60):
        _send_webhook("http://127.0.0.1:1/secret-token-xyz?k=abc", b"{}", errs, lock)
    assert len(errs) == 50
    assert all("secret-token-xyz" not in e and "k=abc" not in e for e in errs)
    assert "127.0.0.1:1" in errs[0]


def test_live_webhook_delivery():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    from cuproof.worker import _send_webhook

    got = []

    class _H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            got.append(json.loads(self.rfile.read(n).decode()))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        errs: list[str] = []
        _send_webhook(f"http://127.0.0.1:{srv.server_port}/hook", b'{"kind":"report","ok":true}', errs, threading.Lock())
        assert not errs and got == [{"kind": "report", "ok": True}]
    finally:
        srv.shutdown()
        srv.server_close()


def test_merge_fails_on_missing_or_corrupt_file(tmp_path):
    bad = tmp_path / "corrupt.cplog"
    bad.write_bytes(b"not-a-cplog")
    with pytest.raises(RuntimeError):
        merge_cplogs([str(bad)], str(tmp_path / "out.cplog"))
    with pytest.raises(RuntimeError):
        merge_cplogs([str(tmp_path / "missing.cplog")], str(tmp_path / "out.cplog"))


@needs_gpu
def test_edited_or_foreign_logs_are_rejected(tmp_path):
    log, bad = tmp_path / "a.cplog", tmp_path / "bad.cplog"
    key = {"CUPROOF_SIGNING_KEY": str(tmp_path / "key.pem")}
    assert cli("run", "--mode", "record", "--out", log, "--", BENCH, 20, **key).returncode == 0
    raw = log.read_bytes()
    signer = json.loads(cli("verify", log).stdout)["signer"]
    assert len(signer) == 64 and cli("verify", log, "--key", signer).returncode == 0
    assert cli("verify", log, "--key", "0" * 64).returncode == 2
    for i in (raw.index(b"work_kernel"), 40, len(raw) - 120, len(raw) - 80, len(raw) - 10):
        bad.write_bytes(raw[:i] + bytes([raw[i] ^ 1]) + raw[i + 1 :])
        r = cli("verify", bad)
        assert r.returncode == 2 and "was changed after it was recorded" in r.stderr
        with pytest.raises(RuntimeError):
            read_events(str(bad))
    bad.write_bytes(raw[:-104])
    r = cli("verify", bad)
    assert r.returncode == 1 and "is not signed" in r.stderr
    assert cli("verify", bad, "--key", signer).returncode == 2


def test_serving_edge_cases_and_engine_variants(tmp_path):
    from cuproof.serving import format_serving_markdown, instrument_serving_engine, load_spans

    tr = RequestTracker(record_spans=False)
    with pytest.raises(ValueError):
        tr.phase("r", "invalid")
    for i in range(6000):
        with tr.phase(f"r{i}", "decode", tokens=1):
            pass
    assert len(tr._phase_lids) <= 3 and len(tr.requests) == 5000 and tr.spans == []

    sp_file = tmp_path / "long_spans.json"
    tr_long = RequestTracker(str(sp_file), max_spans=3, max_requests=2)
    for i in range(7):
        with tr_long.phase(f"rq{i}", "decode", tokens=1):
            time.sleep(0.0005)
    other_file = tmp_path / "other_spans.json"
    tr_long.save(str(other_file))
    tr_long.save()
    loaded = load_spans(sp_file)
    assert len(loaded["spans"]) == 7
    assert len(load_spans(other_file)["spans"]) == 7
    rep_evicted = analyze_request_trace([], spans=loaded)
    assert rep_evicted["request_count"] == 7
    assert all(r["decode_ms"] > 0 for r in rep_evicted["requests"])

    q_spans = [
        {"request_id": "running_req", "phase": "prefill", "start_ns": 100, "end_ns": 500, "duration_ns": 400, "tokens": 16},
        {"request_id": "queued_req", "phase": "queue", "start_ns": 100, "end_ns": 500, "duration_ns": 400, "tokens": 0},
    ]
    q_res = analyze_request_trace(
        [{"kernel": "gemm", "duration_ns": 1_000_000, "timestamp_ns": 300}],
        spans=q_spans,
    )
    q_by_id = {r["request_id"]: r for r in q_res["requests"]}
    assert q_by_id["running_req"]["top_kernels"][0]["total_ms"] == 1.0
    assert q_by_id["queued_req"]["top_kernels"] == []

    tr_fresh = RequestTracker(str(sp_file), max_spans=3)
    with tr_fresh.phase("only_one", "prefill", tokens=8):
        pass
    tr_fresh.save()
    assert len(load_spans(sp_file)["spans"]) == 1

    spans = [
        {"request_id": "a", "phase": "prefill", "start_ns": 100, "end_ns": 500, "duration_ns": 400, "tokens": 32},
        {"request_id": "b", "phase": "prefill", "start_ns": 200, "end_ns": 600, "duration_ns": 400, "tokens": 64},
        {"request_id": "b", "phase": "decode", "start_ns": 700, "end_ns": 900, "duration_ns": 200, "tokens": 2},
    ]
    events = [
        {"kernel": "k_only_a", "duration_ns": 100, "timestamp_ns": 150},
        {"kernel": "k_shared", "duration_ns": 200, "timestamp_ns": 300},
        {"kernel": "k_decode_b", "duration_ns": 80, "timestamp_ns": 800},
        {"kernel": "k_outside", "duration_ns": 999, "timestamp_ns": 50},
    ]
    res = analyze_request_trace(events, spans=spans, top_k=1)
    by_id = {r["request_id"]: r for r in res["requests"]}
    assert by_id["a"]["top_kernels"][0]["total_ms"] == round(100 / 1e6, 3)
    assert len(by_id["b"]["top_kernels"]) == 1 and by_id["b"]["tpot_ms"] is not None
    filtered = analyze_request_trace(events, request_id="a", spans=spans)
    assert filtered["request_count"] == 1 and filtered["requests"][0]["request_id"] == "a"
    empty_res = analyze_request_trace([], spans=[])
    assert empty_res["request_count"] == 0 and "No request spans" in format_serving_markdown(empty_res)

    tr2 = RequestTracker()
    class _MixedVllm:
        def __init__(self):
            self.running = [type("D", (), {"request_id": "dec1", "is_prefill": lambda self: False})()]
            self.waiting = [type("P", (), {"request_id": "new1", "is_prefill": lambda self: True})()]
            self.scheduler = [self]

        def step(self):
            self.running.append(self.waiting.pop(0))
            return 1

    em = _MixedVllm()
    instrument_serving_engine(em, tr2)
    assert em.step() == 1
    assert tr2.requests["dec1"]["decode_tokens"] == 1 and tr2.requests["dec1"]["prefill_ns"] == 0
    assert tr2.requests["new1"]["prefill_ns"] >= 0 and tr2.requests["new1"]["decode_tokens"] == 0

    class _VllmV1:
        scheduler = type("S", (), {"running": [type("R", (), {"request_id": "v1", "num_computed_tokens": 10, "num_prompt_tokens": 10})()]})()
        def step(self):
            return 2
    e1 = _VllmV1()
    instrument_serving_engine(e1, tr2)
    assert e1.step() == 2 and tr2.requests["v1"]["decode_tokens"] == 1

    class _Sglang:
        def run_batch(self, batch):
            return 3
    es = _Sglang()
    instrument_serving_engine(es, tr2)
    batch = type("B", (), {"reqs": [type("R", (), {"rid": "sg1"})()], "forward_mode": type("FM", (), {"is_extend": lambda self: True})()})()
    assert es.run_batch(batch) == 3 and "sg1" in tr2.requests


def test_watch_nan_edges(tmp_path):
    class _Leaf:
        def __init__(self, vals):
            self.vals = list(vals)
            self.hooks = []

        def children(self):
            return iter(())

        def register_forward_hook(self, fn):
            self.hooks.append(fn)
            return type("H", (), {"remove": lambda _s: self.hooks.remove(fn)})()

        def __call__(self):
            v = self.vals.pop(0)
            for h in list(self.hooks):
                h(self, (), v)
            return v

    class _Parent:
        def __init__(self, child):
            self.child = child

        def children(self):
            return iter([self.child])

        def register_forward_hook(self, _fn):
            raise AssertionError("non-leaf should not be hooked")

    class _Model:
        def __init__(self):
            self.l = _Leaf([1.0, float("inf"), {"nested": [float("nan")]}])
            self.p = _Parent(self.l)

        def named_modules(self):
            return [("", self), ("parent", self.p), ("parent.leaf", self.l)]

    seen = []
    tr = TorchTracker(out_dir=str(tmp_path))
    m = _Model()
    tr.watch_nan(m, check_every=2, on_nan=seen.append)
    m.l()
    assert not seen
    m.l()
    assert len(seen) == 1 and seen[0]["module"] == "parent.leaf" and seen[0]["call"] == 2
    m.l()
    assert len(seen) == 1
    tr.remove_hooks()
    assert not m.l.hooks


@needs_gpu
def test_prometheus_export_and_markdown_diff(tmp_path):
    a, b = tmp_path / "a.cplog", tmp_path / "b.cplog"
    prom = tmp_path / "metrics.prom"
    assert cli("run", "--mode", "record", "--out", a, "--", BENCH, 100, 100).returncode == 0
    assert cli("run", "--mode", "record", "--out", b, "--", BENCH, 100, 100).returncode == 0
    assert cli("export", a, "--prometheus", prom).returncode == 0
    txt = prom.read_text()
    assert "cuproof_event_count" in txt and 'cuproof_kernel_p50_ns{kernel="_Z11work_kernelPfi",name="work_kernel"}' in txt
    rd = cli("diff", a, b, "--format", "markdown")
    assert rd.returncode == 0 and "## cuproof Regression Gate:" in rd.stdout
    rs = cli("serving", a, "--format", "markdown")
    assert rs.returncode == 0 and "## cuproof Serving Breakdown" in rs.stdout


def test_truncated_no_path_tracker_preserves_full_total(tmp_path):
    from cuproof.serving import load_spans

    tr = RequestTracker(max_spans=2)
    for _ in range(6):
        with tr.phase("long_req", "decode", tokens=1):
            time.sleep(0.002)
    out = tmp_path / "trunc.json"
    tr.save(str(out))
    loaded = load_spans(out)
    assert loaded["spans_truncated"] is True
    res = analyze_request_trace([], spans=loaded)
    assert res["request_count"] == 1
    assert res["requests"][0]["decode_ms"] >= 10.0


def test_watch_nan_uses_real_fp16_dtype_for_replay(tmp_path, monkeypatch):
    seen_dtype = []

    class _FakeFp16:
        dtype = "torch.float16"

        def is_floating_point(self):
            return True

        def isfinite(self):
            return type("B", (), {"all": lambda self: False})()

    class _Leaf:
        def __init__(self):
            self.hooks = []

        def children(self):
            return iter(())

        def register_forward_hook(self, fn):
            self.hooks.append(fn)
            return type("H", (), {"remove": lambda self: None})()

        def __call__(self):
            out = _FakeFp16()
            for h in self.hooks:
                h(self, (), out)
            return out

    class _Model:
        def __init__(self):
            self.l = _Leaf()

        def named_modules(self):
            return [("", self), ("fp16_layer", self.l)]

    class _FakeLib:
        def cuproof_ring_open(self, _p):
            return 1

        def cuproof_ring_close(self, _h):
            pass

        def cuproof_ring_arm_capture(self, _h, _g, _t, _m, _b, raw_p):
            Path(raw_p.decode()).write_bytes(b"raw")

        def cuproof_package_raw_capture(self, _r, out_p, _k, _red):
            Path(out_p.decode()).write_bytes(b"pkg")
            return 0

    monkeypatch.setenv("CUPROOF_SHM", "/fake")
    monkeypatch.setattr("cuproof.core.native.lib", lambda: _FakeLib())
    monkeypatch.setattr(
        "cuproof.gpu.verify.run_replay",
        lambda _p, **kw: (seen_dtype.append(kw.get("dtype")), {"has_nan": True})[1],
    )
    cap_out = tmp_path / "bad.cprepro"
    tr = TorchTracker()
    m = _Model()
    tr.watch_nan(m, capture_out=str(cap_out))
    m.l()
    assert seen_dtype == ["fp16"]
    assert tr.nan_events[0]["reproduced_nan"] is True


def test_serving_autohook_zero_code_attach(tmp_path):
    import sys
    from cuproof.serving import load_spans

    pkg = tmp_path / "fake_pkgs" / "vllm" / "v1" / "engine"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "fake_pkgs" / "vllm", tmp_path / "fake_pkgs" / "vllm" / "v1", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "core.py").write_text(
        "class EngineCore:\n"
        "    def __init__(self):\n"
        "        self.running = []\n"
        "        self.waiting = [type('R', (), {'request_id': 'auto_req', 'num_computed_tokens': 0, 'num_prompt_tokens': 32})()]\n"
        "        self.scheduler = self\n"
        "    def step(self):\n"
        "        if self.waiting: self.running.append(self.waiting.pop(0))\n"
        "        return 'ok'\n"
    )
    spans_out = tmp_path / "auto_spans.json"
    cplog_out = tmp_path / "auto.cplog"
    script = tmp_path / "run_fake_vllm.py"
    script.write_text(
        f"import sys; sys.path.insert(0, {str(tmp_path / 'fake_pkgs')!r})\n"
        "from vllm.v1.engine.core import EngineCore\n"
        "e = EngineCore()\n"
        "assert e.step() == 'ok'\n"
    )
    r = cli("run", "--serving-out", spans_out, "--out", cplog_out, "--", sys.executable, str(script))
    assert r.returncode == 0
    loaded = load_spans(spans_out)
    assert "auto_req" in loaded["requests"]
    assert any(s["request_id"] == "auto_req" and s["phase"] == "prefill" for s in loaded["spans"])


def test_serving_very_long_request_and_orphan_jsonl_and_fork(tmp_path):
    import os
    from cuproof.serving import _patch_serving_class, load_spans

    sp = tmp_path / "long_evict.json"
    tr = RequestTracker(str(sp), max_spans=2, max_requests=2, flush_interval_s=0.0)
    with tr.phase("very_long", "decode", tokens=1):
        time.sleep(0.003)
    for i in range(4):
        with tr.phase(f"other_{i}", "decode", tokens=1):
            pass
    with tr.phase("very_long", "decode", tokens=1):
        time.sleep(0.003)
    tr.save()
    rep = analyze_request_trace([], spans=load_spans(sp))
    by_id = {r["request_id"]: r for r in rep["requests"]}
    assert by_id["very_long"]["decode_ms"] >= 5.0

    orphan_base = tmp_path / "live_only.json"
    tr_live = RequestTracker(str(orphan_base), max_spans=1, flush_interval_s=0.0)
    with tr_live.phase("live_req", "prefill", tokens=16):
        time.sleep(0.001)
    assert not orphan_base.exists()
    live_loaded = load_spans(orphan_base)
    assert len(live_loaded["spans"]) == 1 and live_loaded["spans"][0]["request_id"] == "live_req"

    class _Outer:
        def step_with_batch_queue(self):
            return "wrapped"

    mod = type("M", (), {"EngineCore": _Outer})()
    fork_out = tmp_path / "fork_spans.json"
    by_pid: dict[int, RequestTracker] = {}

    def _get_tr():
        pid = os.getpid()
        if pid not in by_pid:
            p = fork_out.with_name(f"{fork_out.stem}.p{pid}{fork_out.suffix}")
            by_pid[pid] = RequestTracker(str(p), max_spans=1, flush_interval_s=0.0)
        return by_pid[pid]

    assert _patch_serving_class(mod, "EngineCore", ("step", "step_with_batch_queue"), _get_tr)
    inst = _Outer()
    assert inst.step_with_batch_queue() == "wrapped"
    assert not by_pid[os.getpid()].requests

    pid = os.fork()
    if pid == 0:
        inst.running = [type("R", (), {"request_id": "forked_req", "num_computed_tokens": 0, "num_prompt_tokens": 8})()]
        inst.scheduler = inst
        inst.step_with_batch_queue()
        os._exit(0)
    os.waitpid(pid, 0)
    fork_loaded = load_spans(fork_out)
    assert any(s["request_id"] == "forked_req" and s["phase"] == "prefill" for s in fork_loaded["spans"])


def test_serving_all_edge_fixes(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    from cuproof.serving import instrument_serving_engine, load_spans

    idle_p = tmp_path / "idle.json"
    tr_idle = RequestTracker(str(idle_p), max_spans=100, flush_interval_s=0.1)
    with tr_idle.phase("idle_req", "prefill", tokens=4):
        pass
    time.sleep(0.25)
    assert len(load_spans(idle_p)["spans"]) == 1
    tr_idle.close()

    half = tmp_path / "half.json.spans.jsonl"
    half.write_text('{"request_id":"ok","phase":"decode","start_ns":1,"end_ns":2,"duration_ns":1,"tokens":1}\n{"request_id":"cut')
    hl = load_spans(tmp_path / "half.json")
    assert len(hl["spans"]) == 1 and hl["spans"][0]["request_id"] == "ok"

    dev_spans = [
        {"request_id": "g0", "phase": "decode", "start_ns": 100, "end_ns": 500, "duration_ns": 400, "tokens": 1, "device_id": 0},
        {"request_id": "g1", "phase": "decode", "start_ns": 100, "end_ns": 500, "duration_ns": 400, "tokens": 1, "device_id": 1},
    ]
    dev_res = analyze_request_trace(
        [{"kernel": "k0", "duration_ns": 1_000_000, "timestamp_ns": 300, "device_id": 0}],
        spans=dev_spans,
    )
    by_id = {r["request_id"]: r for r in dev_res["requests"]}
    assert by_id["g0"]["top_kernels"][0]["total_ms"] == 1.0 and by_id["g1"]["top_kernels"] == []

    class _OneStepAndCancel:
        def __init__(self):
            self.running = []
            self.waiting = [type("R", (), {"request_id": "one_tok"})()]
            self.scheduler = self

        def step_with_batch_queue(self):
            self.waiting.clear()
            return "done"

    tr_os = RequestTracker(flush_interval_s=0.0)
    eng = _OneStepAndCancel()
    instrument_serving_engine(eng, tr_os)
    assert eng.step_with_batch_queue() == "done"
    assert "one_tok" in tr_os.requests

    spans_keep = tmp_path / "spans.json"
    prod_file = tmp_path / "spans.prod.json"
    prev_file = tmp_path / "spans.previous.json"
    prod_file.write_text('{"keep":1}')
    prev_file.write_text('{"keep":2}')
    user_site = tmp_path / "user_site"
    user_site.mkdir()
    marker = tmp_path / "user_site_ran.txt"
    (user_site / "sitecustomize.py").write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n"
    )
    pkg = tmp_path / "sig_pkgs" / "vllm" / "v1" / "engine"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "sig_pkgs" / "vllm", tmp_path / "sig_pkgs" / "vllm" / "v1", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "core.py").write_text(
        "class EngineCore:\n"
        "    def __init__(self):\n"
        "        self.running = []\n"
        "        self.waiting = [type('R', (), {'request_id': 'last_req', 'num_computed_tokens': 0, 'num_prompt_tokens': 8})()]\n"
        "        self.scheduler = self\n"
        "    def step(self):\n"
        "        if self.waiting: self.running.append(self.waiting.pop(0))\n"
        "        return 'ok'\n"
    )
    ready_file = tmp_path / "sig_ready"
    srv_script = tmp_path / "sig_srv.py"
    srv_script.write_text(
        f"import sys, time; from pathlib import Path; sys.path.insert(0, {str(tmp_path / 'sig_pkgs')!r})\n"
        "from vllm.v1.engine.core import EngineCore\n"
        "e = EngineCore(); e.step()\n"
        f"Path({str(ready_file)!r}).write_text('1')\n"
        "time.sleep(10)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{user_site}:{Path(__file__).resolve().parents[2] / 'python'}"
    p = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "cuproof.cli",
            "run",
            "--serving-out",
            str(spans_keep),
            "--out",
            str(tmp_path / "sigterm.cplog"),
            "--",
            sys.executable,
            str(srv_script),
        ],
        env=env,
    )
    deadline = time.monotonic() + 5.0
    while not ready_file.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert ready_file.exists()
    p.send_signal(signal.SIGTERM)
    rc = p.wait(timeout=10)
    assert rc == 143
    assert (tmp_path / "sigterm.cplog").exists()
    assert any(s["request_id"] == "last_req" for s in load_spans(spans_keep)["spans"])
    assert prod_file.read_text() == '{"keep":1}' and prev_file.read_text() == '{"keep":2}'
    assert marker.exists() and marker.read_text() == "ran"

    bad_dir = cli("run", "--serving-out", tmp_path / "no_such_dir" / "s.json", "--out", tmp_path / "x.cplog", "--", "true")
    assert bad_dir.returncode == 2 and "error:" in bad_dir.stderr

    batch_p = tmp_path / "batch.json"
    tr_b = RequestTracker(str(batch_p), max_spans=1, flush_interval_s=0.0)
    with tr_b.track_batch(["b0", "b1", "b2", "b3"], "decode"):
        pass
    jl_lines = (tmp_path / "batch.json.spans.jsonl").read_text().splitlines()
    assert len(jl_lines) == 1 and '"request_ids"' in jl_lines[0]
    assert len(load_spans(batch_p)["spans"]) == 4

    cap_p = tmp_path / "cap.json"
    tr_cap = RequestTracker(str(cap_p), max_spans=1, flush_interval_s=0.0, max_jsonl_bytes=220)
    for i in range(6):
        with tr_cap.phase(f"c{i}", "decode"):
            pass
    assert tr_cap._spans_truncated is True
    assert (tmp_path / "cap.json.spans.jsonl.old").exists()
    cap_loaded = load_spans(cap_p)
    assert cap_loaded["spans_truncated"] is True
    assert any(s["request_id"] == "c5" for s in cap_loaded["spans"])
    from cuproof.serving import format_serving_markdown

    cap_rep = analyze_request_trace([], spans=cap_loaded)
    assert cap_rep["incomplete"] is True
    assert "incomplete" in format_serving_markdown(cap_rep).lower()

    gone_dir = tmp_path / "gone_dir"
    gone_dir.mkdir()
    tr_gone = RequestTracker(str(gone_dir / "s.json"), max_spans=1, flush_interval_s=0.0, retry_interval_s=0.05)
    gone_dir.rmdir()
    eng_ok = _OneStepAndCancel()
    instrument_serving_engine(eng_ok, tr_gone)
    assert eng_ok.step_with_batch_queue() == "done"
    assert tr_gone._spans_truncated is True
    gone_dir.mkdir()
    time.sleep(0.06)
    with tr_gone.phase("recovered_req", "decode"):
        pass
    rec_loaded = load_spans(gone_dir / "s.json")
    assert rec_loaded["spans_truncated"] is True
    assert any(s["request_id"] == "recovered_req" for s in rec_loaded["spans"])

    import threading

    mt_p = tmp_path / "mt.json"
    tr_mt = RequestTracker(str(mt_p), max_spans=1, flush_interval_s=0.0, max_jsonl_bytes=220)

    def _mt_worker(tid: int):
        for j in range(15):
            with tr_mt.phase(f"t{tid}_{j}", "decode"):
                pass

    ts = [threading.Thread(target=_mt_worker, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert tr_mt._warned_write_err is False
    assert len(load_spans(mt_p)["spans"]) > 0

    class _SglangWithQueue:
        def __init__(self):
            self.waiting_queue = [type("R", (), {"rid": "sg_q", "extend_input_len": 48})()]

        def run_batch(self, batch):
            return {"res_for": id(batch)}

        def process_batch_result(self, batch, result):
            time.sleep(0.005)
            return "done"

    tr_sg = RequestTracker(flush_interval_s=0.0)
    sg = _SglangWithQueue()
    instrument_serving_engine(sg, tr_sg)
    sg.run_batch(type("B", (), {"reqs": [], "forward_mode": "decode"})())
    time.sleep(0.01)
    qreq = sg.waiting_queue.pop(0)
    b1 = type("B", (), {"reqs": [qreq], "forward_mode": "extend"})()
    r1 = sg.run_batch(b1)
    b1_copy = type("B", (), {"reqs": [qreq], "forward_mode": "extend"})()
    sg.process_batch_result(b1_copy, r1)
    assert tr_sg.requests["sg_q"]["queue_ns"] > 0
    assert tr_sg.requests["sg_q"]["prefill_ns"] >= 4_000_000
    assert tr_sg.requests["sg_q"]["prompt_tokens"] == 48

    b_dec = type("B", (), {"reqs": [qreq], "forward_mode": "decode"})()
    r_dec = sg.run_batch(b_dec)
    qreq2 = type("R", (), {"rid": "sg_ov_pf", "extend_input_len": 16})()
    b_pf2 = type("B", (), {"reqs": [qreq2], "forward_mode": "extend"})()
    r_pf2 = sg.run_batch(b_pf2)
    sg.process_batch_result(b_dec, r_dec)
    sg.process_batch_result(b_pf2, r_pf2)
    assert tr_sg.requests["sg_ov_pf"]["queue_ns"] >= 4_000_000

    time.sleep(0.01)
    b_dec2 = type("B", (), {"reqs": [qreq, qreq2], "forward_mode": "decode"})()
    r_dec2 = sg.run_batch(b_dec2)
    sg.process_batch_result(b_dec2, r_dec2)
    assert tr_sg.requests["sg_q"]["decode_tokens"] == 2
    assert tr_sg.requests["sg_q"]["decode_ns"] > tr_sg.requests["sg_ov_pf"]["decode_ns"] + 3_000_000
    assert tr_sg.requests["sg_ov_pf"]["decode_ns"] >= 14_000_000

    untraced_spans = [
        {"request_id": "e1", "phase": "decode", "start_ns": 100, "end_ns": 500, "duration_ns": 400, "tokens": 1, "pid": 1000},
        {"request_id": "e2", "phase": "decode", "start_ns": 100, "end_ns": 500, "duration_ns": 400, "tokens": 1, "pid": 2000},
    ]
    untraced_res = analyze_request_trace(
        [{"kernel": "ray_k", "duration_ns": 2_000_000, "timestamp_ns": 300, "pid": 9999, "ppid": 8888}],
        spans=untraced_spans,
    )
    assert untraced_res["unattributed_events"] == 1
    assert all(r["top_kernels"] == [] for r in untraced_res["requests"])

    int_res = analyze_request_trace(
        [{"kernel": "k1", "duration_ns": 1_000_000, "timestamp_ns": 150}],
        spans=[
            {"request_id": 1, "phase": "prefill", "start_ns": 100, "end_ns": 200, "duration_ns": 100, "tokens": 4},
            {"request_ids": [1, 2], "phase": "decode", "start_ns": 200, "end_ns": 300, "duration_ns": 100, "tokens": 1},
        ],
    )
    assert sorted(r["request_id"] for r in int_res["requests"]) == ["1", "2"]


@needs_gpu
def test_serving_two_real_processes_isolated(tmp_path):
    import sys
    from cuproof.serving import load_spans

    out = tmp_path / "two_proc.cplog"
    spans_out = tmp_path / "two_spans.json"
    worker_py = tmp_path / "eng_worker.py"
    worker_py.write_text(
        "import os, subprocess, sys\n"
        "from cuproof.serving import RequestTracker\n"
        "req_id, base, bench = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "p = f'{base[:-5]}.p{os.getpid()}.json'\n"
        "tr = RequestTracker(p, max_spans=1, flush_interval_s=0.0)\n"
        "with tr.phase(req_id, 'prefill', tokens=32):\n"
        "    subprocess.run([bench, '50', '2000'], check=True)\n"
        "tr.save()\n"
    )
    driver_py = tmp_path / "driver.py"
    driver_py.write_text(
        "import subprocess, sys\n"
        f"w, b, bench = {str(worker_py)!r}, {str(spans_out)!r}, {str(BENCH)!r}\n"
        "p1 = subprocess.Popen([sys.executable, w, 'req_a', b, bench])\n"
        "p2 = subprocess.Popen([sys.executable, w, 'req_b', b, bench])\n"
        "assert p1.wait() == 0 and p2.wait() == 0\n"
    )
    r = cli("run", "--multi-process", "--mode", "record", "--out", out, "--serving-out", spans_out, "--", sys.executable, str(driver_py))
    assert r.returncode == 0
    evs = read_events(str(out))
    assert len(evs) >= 300
    assert all(e.get("pid", 0) > 0 and e.get("ppid", 0) > 0 for e in evs)
    assert len({e["pid"] for e in evs}) == 2 and len({e["ppid"] for e in evs}) == 2
    res = analyze_request_trace(evs, spans=load_spans(spans_out))
    by_id = {x["request_id"]: x for x in res["requests"]}
    assert by_id["req_a"]["top_kernels"][0]["count"] == 150
    assert by_id["req_b"]["top_kernels"][0]["count"] == 150
