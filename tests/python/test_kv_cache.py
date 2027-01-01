import json
import sys
from types import SimpleNamespace as NS

import pytest

from cuproof.serving.kv_cache import KvProbe, merge_nodes, patch_mooncake, patch_nixl, summarize_kv, transfer_request
from cuproof.serving import RequestTracker, analyze_request_trace, format_serving_markdown, instrument_serving_engine, load_spans
from helpers import cli


class Manager:
    def __init__(self):
        self.free = 90
        self.stats = NS(queries=0, hits=0)
        self.block_pool = NS(num_gpu_blocks=100, get_num_free_blocks=lambda: self.free)

    def make_prefix_cache_stats(self):
        out, self.stats = self.stats, NS(queries=0, hits=0)
        return out


class Engine:
    def __init__(self):
        self.kv_cache_manager = Manager()
        self.scheduler = self
        self.waiting, self.running = [], [NS(request_id="a", num_computed_tokens=9, num_prompt_tokens=4)]
        self.plan = [(90, 0, 0), (90, 0, 0), (90, 0, 0), (4, 64, 48), (4, 36, 2)]

    def step(self):
        free, q, h = self.plan.pop(0)
        self.kv_cache_manager.free = free
        self.kv_cache_manager.stats = NS(queries=q, hits=h)
        self.kv_cache_manager.make_prefix_cache_stats()
        if not self.plan:
            self.waiting.append(NS(request_id="p", status=NS(name="PREEMPTED")))


def test_vllm_steps_are_recorded_only_when_the_cache_changes(tmp_path):
    out = tmp_path / "s.json"
    tr = RequestTracker(str(out))
    eng = Engine()
    instrument_serving_engine(eng, tr)
    for _ in range(5):
        eng.step()
    tr.save()
    steps = load_spans(out)["kv_steps"]
    assert [(s["used"], s["total"], s["hits"], s["queries"], s["preempted"]) for s in steps] == [
        (10, 100, 0, 0, 0), (96, 100, 48, 64, 0), (96, 100, 50, 100, 1)]
    res = analyze_request_trace([], spans=load_spans(out))
    kv = res["kv_cache"]
    assert (kv["peak_used_pct"], kv["prefix_hit_pct"], kv["preempted"]) == (96.0, 50.0, 1) and kv["nearly_full_ms"] > 0
    assert "prefix hit rate 50.0%" in format_serving_markdown(res)


def test_block_manager_and_missing_cache():
    sched = NS(
        block_manager=NS(num_total_gpu_blocks=10, get_num_free_gpu_blocks=lambda: 3, prefix_cache_hits=5, prefix_cache_queries=8),
        num_cumulative_preemption=2, swapped=[1, 2, 3], waiting=[])
    p = KvProbe()
    assert p.vllm([sched]) == [7, 10, 5, 8, 2, 3] and p.vllm([sched]) is None
    assert KvProbe().vllm([NS()]) is None and KvProbe().sglang(NS(), NS(reqs=[]), True) is None and summarize_kv([]) is None


def test_sglang_radix_cache():
    tree = NS(evictable_size=lambda: 30, protected_size=lambda: 50)
    sched = NS(tree_cache=tree, max_total_num_tokens=200, num_retracted_reqs=1)
    batch = NS(reqs=[NS(cached_tokens=12, origin_input_ids=[0] * 16)])
    p = KvProbe()
    assert p.sglang(sched, batch, True) == [50, 200, 12, 16, 1, 0]
    assert p.sglang(sched, batch, False) is None
    tree.cache_hit_tokens, tree.total_prompt_tokens = 70, 100
    assert p.sglang(sched, batch, False) == [50, 200, 70, 100, 1, 0]


def test_transfer_libraries_are_timed_per_request():
    clock = iter(range(0, 10**9, 1000))

    class Agent:
        def __init__(self):
            self.states = ["PROC", "DONE"]

        def initialize_xfer(self, *_a, notif_msg=b""):
            return object()

        def transfer(self, _h):
            return "PROC"

        def check_xfer_state(self, _h):
            return self.states.pop(0)

    class Mooncake:
        def transfer_sync_write(self, *_a):
            return 0

    tr = RequestTracker()
    patch_nixl(Agent, lambda: tr, lambda: next(clock))
    patch_mooncake(Mooncake, lambda: tr, lambda: next(clock))
    a = Agent()
    h = a.initialize_xfer("WRITE", notif_msg=b"req-1")
    assert a.transfer(h) == "PROC" and a.check_xfer_state(h) == "PROC" and a.check_xfer_state(h) == "DONE"
    with transfer_request("req-2"):
        assert Mooncake().transfer_sync_write() == 0
    got = [(s["request_id"], s["phase"], s["duration_ns"]) for s in tr.spans]
    assert got == [("req-1", "kv_transfer", 1000), ("req-2", "kv_transfer", 1000)]
    assert tr.requests == {}


def _span(rid, phase, start, dur):
    return {"request_ids": rid, "phase": phase, "start_ns": start, "end_ns": start + dur, "duration_ns": dur, "tokens": 0, "pid": 1}


def test_nodes_merge_into_one_ttft(tmp_path):
    M = 1_000_000
    prefill = {"spans": [_span(["a", "b"], "queue", 0, 5 * M), _span(["a", "b"], "prefill", 5, 40 * M), _span(["a"], "kv_transfer", 50, 12 * M), _span(["lost"], "prefill", 9, M)]}
    decode = {"spans": [_span(["a", "b"], "decode", 100, 8 * M), _span(["a", "b"], "decode", 200, 9 * M), _span(["b"], "queue", 60, 2 * M)]}
    events = [{"comm_id": "kv_xfer:b", "duration_ns": 30 * M}, {"comm_id": "kv_xfer:b", "duration_ns": 25 * M}, {"comm_id": "", "duration_ns": 7}]
    res = merge_nodes((prefill, []), (decode, events))
    b, a = res["requests"]
    assert (a["request_id"], a["ttft_ms"], a["dominant"]) == ("a", 65.0, "prefill_compute")
    assert (b["ttft_ms"], b["kv_transfer_ms"], b["decode_queue_ms"], b["dominant"]) == (108.0, 55.0, 2.0, "kv_transfer")
    assert res["only_prefill"] == ["lost"] and res["only_decode"] == []


def test_merge_nodes_command(tmp_path):
    paths = []
    for node, phases in (("p", ("prefill", "kv_transfer")), ("d", ("decode",))):
        tr = RequestTracker(str(tmp_path / f"{node}.json"))
        for ph in phases:
            with tr.phase("r1", ph):
                pass
        tr.save()
        log = tmp_path / f"{node}.cplog"
        assert cli("run", "--out", log, "--host-stacks", "off", "--", sys.executable, "-c", "pass").returncode == 0
        paths.append((log, tmp_path / f"{node}.json"))
    (pl, ps), (dl, ds) = paths
    r = cli("serving", "--merge-nodes", pl, dl, "--spans", ps, ds)
    row = json.loads(r.stdout)["requests"][0]
    assert row["request_id"] == "r1" and row["ttft_ms"] == pytest.approx(sum(row[k] for k in ("queue_ms", "prefill_compute_ms", "kv_transfer_ms", "decode_first_token_ms")), abs=0.002)
    assert "| r1 |" in cli("serving", "--merge-nodes", pl, dl, "--spans", ps, ds, "--format", "markdown").stdout
    assert cli("serving", "--merge-nodes", pl, dl).returncode == 2 and cli("serving").returncode == 2
