import functools
import json
import random
import sys
import types

from cuproof.distributed import analyze_parallelism
from cuproof.core.native import read_events, read_summary
from cuproof.distributed.parallel import CommTagger, IbPoller, comm_tag, install_parallel_hooks, parse_comm, role_of
from cuproof.torch_hook import TorchTracker
from helpers import ROOT, cli, needs_gpu

MS = 1_000_000


def coll(comm, seq, start, dur, op="AllReduce", step=1):
    return {"kernel": f"ncclDevKernel_{op}", "comm_id": comm, "seq": seq, "timestamp_ns": int(start), "duration_ns": int(dur), "step": step, "kind": 1}


def telemetry(name, index, value, ts=0, layer="", step=1):
    return {"kernel": name, "layer": layer, "step": step, "stream_id": index, "duration_ns": value, "timestamp_ns": int(ts), "kind": 2}


def healthy(comm, ranks, n=20, xfer=2 * MS, skew=None):
    skew = skew or {}
    return {r: [coll(comm, i, 10**18 + i * 100 * MS + skew.get(r, 0), xfer) for i in range(n)] for r in ranks}


def test_roles_and_tags_round_trip():
    descs = {"mesh_tp": "tp", "PIPELINE_MODEL_PARALLEL_GROUP": "pp", "TENSOR_MODEL_PARALLEL_GROUP": "tp", "DATA_PARALLEL_GROUP": "dp", "EXPERT_DATA_PARALLEL_GROUP": "ep", "undefined": ""}
    assert {d: role_of(d) for d in descs} == descs
    for ranks, edge, tag in [([3, 1, 2, 0], None, "tp[0-3]"), ([0, 8, 16], None, "tp[0-16:8]"), ([1, 2, 9], (2, 9), "tp[1,2,9]/2>9"), ([5], None, "tp[5]")]:
        assert comm_tag("tp", ranks, edge) == tag
        assert parse_comm(tag) == ("tp", sorted(ranks), edge)
    assert parse_comm("default") == ("", None, None)


def test_clock_offsets_are_recovered_within_fifty_microseconds():
    rng = random.Random(3)
    true = {0: 0, 1: 7_300_000, 2: -41_000_000, 3: 912_000}
    traces = {r: [] for r in range(8)}
    for i in range(60):
        end = 1_790_000_000 * 10**9 + i * 50 * MS
        for r in traces:
            start = end - rng.randint(1, 4) * MS // 2
            jitter = rng.randint(-20_000, 20_000) + (9 * MS if i == 30 and r == 5 else 0)
            traces[r].append(coll("dp[0-7]", i, start + true[r // 2], end - start + jitter))
    clock = analyze_parallelism(traces, {r: r // 2 for r in traces})["clock"]
    got = clock["offset_ns"]
    assert all(abs((got[n] - got[0]) - true[n]) < 50_000 for n in true)
    assert clock["residual_us"] < 50 and clock["samples"] == 60


def test_clock_offsets_chain_through_overlapping_groups():
    true = {0: 0, 1: 5 * MS, 2: -3 * MS}
    traces = {0: healthy("tp[0-1]", [0])[0], 1: healthy("tp[0-1]", [1], skew=true)[1] + healthy("dp[1-2]", [1], skew=true)[1], 2: healthy("dp[1-2]", [2], skew=true)[2]}
    off = analyze_parallelism(traces)["clock"]["offset_ns"]
    assert all(abs(off[r] - off[0] - true[r]) < 50 for r in true)


def test_late_rank_is_blamed_on_the_overloaded_expert():
    traces = healthy("ep[0-3]", range(4))
    for r in range(4):
        slow = traces[r][7]
        slow["step"] = 9
        slow["timestamp_ns"] += 30 * MS * (r == 2)
        slow["duration_ns"] = 32 * MS - 30 * MS * (r == 2)
        traces[r] += [telemetry("moe:expert_tokens", e, 1000 if e == 5 else 100, layer="layers.3.mlp", step=9) for e in range(8)]
    res = analyze_parallelism(traces, dict.fromkeys(range(4), 0))
    f = res["findings"][0]
    assert (f["cause"], f["late_rank"], f["waiting_ranks"]) == ("compute_skew", 2, [0, 1, 3])
    assert f["overloaded_expert"]["expert_id"] == 5 and f["overloaded_expert"]["layer"] == "layers.3.mlp"
    assert len(res["findings"]) == 1 and res["lost_ms_by_cause"] == {"compute_skew": 90.0}


def test_expert_is_not_blamed_when_another_rank_hosts_it():
    traces = healthy("ep[0-3]", range(4))
    traces[0][3]["timestamp_ns"] += 20 * MS
    traces[1] += [telemetry("moe:expert_tokens", e, 1000 if e == 5 else 100) for e in range(8)]
    f = analyze_parallelism(traces, dict.fromkeys(range(4), 0))["findings"][0]
    assert f["late_rank"] == 0 and f["overloaded_expert"] is None


def test_pipeline_bubble_and_backpressure_follow_the_edge():
    for late, cause in ((1, "pipeline_bubble"), (2, "pipeline_backpressure")):
        traces = {1: [], 2: []}
        for i in range(5):
            for r in traces:
                wait = 12 * MS if i == 2 else 0
                traces[r].append(coll("pp[0-3]/1>2", i, i * 100 * MS + wait * (r == late), MS + wait * (r != late), "SendRecv"))
        f, = analyze_parallelism(traces, {1: 0, 2: 0})["findings"]
        assert (f["cause"], f["late_rank"], f["lost_ms"], f["seq"]) == (cause, late, 12.0, 2)


def test_edges_between_unaligned_nodes_are_not_guessed():
    traces = {r: [coll("pp[0-1]/0>1", i, i * 100 * MS + r * 50 * MS, MS, "SendRecv") for i in range(5)] for r in range(2)}
    res = analyze_parallelism(traces)
    assert res["findings"] == [] and res["unaligned_comms"] == ["pp[0-1]/0>1"]


def test_network_stall_collects_rdma_counters_near_the_spike():
    traces = healthy("dp[0-3]", range(4))
    for r in range(4):
        traces[r][11]["duration_ns"] = 40 * MS
    spike = traces[1][11]["timestamp_ns"]
    traces[1] += [telemetry("ib:mlx5_0/1/port_xmit_wait", 0, 77, spike), telemetry("ib:mlx5_0/1/port_xmit_wait", 0, 5, spike - 10**10)]
    f, = analyze_parallelism(traces, dict.fromkeys(range(4), 0))["findings"]
    assert (f["cause"], f["seq"], f["ib_counters"]) == ("network_stall", 11, {"mlx5_0/1/port_xmit_wait": 77})


def test_incomplete_communicators_are_reported():
    traces = healthy("dp[0-1]", range(2))
    traces[1].pop()
    assert analyze_parallelism(traces)["incomplete_comms"] == ["dp[0-1]"]


class FakeGroup:
    def __init__(self, ranks, desc=""):
        self.ranks, self.group_desc = ranks, desc

    def allreduce(self, tensors):
        LOG.append(("allreduce", TRACKER._comm_stack()[-1]))

    alltoall = allreduce

    def send(self, tensors, dst, tag):
        LOG.append(("send", TRACKER._comm_stack()[-1]))

    def recv(self, tensors, src, tag):
        LOG.append(("recv", TRACKER._comm_stack()[-1]))


LOG: list = []
TRACKER = TorchTracker()


def test_collectives_are_tagged_by_group():
    dist = types.SimpleNamespace(
        ProcessGroup=type("Pg", (FakeGroup,), {}), get_rank=lambda: 5, get_world_size=lambda: 8, get_process_group_ranks=lambda pg: pg.ranks
    )
    plain = lambda ranks=None, group_desc=None: dist.ProcessGroup(ranks, group_desc or "undefined")
    dist.new_group = functools.wraps(plain)(lambda *a, **k: plain(*a, **k))
    CommTagger(TRACKER, dist).install()

    def coordinator(group_name):
        return dist.new_group([4, 5, 6, 7])

    LOG.clear()
    dist.new_group([4, 5], group_desc="TENSOR_MODEL_PARALLEL_GROUP").allreduce([])
    pp = coordinator("pp")
    pp.send([], 2, 0)
    pp.recv([], 0, 0)
    dist.new_group([1, 5]).alltoall([])
    dist.new_group([1, 5]).allreduce([])
    with TRACKER.comm("mine"):
        pp.allreduce([])
    assert [t for _, t in LOG] == ["tp[4-5]", "pp[4-7]/5>6", "pp[4-7]/4>5", "ep[1-5:4]", "pg[1-5:4]", "mine"]
    assert TRACKER._comm_stack() == [""]


class Ids(list):
    detach = flatten = lambda self: self
    shape = property(len)
    __add__ = lambda self, k: Ids(x + k for x in self)
    new_zeros = lambda self, n: Ids([0] * n)
    new_ones = lambda self, n: Ids([1] * n)

    def index_add_(self, _dim, idx, src):
        for i, v in zip(idx, src):
            self[i] += v
        return self

    def __getitem__(self, k):
        return Ids(list.__getitem__(self, k)) if isinstance(k, slice) else list.__getitem__(self, k)


def test_moe_layers_report_expert_counts(monkeypatch):
    router = types.ModuleType("megablocks.layers.router")
    router.LearnedRouter = type("LearnedRouter", (), {"args": types.SimpleNamespace(moe_num_experts=4), "forward": lambda self, x: ("probs", "w", x)})
    buffer = types.ModuleType("deep_ep.buffer")
    buffer.Buffer = type("Buffer", (), {"get_dispatch_layout": lambda self, topk_idx, group, num_experts: "layout"})
    monkeypatch.setitem(sys.modules, router.__name__, router)
    monkeypatch.setitem(sys.modules, buffer.__name__, buffer)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    tr, seen = TorchTracker(), []
    monkeypatch.setattr(tr.moe, "_emit", lambda kind, name, rows: seen.append((rows[0][3], rows[0][2], [r[5] for r in rows])))
    install_parallel_hooks(tr)
    with tr.step(7):
        assert router.LearnedRouter().forward(Ids([0, 3, 3, 1]))[0] == "probs"
        assert buffer.Buffer().get_dispatch_layout(Ids([-1, 2]), None, num_experts=3) == "layout"
        tr.record_moe_routing("mine", [5, 6])
    assert seen == [("moe.0", 7, [1, 1, 0, 2]), ("moe.0", 7, [0, 0, 1]), ("mine", 7, [5, 6])]


def test_rdma_counters_emit_only_increases(tmp_path):
    port = tmp_path / "mlx5_0/ports/1/hw_counters"
    port.mkdir(parents=True)
    (port / "out_of_sequence").write_text("5\n")
    (port / "lifespan").write_text("10\n")
    ib = IbPoller(str(tmp_path))
    assert ib.poll() == {}
    (port / "out_of_sequence").write_text("9\n")
    assert ib.poll() == {"ib:mlx5_0/1/out_of_sequence": 4} and ib.poll() == {}


@needs_gpu
def test_expert_counts_reach_the_log_without_becoming_kernels(tmp_path):
    app = tmp_path / "app.py"
    app.write_text(
        "from cuda_app import Gpu\nfrom cuproof.torch_hook import TorchTracker\n"
        "g, t = Gpu(), TorchTracker()\n"
        "with t.step(3):\n    t.record_moe_routing('layers.0.moe', [10, 0, 30])\n    g.scale()\ng.sync()\n"
    )
    log, trace = tmp_path / "t.cplog", tmp_path / "t.json"
    r = cli("run", "--mode", "record", "--parallelism", "--out", log, "--", sys.executable, app, PYTHONPATH=f"{ROOT}/python:{ROOT}/tests/python")
    assert r.returncode == 0, r.stderr
    kernels = read_events(str(log))
    moe = [e for e in read_events(str(log), telemetry=True) if e["kind"] == 2]
    assert [(e["kernel"], e["layer"], e["step"], e["stream_id"], e["duration_ns"]) for e in moe] == [("moe:expert_tokens", "layers.0.moe", 3, i, v) for i, v in enumerate((10, 0, 30))]
    assert abs(moe[0]["timestamp_ns"] - kernels[0]["timestamp_ns"]) < 10**9
    assert list(read_summary(str(log))["kernels"]) == [kernels[0]["kernel"]] and len(kernels) == 1
    assert cli("export", log, "--perfetto", trace).returncode == 0
    assert len(json.loads(trace.read_text())["traceEvents"]) == 1


@needs_gpu
def test_merging_keeps_communicator_tags(tmp_path):
    app = tmp_path / "app.py"
    app.write_text(
        "import sys\nfrom cuda_app import Gpu\nfrom cuproof.torch_hook import TorchTracker\n"
        "g, t = Gpu(), TorchTracker()\n"
        "for name in sys.argv[1:]:\n    with t.comm(name): g.scale()\ng.sync()\n"
    )
    logs = []
    for rank, names in enumerate((["tp[0-1]", "dp[0-1]"], ["warm", "dp[0-1]", "tp[0-1]"])):
        logs.append(tmp_path / f"{rank}.cplog")
        r = cli("run", "--mode", "record", "--out", logs[-1], "--", sys.executable, app, *names, RANK=str(rank), PYTHONPATH=f"{ROOT}/python:{ROOT}/tests/python")
        assert r.returncode == 0, r.stderr
    assert cli("merge", *logs, "--out", tmp_path / "m.cplog").returncode == 0
    events = read_events(str(tmp_path / "m.cplog"))
    assert [[e["comm_id"] for e in events if e["device_id"] == r] for r in range(2)] == [["tp[0-1]", "dp[0-1]"], ["warm", "dp[0-1]", "tp[0-1]"]]
    assert read_summary(str(tmp_path / "m.cplog"))["event_count"] == 5
