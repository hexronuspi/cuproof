import json
from math import prod

import pytest

from cuproof.gpu import autotune as at
from cuproof.gpu.verify import run_replay

from helpers import BUILD, cli, needs_gpu

LAUNCH = {"kernel": "k", "is_graph": False, "block": [64, 1, 1], "grid": [96, 1, 1], "cluster": [1, 1, 1], "smem_bytes": 4096, "static_smem_bytes": 0, "max_smem_bytes": 6000, "max_threads_per_block": 1024, "sm_arch": 90}


def test_block_sizes_keep_the_thread_count():
    found = at.block_configs(LAUNCH)
    assert [c["block"][0] for c in found] == [32, 96, 128, 192, 256, 384, 512, 768, 1024]
    assert all(c["block"][0] * c["grid"][0] == 64 * 96 for c in found)
    assert max(c["block"][0] for c in at.block_configs({**LAUNCH, "max_threads_per_block": 400})) == 384


def test_block_sizes_keep_each_axis_and_the_cluster():
    d = {**LAUNCH, "block": [16, 16, 1], "grid": [8, 4, 1], "cluster": [2, 1, 1]}
    found = at.block_configs(d)
    assert found and d["block"] not in [c["block"] for c in found]
    for c in found:
        assert [b * g for b, g in zip(c["block"], c["grid"])] == [128, 64, 1]
        assert prod(c["block"]) % 32 == 0 and prod(c["block"]) <= 1024 and c["grid"][0] % 2 == 0


def test_shared_memory_and_cluster_sweeps_respect_the_device():
    assert [c["smem_bytes"] for c in at.smem_configs(LAUNCH)] == [1024, 2048, 3072]
    assert at.smem_configs({**LAUNCH, "smem_bytes": 0}) == []
    assert [c["cluster"][0] for c in at.cluster_configs({**LAUNCH, "grid": [12, 1, 1]})] == [2, 4]
    assert at.cluster_configs({**LAUNCH, "sm_arch": 89}) == []


def _fake(monkeypatch, cost, broken=()):
    calls = []

    def replay(_bundle, describe=False, trials=20, dtype="bytes", **kw):
        if describe:
            return LAUNCH
        calls.append((trials, kw))
        block = int(kw.get("override_block", "64").split(",")[0])
        if block in broken:
            raise RuntimeError("launch failed")
        t = [cost(block) + i for i in range(trials)]
        return {"redacted": False, "has_ref": True, "dtype": dtype, "bitwise_match": block != 1024, "max_abs_err": 0.0, "has_nan": None, "p50_ns": t[len(t) // 2], "times_ns": t}

    monkeypatch.setattr(at, "run_replay", replay)
    monkeypatch.setattr("cuproof.gpu.verify.run_replay", replay)
    return calls


def test_two_stages_rank_the_proven_winner_first(monkeypatch):
    calls = _fake(monkeypatch, lambda b: 1e6 / b, broken=(96,))
    res = at.autotune("x", top=3)
    assert {r["status"] for r in res["pruned"]} == {"FAILED", "WRONG_OUTPUT"}
    best = res["ranking"][0]
    assert best["config"]["block"] == [768, 1, 1] and best["verify"]["status"] == "CONFIRMED"
    assert "-block = [64, 1, 1]" in best["diff"] and "+block = [768, 1, 1]" in best["diff"]
    assert len(res["ranking"]) == 3 and best["diff"] in at.format_report(res)
    assert all(kw["l2_flush"] is False for n, kw in calls if n == 3) and any(n == 5 and "l2_flush" not in kw for n, kw in calls)


def test_no_gain_is_not_reported_as_one(monkeypatch):
    _fake(monkeypatch, lambda b: 1e6)
    res = at.autotune("x")
    assert {r["verify"]["status"] for r in res["ranking"]} == {"NO_EFFECT"}
    assert "No configuration was proven faster" in at.format_report(res)


def test_ties_go_to_the_smallest_change(monkeypatch):
    _fake(monkeypatch, lambda b: 1e6 / min(b, 256))
    best = at.autotune("x")["ranking"][0]
    assert best["verify"]["status"] == "CONFIRMED" and set(best["config"]) == {"block", "grid"}


def _capture(tmp, mode):
    b = tmp / "k.cprepro"
    r = cli("run", "--out", tmp / "c.cplog", "--capture-kernel", "*tune_*", "--capture-out", b, "--", BUILD / "tune_app", mode)
    assert r.returncode == 0 and b.exists(), r.stderr
    return b


@needs_gpu
def test_finds_a_faster_block_size_on_the_gpu(tmp_path):
    b = _capture(tmp_path, "setup")
    r = cli("autotune", b, "--dtype", "fp32", "--top", 3, "--json", timeout=110)
    assert r.returncode == 0, r.stderr
    best = json.loads(r.stdout)["ranking"][0]
    assert best["config"]["block"][0] > 32 and best["verify"]["ci95_low_pct"] > 0 and best["verify"]["max_abs_err"] == 0


@needs_gpu
def test_configurations_that_change_the_result_are_dropped(tmp_path):
    b = _capture(tmp_path, "dependent")
    r = cli("autotune", b, "--dtype", "fp32", "--top", 2, "--json", timeout=110)
    res = json.loads(r.stdout)
    blocks = [p for p in res["pruned"] if "block" in p["config"]]
    assert blocks and {p["status"] for p in blocks} == {"WRONG_OUTPUT"}
    assert not any("block" in x["config"] for x in res["ranking"])


@needs_gpu
def test_replay_can_swap_the_module(tmp_path):
    b = _capture(tmp_path, "setup")
    assert run_replay(str(b), describe=True)["max_threads_per_block"] >= 1024
    with pytest.raises(RuntimeError, match="cannot read module"):
        run_replay(str(b), module=str(tmp_path / "none"))


def test_option_errors(tmp_path):
    assert "--atol needs --dtype" in cli("autotune", "x", "--atol", 1).stderr
    assert "together" in cli("autotune", "x", "--triton", "a.py:k").stderr
    (tmp_path / "s.json").write_text('{"signature": {}}')
    assert "lacks extent, sweep" in cli("autotune", "x", "--triton", "a.py:k", "--triton-spec", tmp_path / "s.json").stderr
