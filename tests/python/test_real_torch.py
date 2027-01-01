import json
import sys

import pytest

from cuproof.core.native import read_events, read_summary
from helpers import ROOT, cli

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA build of torch")
MIB = 1 << 20


def run(tmp_path, body, *flags, **env):
    app, log = tmp_path / "app.py", tmp_path / "t.cplog"
    app.write_text("import json, os, torch\nimport torch.nn as nn\nfrom cuproof.torch_hook import TorchTracker\n" + body)
    r = cli("run", "--mode", "record", "--report", tmp_path / "r.json", "--out", log, *flags, "--", sys.executable, app, timeout=120, PYTHONPATH=str(ROOT / "python"), **env)
    return r, str(log)


def test_collectives_carry_group_tags(tmp_path):
    r, _ = run(tmp_path, """
import torch.distributed as dist, torch.multiprocessing as mp
def work(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    t = TorchTracker().hook_parallelism()
    seen, comm = [], t.comm
    t.comm = lambda name: (seen.append(name), comm(name))[1]
    tp = dist.new_group([0, 1], group_desc="TENSOR_MODEL_PARALLEL_GROUP")
    x = torch.ones(2)
    dist.all_reduce(x, group=tp)
    dist.all_reduce(x)
    dist.send(x, 1) if rank == 0 else dist.recv(x, 0)
    if rank == 0: print(json.dumps(seen))
    dist.destroy_process_group()
if __name__ == "__main__":
    mp.spawn(work, args=(os.environ["RDZV"],), nprocs=2)
""", RDZV=str(tmp_path / "rdzv"))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == ["tp[0-1]", "pg[0-1]", "pp[0-1]/0>1"]


def test_expert_counts_from_gpu_tensors(tmp_path):
    r, log = run(tmp_path, """
t = TorchTracker()
with t.step(5):
    t.moe.record_indices("h.0.moe", torch.tensor([[0, 2], [2, -1]], device="cuda"), 4, 5)
    t.record_moe_routing("h.1.moe", torch.tensor([7, 9], device="cuda"))
t.moe.drain(True)
""")
    assert r.returncode == 0, r.stderr
    rows = [(e["layer"], e["step"], e["stream_id"], e["duration_ns"]) for e in read_events(log, telemetry=True) if e["kernel"] == "moe:expert_tokens"]
    assert rows == [("h.0.moe", 5, 0, 1), ("h.0.moe", 5, 1, 0), ("h.0.moe", 5, 2, 2), ("h.0.moe", 5, 3, 0), ("h.1.moe", 5, 0, 7), ("h.1.moe", 5, 1, 9)]


def test_out_of_memory_report_names_layers_and_lines(tmp_path):
    r, _ = run(tmp_path, """
t = TorchTracker(memory=True)
class Hold(nn.Module):
    def __init__(self, mb): super().__init__(); self.mb = mb
    def forward(self, x):
        self.buf = torch.empty(self.mb << 20, dtype=torch.uint8, device="cuda")
        return x
model = nn.ModuleDict({"attn": Hold(8), "mlp": Hold(32), "head": Hold(1 << 20)})
t.register_model(model)
with t.step(3):
    model["attn"](1); model["mlp"](1)
    del model["attn"].buf
    try: model["head"](1)
    except torch.OutOfMemoryError: print("oom")
""")
    assert r.returncode == 0 and r.stdout == "oom\n", r.stderr
    rep = json.loads((tmp_path / "t.cplog.oom_report.json").read_text())
    assert (rep["granularity"], rep["requested_bytes"], rep["layer"], rep["step"]) == ("tensor", 1 << 40, "head", 3)
    assert [(b["layer"], b["bytes"], b["step"]) for b in rep["top"]] == [("mlp", 32 * MIB, 3)] and rep["top"][0]["source"].endswith("app.py:9")
    assert max(b for _, b in rep["timeline"]["allocated"]) == 40 * MIB


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_watchdog_names_the_first_bad_layer(tmp_path, dtype):
    r, _ = run(tmp_path, f"""
class Break(nn.Module):
    on = False
    def forward(self, x): return x / 0 if self.on else x
model = nn.Sequential(nn.Linear(64, 64), Break(), nn.Linear(64, 64)).to("cuda", torch.{dtype})
t = TorchTracker().watch_finite(every=2)
for step in range(8):
    model[1].on = step >= 3
    with t.step(step): model(torch.ones(8, 64, device="cuda", dtype=torch.{dtype}))
    torch.cuda.synchronize()
t.finite.poll()
print(json.dumps(t.finite.event))
""")
    assert r.returncode == 0, r.stderr
    ev = json.loads(r.stdout)
    assert ev["module"] == "1" and ev["detected_at_step"] in (4, 5, 6)


def test_run_flag_watches_an_unmodified_training_script(tmp_path):
    r, log = run(tmp_path, """
model = nn.Sequential(nn.Linear(16, 16), nn.Linear(16, 1)).cuda()
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for step in range(6):
    loss = model(torch.ones(4, 16, device="cuda")).sum() * (float("inf") if step == 3 else 1.0)
    opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize()
""", "--nan-probe-every", 1)
    assert r.returncode == 0, r.stderr
    ev = json.loads((tmp_path / "t.cplog.nan/nan_watchdog.json").read_text())["event"]
    assert ev["module"].endswith(".grad")
    assert any("check_finite" in k for k in read_summary(log)["kernels"])


def test_triton_recompile_is_tuned_and_swapped_in(tmp_path):
    pytest.importorskip("triton")
    from cuproof.gpu.autotune import autotune

    (tmp_path / "kernels.py").write_text("""
import triton, triton.language as tl
@triton.jit
def smooth(x, y, n, BLOCK_N: tl.constexpr):
    off = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = off < n
    v = tl.load(x + off, mask=mask, other=0.0)
    for _ in range(64): v = v * 0.5 + 1.0
    tl.store(y + off, v, mask=mask)
""")
    n, bundle = 1 << 20, tmp_path / "k.cprepro"
    r, _ = run(tmp_path, f"""
import sys; sys.path.insert(0, {str(tmp_path)!r})
from kernels import smooth
x = torch.arange({n}, device="cuda", dtype=torch.float32); y = torch.zeros_like(x)
for _ in range(3): smooth[(({n} + 31) // 32,)](x, y, {n}, BLOCK_N=32, num_warps=1)
torch.cuda.synchronize()
""", "--capture-kernel", "*smooth*", "--capture-out", bundle)
    assert r.returncode == 0 and bundle.exists(), r.stderr
    spec = {"signature": {"x": "*fp32", "y": "*fp32", "n": "i32"}, "extent": {"BLOCK_N": n}, "sweep": {"BLOCK_N": [64, 1024], "num_warps": [1, 4]}}
    res = autotune(str(bundle), dtype="fp32", top=2, triton=f"{tmp_path}/kernels.py:smooth", triton_spec=spec)
    assert res["tried"] == 4 and res["ranking"], res["pruned"]
    best = res["ranking"][0]
    assert best["verify"]["status"] == "CONFIRMED" and best["verify"]["max_abs_err"] == 0 and "+BLOCK_N = " in best["diff"]
