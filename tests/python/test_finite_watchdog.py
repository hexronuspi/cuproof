import ctypes
import json
import os
import sys
import time
import types

import pytest

from cuda_app import Gpu
from cuproof.gpu.finite_watchdog import FiniteProbe, FiniteWatchdog
from cuproof.gpu.numerical import CheckpointManager
from cuproof.torch_hook import TorchTracker
from helpers import ROOT, cli, needs_gpu

FP32, FP16, BF16, E4M3, INT8, E5M2 = range(6)


@pytest.fixture(scope="module")
def gpu():
    return Gpu()


@pytest.fixture(scope="module")
def probe(gpu):
    return FiniteProbe()


def buffer(gpu, data: bytes) -> int:
    ptr = ctypes.c_uint64()
    gpu.call("cuMemAlloc_v2", ctypes.byref(ptr), ctypes.c_size_t(len(data)))
    gpu.call("cuMemcpyHtoD_v2", ptr, data, ctypes.c_size_t(len(data)))
    return ptr.value


def verdict(gpu, probe, data: bytes, dtype: int, offset=0, numel=None):
    size = {FP32: 4, FP16: 2, BF16: 2}.get(dtype, 1)
    ptr = buffer(gpu, data)
    probe.check("t", ptr + offset * size, len(data) // size - offset if numel is None else numel, dtype)
    gpu.sync()
    gpu.call("cuMemFree_v2", ctypes.c_uint64(ptr))
    return set(probe.poll())


@needs_gpu
@pytest.mark.parametrize("dtype,size,finite,bad", [
    (FP32, 4, [0x7F7FFFFF, 0xFF7FFFFF, 1, 0], [0x7F800000, 0xFF800000, 0x7FC00000, 0x7F800001]),
    (FP16, 2, [0x7BFF, 0xFBFF, 1], [0x7C00, 0xFC00, 0x7E01]),
    (BF16, 2, [0x7F7F, 0xFF7F, 1], [0x7F80, 0xFF80, 0x7FC0]),
    (E4M3, 1, [0x30, 0x7D, 0xFD, 0], [0x7F, 0xFF]),
    (E5M2, 1, [0x30, 0x7A, 0xFA, 0], [0x7C, 0xFC, 0x7D, 0x7F]),
])
def test_every_position_and_pattern(gpu, probe, dtype, size, finite, bad):
    clean = b"".join(v.to_bytes(size, "little") for v in finite) * 700
    n = len(clean) // size
    assert verdict(gpu, probe, clean, dtype) == set()
    for i, pattern in enumerate(bad * 3):
        at = [0, 1, n - 1, n // 2 + i, 15, 16, 17][i % 7]
        data = clean[: at * size] + pattern.to_bytes(size, "little") + clean[(at + 1) * size :]
        assert verdict(gpu, probe, data, dtype) == {"non_finite"}, (hex(pattern), at)


@needs_gpu
def test_all_fp8_codes_match_their_definition(gpu, probe):
    for code in range(256):
        m = code & 0x7F
        e4 = {k for k, hit in {"non_finite": m == 0x7F, "saturated": m == 0x7E, "underflow": 0 < m < 8}.items() if hit}
        e5 = {k for k, hit in {"non_finite": m >= 0x7C, "saturated": m == 0x7B, "underflow": 0 < m < 4}.items() if hit}
        data = bytes([0x30] * 37 + [code] + [0xB0] * 11)
        assert verdict(gpu, probe, data, E4M3) == e4 and verdict(gpu, probe, data, E5M2) == e5, hex(code)


@needs_gpu
def test_neighbours_outside_the_tensor_are_ignored(gpu, probe):
    nan = b"\x00\x00\xc0\x7f"
    for offset in range(1, 6):
        for numel in (1, 2, 3, 4, 5, 9):
            data = nan * offset + b"\0" * 4 * numel + nan * 8
            assert verdict(gpu, probe, data, FP32, offset, numel) == set()
            assert verdict(gpu, probe, data, FP32, offset, numel + 1) == {"non_finite"}


@needs_gpu
def test_first_bad_tensor_names_the_layer_and_the_flag_resets(gpu, probe):
    good, bad = buffer(gpu, b"\0" * 4096), buffer(gpu, b"\xff" * 4096)
    for name, ptr in (("embed", good), ("h.3.mlp", bad), ("h.4.attn", bad)):
        probe.check(name, ptr, 1024, FP32)
    gpu.sync()
    assert probe.poll() == {"non_finite": "h.3.mlp"} and probe.poll() == {}


@needs_gpu
def test_unknown_dtypes_are_refused(gpu, probe):
    with pytest.raises(RuntimeError, match="finite probe failed on x"):
        probe.check("x", 4096, 4, 99)


@needs_gpu
def test_probing_never_waits_for_the_stream(gpu, probe):
    bad = buffer(gpu, b"\xff" * 4096)
    probe.check("warmup", bad, 1024, FP32)
    gpu.sync()
    probe.poll()
    hold = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: time.sleep(0.5))
    gpu.call("cuLaunchHostFunc", None, hold, None)
    t0 = time.monotonic()
    for i in range(100):
        probe.check(f"l{i}", bad, 1024, FP32)
    assert probe.poll() == {}
    assert time.monotonic() - t0 < 0.2
    gpu.sync()
    assert probe.poll() == {"non_finite": "l0"}


class Tensor:
    is_cuda, dtype, device = True, "torch.float32", types.SimpleNamespace(index=0)

    def __init__(self, ptr):
        self.ptr = ptr

    detach = contiguous = lambda self: self
    numel = lambda self: 1024
    data_ptr = lambda self: self.ptr


class Module:
    def __init__(self, out=None, **kids):
        self.out, self.kids = out, kids

    children = lambda self: iter(self.kids.values())
    named_modules = lambda self: [("", self), *self.kids.items()]
    named_parameters = lambda self: []


@needs_gpu
def test_watchdog_reports_layer_step_checkpoint_and_loss_rule(gpu, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(cuda_stream=0))))
    good, bad = Tensor(buffer(gpu, b"\0" * 4096)), Tensor(buffer(gpu, b"\xff" * 4096))
    ckpt = CheckpointManager(str(tmp_path / "c"))
    monkeypatch.delitem(sys.modules, "torch")
    ckpt.save(2, {"x": 1})
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(cuda_stream=0))))
    tr, losses, seen = TorchTracker(str(tmp_path / "out")), [], []
    monkeypatch.setattr(tr, "report_loss", lambda step, loss: losses.append((step, loss)))
    w = FiniteWatchdog(tr, every=2, checkpoints=None, on_nan=seen.append)
    model = Module(good, a=Module(good), b=Module(good))
    for step in range(1, 7):
        model.kids["b"].out = bad if step >= 3 else good
        with tr.step(step):
            w._enter(model, ())
            for m in model.kids.values():
                w._enter(m, ())
                w._leave(m, (), m.out)
            w._leave(model, (), model.out)
            gpu.sync()
    w.poll()
    assert w.event["module"] == "b" and w.event["detected_at_step"] == 5 and len(seen) == len(tr.nan_events) == 1
    assert losses[0][0] == 5 and losses[0][1] != losses[0][1]
    assert json.loads((tmp_path / "out/nan_watchdog.json").read_text())["event"]["module"] == "b"


@needs_gpu
def test_capture_follows_on_the_next_pass_through_the_bad_layer(tmp_path):
    app = tmp_path / "app.py"
    app.write_text(
        "import sys\nfrom test_finite_watchdog import *\nfrom test_finite_watchdog import Module as M\n"
        "sys.modules['torch'] = types.SimpleNamespace(cuda=types.SimpleNamespace(current_stream=lambda _d: types.SimpleNamespace(cuda_stream=0)))\n"
        "g, tr = Gpu(), TorchTracker()\nbad = Tensor(buffer(g, b'\\xff' * 4096))\n"
        f"w = FiniteWatchdog(tr, capture_out={str(tmp_path / 'bad.cprepro')!r})\nmodel = M(a=M())\n"
        "for step in range(1, 5):\n"
        "    with tr.step(step):\n"
        "        w._enter(model, ()); w._enter(model.kids['a'], ())\n"
        "        g.scale(); g.sync()\n"
        "        w._leave(model.kids['a'], (), bad); w._leave(model, (), None)\n        g.sync()\n"
        "print(w.event['module'], w.event['capture_bundle'])\n"
    )
    rules = tmp_path / "rules.py"
    rules.write_text("import cuproof\n@cuproof.rule(when=cuproof.nan_detected())\ndef r(ev, ctx): ctx.emit_report(nan=1)\n")
    r = cli("run", "--mode", "record", "--rules", rules, "--report", tmp_path / "r.json", "--out", tmp_path / "t.cplog", "--", sys.executable, app, PYTHONPATH=f"{ROOT}/python:{ROOT}/tests/python")
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "bad.cprepro").exists() and r.stdout.split()[0] == "a"
    assert json.loads((tmp_path / "r.json").read_text())["reports"]
    rep = json.loads(cli("replay", tmp_path / "bad.cprepro").stdout)
    assert "scale_kernel" in rep["kernel"]
