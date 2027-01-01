import json
import struct
import zlib

import pytest

from cuproof.gpu.compare_gpus import compare_gpus, project
from cuproof.gpu.verify import run_replay

from helpers import BUILD, cli, needs_gpu

HEADER = 144


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("bundle")
    b = tmp / "k.cprepro"
    r = cli("run", "--out", tmp / "c.cplog", "--capture-kernel", "*tune_setup*", "--capture-out", b, "--", BUILD / "tune_app", "setup")
    assert r.returncode == 0 and b.exists(), r.stderr
    return b


def rewrite(bundle, out, change):
    raw = bundle.read_bytes()
    head, body = bytearray(raw[:HEADER]), change(zlib.decompress(raw[HEADER:]))
    packed = zlib.compress(body)
    struct.pack_into("<QQ", head, 80, len(body), len(packed))
    out.write_bytes(bytes(head) + packed)
    return str(out)


def source_fields(body, arch, keep_ptx=True):
    name_at = body.rindex(b"NVIDIA ")
    name_len = struct.unpack_from("<Q", body, name_at - 8)[0]
    ptx_at = name_at + name_len
    return body[: name_at - 16] + struct.pack("<Q", arch) + body[name_at - 8 : ptx_at] + (body[ptx_at:] if keep_ptx else bytes(8))


@needs_gpu
def test_bundle_records_where_it_came_from(bundle):
    r = run_replay(str(bundle), trials=10, l2_flush=False, dtype="fp32")
    assert r["code"] == "sass" and r["source_sm_arch"] == r["sm_arch"] and r["source_gpu_name"] == r["gpu_name"]
    assert 0.3 < r["source_duration_ns"] / r["p50_ns"] < 3


@needs_gpu
def test_ptx_replay_matches_and_reports_the_compile(bundle):
    r = run_replay(str(bundle), trials=5, from_ptx=True, dtype="fp32")
    assert r["code"] == "ptx" and r["bitwise_match"] and r["max_abs_err"] == 0
    assert r["jit"]["compile_ms"] > 0 and r["jit"]["num_regs"] > 0 and "registers" in r["jit"]["log"]


@needs_gpu
def test_other_architecture_switches_to_ptx(bundle, tmp_path):
    b = rewrite(bundle, tmp_path / "other.cprepro", lambda body: source_fields(body, 80))
    r = run_replay(b, trials=3, dtype="fp32")
    assert r["source_sm_arch"] == 80 and r["code"] == "ptx" and r["bitwise_match"]


@needs_gpu
def test_missing_ptx_is_explained(bundle, tmp_path):
    b = rewrite(bundle, tmp_path / "bare.cprepro", lambda body: source_fields(body, 80, keep_ptx=False).replace(b"\x7fELF", b"\x7fBAD"))
    with pytest.raises(RuntimeError, match="only holds SM80 machine code and no PTX"):
        run_replay(b, trials=1)
    with pytest.raises(RuntimeError, match="holds no PTX"):
        run_replay(b, trials=1, from_ptx=True)


@needs_gpu
def test_compare_gpus_reports_each_device(bundle):
    r = cli("replay", "--compare-gpus", bundle, "--devices", "0,99", "--trials", 5, "--dtype", "fp32")
    good, bad = json.loads(r.stdout)["devices"]
    assert r.returncode == 1 and "device 99" in bad["error"]
    assert good["bitwise_match"] is True and good["speedup_vs_source_gpu"] > 0 and good["tflops_ratio"] == 1.0


def test_projection_between_two_gpus():
    res = {"device": 1, "gpu_name": "NVIDIA H100 80GB HBM3", "source_gpu_name": "NVIDIA A100-SXM4-80GB", "sm_arch": 90, "code": "ptx", "p50_ns": 500.0, "source_duration_ns": 1500, "has_ref": True, "redacted": False, "bitwise_match": False, "max_abs_err": 1e-6}
    p = project(res)
    assert p["speedup_vs_source_gpu"] == 3.0 and p["tflops_ratio"] == round(989 / 312, 3)
    assert p["bitwise_match"] is False and p["max_abs_err"] == 1e-6
    assert p["speedup_reliable"] is False and project({**res, "p50_ns": 2e5, "source_duration_ns": 6e5})["speedup_reliable"] is True
    assert project({**res, "source_duration_ns": 0})["speedup_vs_source_gpu"] is None
    assert project({**res, "redacted": True})["bitwise_match"] is None


def test_unreadable_device_is_reported(monkeypatch):
    def fail(*_a, **_k):
        raise RuntimeError("no such device")

    monkeypatch.setattr("cuproof.gpu.compare_gpus.run_replay", fail)
    assert compare_gpus("x", [3])["devices"] == [{"device": 3, "error": "no such device"}]
