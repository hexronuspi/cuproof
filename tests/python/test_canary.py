import http.server
import json
import subprocess
import sys
import threading

import pytest

from cuproof.gpu import canary, numerical
from cuproof.gpu.canary import EXIT_CORRUPT, GpuCorruptionError, run_canary, tainted_gpus
from cuproof.gpu.numerical import CheckpointManager
from helpers import BUILD, ROOT, cli, needs_gpu


@pytest.fixture
def receiver():
    got = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        log_message = lambda *_: None

    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/", got
    srv.shutdown()


@needs_gpu
def test_golden_hashes_are_exact_arithmetic():
    out = subprocess.check_output([BUILD / "cuproof-canary", "--print-golden"], text=True)
    assert [line.split()[2] for line in out.splitlines()] == ["1"] * 4


@needs_gpu
def test_healthy_gpu_is_clean_every_round(tmp_path):
    res = run_canary(rounds=20, taint_file=tmp_path / "t.json")
    assert res["status"] == "CLEAN" and not (tmp_path / "t.json").exists()
    assert {c["result"] for g in res["gpus"] for c in g["checks"]} <= {"OK", "UNSUPPORTED"}


@needs_gpu
@pytest.mark.parametrize("fault", ["fp16", "bf16", "fp8_e4m3", "vector"])
def test_one_flipped_bit_is_caught_and_taints_the_gpu(tmp_path, fault):
    res = run_canary(taint_file=tmp_path / "t.json", simulate_fault=fault)
    gpu = res["gpus"][0]
    assert res["status"] == "CORRUPT" and [c["name"] for c in gpu["checks"] if c["result"] == "MISMATCH"] == [fault]
    assert len(gpu["bad_sms"]) == (fault == "vector")
    assert list(tainted_gpus(tmp_path / "t.json")) == [gpu["uuid"]]


@needs_gpu
def test_daemon_alerts_exits_and_stays_drained(tmp_path, receiver):
    url, got = receiver
    taint = tmp_path / "t.json"
    r = cli("canary", "--every-s", 3600, "--webhook", url, "--taint-file", taint, "--simulate-fault", "bf16")
    assert r.returncode == EXIT_CORRUPT and "CRITICAL" in r.stderr
    assert got[0]["severity"] == "CRITICAL" and got[0]["gpus"][0]["uuid"] in tainted_gpus(taint)
    again = cli("canary", "--every-s", 3600, "--taint-file", taint)
    assert again.returncode == EXIT_CORRUPT and json.loads(again.stdout)["status"] == "CLEAN"
    taint.unlink()
    assert cli("canary", "--taint-file", taint).returncode == 0


def test_broken_canary_is_an_error_not_a_verdict(monkeypatch, tmp_path):
    exe = tmp_path / "cuproof-canary"
    exe.write_text("#!/bin/sh\necho boom >&2\nexit 2\n")
    exe.chmod(0o755)
    monkeypatch.setattr(canary, "find_lib", lambda _: exe)
    res = run_canary(taint_file=tmp_path / "t.json")
    assert (res["status"], res["error"]) == ("ERROR", "boom") and not (tmp_path / "t.json").exists()


def test_checkpoints_are_not_written_by_a_corrupt_gpu(monkeypatch, tmp_path):
    verdict = {"status": "CLEAN", "gpus": []}
    monkeypatch.setattr(numerical, "run_canary", lambda: verdict)
    ckpt = CheckpointManager(str(tmp_path), canary=True)
    ckpt.save(1, {"x": 1})
    verdict["status"] = "CORRUPT"
    with pytest.raises(GpuCorruptionError, match="step 2 was not saved"):
        ckpt.save(2, {"x": 2})
    assert ckpt.latest_before(9) == (1, {"x": 1})


@needs_gpu
def test_idle_gap_triggers_one_canary(tmp_path):
    app = tmp_path / "app.py"
    app.write_text("import time\nfrom cuda_app import Gpu\ng = Gpu()\nfor _ in range(50): g.scale()\ng.sync()\ntime.sleep(4)\n")
    rep = tmp_path / "r.json"
    r = cli("run", "--canary-idle-s", 60, "--report", rep, "--out", tmp_path / "t.cplog", "--", sys.executable, app, PYTHONPATH=f"{ROOT}/python:{ROOT}/tests/python")
    assert r.returncode == 0, r.stderr
    assert [x["canary"] for x in json.loads(rep.read_text())["reports"]] == ["CLEAN"]
