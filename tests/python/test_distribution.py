import base64
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest

from cuproof.integrations import webhook
from cuproof.integrations.metrics import render_prometheus
from helpers import BUILD, FAULT, ROOT, needs_gpu

POD = {
    "metadata": {"labels": {webhook.LABEL: "true"}},
    "spec": {
        "containers": [
            {"name": "log", "image": "l"},
            {
                "name": "llm",
                "image": "vllm",
                "env": [{"name": "PYTHONPATH", "value": "/app"}, {"name": "CUPROOF_SHM", "value": "old"}],
                "resources": {"limits": {"nvidia.com/gpu": 1}},
                "securityContext": {"runAsUser": 1000, "privileged": True},
            },
        ],
        "initContainers": [{"name": "download", "image": "d"}],
    },
}


def _get(url, data=None, context=None):
    try:
        with urllib.request.urlopen(url, data, timeout=5, context=context) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_inject_wires_library_sidecar_and_shared_memory():
    pod = copy.deepcopy(POD)
    pod["metadata"]["annotations"] = {webhook.SERVING: "true"}
    out = webhook.inject(pod, "img")
    log, app = out["spec"]["containers"]
    env = {e["name"]: e["value"] for e in app["env"]}
    assert log == POD["spec"]["containers"][0]
    assert len(env) == len(app["env"]) and env["CUPROOF_SHM"] == "/cuproof-agent"
    assert env["CUDA_INJECTION64_PATH"] == "/cuproof/libcuproof_inject.so" and env["PYTHONPATH"].endswith(":/app")
    assert env["CUPROOF_SERVING_OUT"]
    names = [c["name"] for c in out["spec"]["initContainers"]]
    assert names == ["cuproof-install", "cuproof-agent", "download"]
    agent = out["spec"]["initContainers"][1]
    assert agent["restartPolicy"] == "Always" and agent["securityContext"]["runAsUser"] == 1000
    assert "privileged" not in agent["securityContext"]
    shm = next(v for v in out["spec"]["volumes"] if v["name"] == "cuproof-shm")
    assert shm["emptyDir"]["medium"] == "Memory"
    for c in (app, agent):
        assert {m["mountPath"] for m in c["volumeMounts"]} == {"/dev/shm", "/cuproof"}
    assert webhook.inject(copy.deepcopy(out), "img") == out


def test_existing_shm_volume_is_reused():
    pod = copy.deepcopy(POD)
    pod["spec"]["containers"][1]["volumeMounts"] = [{"name": "dshm", "mountPath": "/dev/shm"}]
    out = webhook.inject(pod, "img")
    assert [m["name"] for m in out["spec"]["containers"][1]["volumeMounts"]] == ["dshm", "cuproof-lib"]
    assert out["spec"]["initContainers"][1]["volumeMounts"][1]["name"] == "dshm"
    assert [v["name"] for v in out["spec"]["volumes"]] == ["cuproof-lib"]


@pytest.mark.parametrize("change", ["label", "gpu"])
def test_other_pods_are_left_alone(change):
    pod = copy.deepcopy(POD)
    if change == "label":
        pod["metadata"]["labels"] = {}
    else:
        del pod["spec"]["containers"][1]["resources"]
    resp = webhook.review({"request": {"uid": "u", "object": pod}}, "img")["response"]
    assert resp == {"uid": "u", "allowed": True}


@pytest.mark.skipif(not shutil.which("openssl"), reason="needs openssl")
def test_webhook_answers_over_tls(tmp_path):
    crt, key = tmp_path / "c.pem", tmp_path / "k.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", crt, "-days", "2",
         "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"], check=True, capture_output=True)
    p = subprocess.Popen([sys.executable, "-m", "cuproof.cli", "webhook", "--image", "img", "--cert", crt, "--key", key, "--port", "18443"],
                         env={**os.environ, "PYTHONPATH": str(ROOT / "python")})
    try:
        ctx, url = ssl.create_default_context(cafile=str(crt)), "https://localhost:18443"
        for _ in range(100):
            try:
                assert _get(f"{url}/healthz", context=ctx)[0] == 200
                break
            except urllib.error.URLError:
                time.sleep(0.05)
        code, body = _get(f"{url}/mutate", json.dumps({"request": {"uid": "7", "object": POD}}).encode(), ctx)
        resp = json.loads(body)["response"]
        patch = {x["path"]: x["value"] for x in json.loads(base64.b64decode(resp["patch"]))}
        assert code == 200 and resp["uid"] == "7" and patch["/spec"]["initContainers"][1]["name"] == "cuproof-agent"
        assert _get(f"{url}/mutate", b"not json", ctx)[0] == 400
        assert _get(f"{url}/other", b"{}", ctx)[0] == 400
    finally:
        p.kill()
        p.wait()


@needs_gpu
def test_agent_serves_live_metrics_for_an_injected_process(tmp_path):
    shm = f"/cuproof-test-{os.getpid()}"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "python"), "CUPROOF_SHM": shm}
    agent = subprocess.Popen([sys.executable, "-m", "cuproof.cli", "agent", "--out", tmp_path / "a.cplog", "--port", "19464",
                              "--listen", "127.0.0.1", "--snapshot-interval-s", "0.2"], env=env)
    url = "http://127.0.0.1:19464/metrics"
    try:
        for _ in range(100):
            try:
                assert _get(url)[0] == 200
                break
            except urllib.error.URLError:
                time.sleep(0.05)
        app = {**env, "CUDA_INJECTION64_PATH": str(BUILD / "libcuproof_inject.so"), "CUPROOF_MULTI_PROC": "1"}
        for _ in range(2):
            subprocess.run([FAULT, "work", "5"], env=app, check=True, timeout=30)
        for _ in range(50):
            text = _get(url)[1].decode()
            if "cuproof_kernel_count{" in text and text.count("} 10") == 1:
                break
            time.sleep(0.1)
        assert 'name="work_kernel' in text and "} 10" in text, text
    finally:
        agent.send_signal(signal.SIGTERM)
        assert agent.wait(20) == 0
    assert not list(Path("/dev/shm").glob(shm[1:] + "*"))


def test_metrics_render_without_data():
    assert "cuproof_event_count 0" in render_prometheus({})


def test_built_wheel_is_self_contained():
    wheels = sorted((ROOT / "dist").glob("cuproof-*manylinux_2_28_x86_64.whl"))
    if not wheels:
        pytest.skip("run packaging/build_wheel.sh first")
    import tempfile
    import zipfile

    with tempfile.TemporaryDirectory() as d:
        zipfile.ZipFile(wheels[-1]).extractall(d)
        pkg = Path(d) / "cuproof"
        dyn = subprocess.run(["readelf", "-d", pkg / "libcuproof_worker.so"], capture_output=True, text=True, check=True).stdout
        assert "libcrypto" not in dyn and "libz." not in dyn
        for exe in ("cuproof-calibrate", "cuproof-stats"):
            fat = subprocess.run(["cuobjdump", "-lelf", "-lptx", pkg / exe], capture_output=True, text=True).stdout
            for want in ("sm_80.ptx", *(f"sm_{a}.cubin" for a in (80, 86, 89, 90, 100, 120))):
                assert want in fat, (exe, want)
