import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import ssl

LABEL = "cuproof.dev/inject"
SERVING, TARGET = "cuproof.dev/serving", "cuproof.dev/container"
_LIB, _SHM = "cuproof-lib", "cuproof-shm"
_MOUNTS = [{"name": _LIB, "mountPath": "/cuproof"}, {"name": _SHM, "mountPath": "/dev/shm"}]


def _target(pod: dict) -> dict | None:
    want = (pod.get("metadata") or {}).get("annotations") or {}
    want = want.get(TARGET)
    for c in (pod.get("spec") or {}).get("containers") or []:
        gpus = ((c.get("resources") or {}).get("limits") or {}).get("nvidia.com/gpu")
        if c["name"] == want or (not want and gpus):
            return c
    return None


def inject(pod: dict, image: str, shm_size: str = "8Gi") -> dict:
    meta, spec = pod.setdefault("metadata", {}), pod["spec"]
    app = _target(pod)
    if (meta.get("labels") or {}).get(LABEL) != "true" or app is None or any(v["name"] == _LIB for v in spec.get("volumes") or []):
        return pod
    env = app.setdefault("env", [])
    values = {
        "CUDA_INJECTION64_PATH": "/cuproof/libcuproof_inject.so",
        "CUPROOF_SHM": "/cuproof-agent",
        "CUPROOF_MULTI_PROC": "1",
        "CUPROOF_SHM_SHARED": "1",
    }
    if (meta.get("annotations") or {}).get(SERVING) == "true":
        prev = next((e.get("value", "") for e in env if e["name"] == "PYTHONPATH"), "")
        values["CUPROOF_SERVING_OUT"] = "/cuproof/out/spans.json"
        values["PYTHONPATH"] = ":".join(x for x in ("/cuproof/py/cuproof/autohook", "/cuproof/py", prev) if x)
    env[:] = [e for e in env if e["name"] not in values] + [{"name": k, "value": v} for k, v in values.items()]
    mounts = app.setdefault("volumeMounts", [])
    shm = next((m["name"] for m in mounts if m["mountPath"] == "/dev/shm"), None)
    app_mounts = [m for m in _MOUNTS if not (shm and m["name"] == _SHM)]
    mounts += app_mounts
    side_mounts = [_MOUNTS[0], {"name": shm or _SHM, "mountPath": "/dev/shm"}]
    pod_sc = spec.get("securityContext") or {}
    app_sc = app.get("securityContext") or {}
    merged_sc = {**pod_sc, **app_sc}
    security = {
        "allowPrivilegeEscalation": False,
        "capabilities": {"drop": ["ALL"]},
        **{k: v for k, v in merged_sc.items() if k in ("runAsUser", "runAsGroup", "runAsNonRoot")},
    }
    common = {"image": image, "securityContext": security, "volumeMounts": side_mounts}
    spec.setdefault("volumes", []).append({"name": _LIB, "emptyDir": {}})
    if not shm:
        spec["volumes"].append({"name": _SHM, "emptyDir": {"medium": "Memory", "sizeLimit": shm_size}})
    spec["initContainers"] = [
        {"name": "cuproof-install", "command": ["cuproof-install", "/cuproof"], **common},
        {
            "name": "cuproof-agent",
            "restartPolicy": "Always",
            "args": ["agent", "--out", "/cuproof/out/live.cplog"],
            "env": [
                {"name": "CUPROOF_SHM", "value": "/cuproof-agent"},
                {"name": "CUPROOF_SHM_SHARED", "value": "1"},
                {"name": "CUPROOF_SIGNING_KEY", "value": "/cuproof/out/signing_key.pem"},
            ],
            "ports": [{"name": "cuproof-metrics", "containerPort": 9464}],
            "startupProbe": {"httpGet": {"path": "/metrics", "port": 9464}, "periodSeconds": 1, "failureThreshold": 60},
            **common,
        },
        *(spec.get("initContainers") or []),
    ]
    meta.setdefault("annotations", {}).update({"prometheus.io/scrape": "true", "prometheus.io/port": "9464"})
    return pod


def review(body: dict, image: str) -> dict:
    req = body["request"]
    old = req["object"]
    new = inject(json.loads(json.dumps(old)), image)
    resp = {"uid": req["uid"], "allowed": True}
    patch = [{"op": "add", "path": f"/{k}", "value": new[k]} for k in ("metadata", "spec") if new[k] != old.get(k)]
    if patch:
        resp |= {"patchType": "JSONPatch", "patch": base64.b64encode(json.dumps(patch).encode()).decode()}
    return {"apiVersion": "admission.k8s.io/v1", "kind": "AdmissionReview", "response": resp}


def make_server(image: str, port: int, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def _reply(self, code, body=b""):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._reply(200 if self.path == "/healthz" else 404)

        def do_POST(self):
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                return self._reply(400)
            if self.path != "/mutate" or not 0 < size <= 4 << 20:
                return self._reply(400)
            try:
                body = review(json.loads(self.rfile.read(size)), image)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                return self._reply(400, json.dumps({"error": repr(exc)}).encode())
            self._reply(200, json.dumps(body).encode())

    return ThreadingHTTPServer((host, port), Handler)


def serve_webhook(image: str, cert: str, key: str, port: int) -> None:
    srv = make_server(image, port)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key)
    srv.socket = ctx.wrap_socket(srv.socket, server_side=True, do_handshake_on_connect=False)
    srv.serve_forever()
