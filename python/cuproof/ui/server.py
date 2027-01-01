from __future__ import annotations

import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import urllib.parse

from .analytics import AnalyticsEngine
from .store import FederatedStore, LocalStore, RemoteStore, StoreBackend

_ASSET = Path(__file__).with_name("index.html")


def _qint(qs: dict[str, list[str]], key: str, default: int, lo: int = 1, hi: int = 500) -> int:
    try:
        return max(lo, min(hi, int(qs.get(key, [default])[0])))
    except (ValueError, TypeError):
        return default


def _qstr(qs: dict[str, list[str]], key: str, default: str = "") -> str:
    return (qs.get(key, [default])[0] or default).strip()


def make_handler(store: StoreBackend, engine: AnalyticsEngine, token: str = ""):
    class UiHandler(BaseHTTPRequestHandler):
        timeout = 15

        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, body: bytes, ctype: str):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj, separators=(",", ":")).encode("utf-8"), "application/json")

        def _authed(self) -> bool:
            if not token:
                return True
            hdr = self.headers.get("Authorization", "")
            got = hdr[7:] if hdr.startswith("Bearer ") else ""
            return hmac.compare_digest(got, token)

        def _maybe_proxy(self, path: str, qs: dict[str, list[str]]) -> bool:
            if not isinstance(store, FederatedStore):
                return False
            for k in ("run", "file"):
                val = _qstr(qs, k)
                if val and "::" in val:
                    backend, _ = store.route(val)
                    if isinstance(backend, RemoteStore):
                        flat = {kk: vv[0] for kk, vv in qs.items() if vv}
                        self._json(backend.proxy_get(path, flat))
                        return True
            return False

        def do_GET(self):
            u = urllib.parse.urlsplit(self.path)
            path = u.path
            qs = urllib.parse.parse_qs(u.query, keep_blank_values=False)

            if path in ("/", "/index.html"):
                if not _ASSET.is_file():
                    return self._send(500, b"UI asset missing", "text/plain")
                return self._send(200, _ASSET.read_bytes(), "text/html; charset=utf-8")

            if not path.startswith("/api/"):
                return self._send(404, b"not found", "text/plain")
            if not self._authed():
                return self._json({"error": "unauthorized"}, 401)

            try:
                if self._maybe_proxy(path, qs):
                    return
                if path == "/api/runs":
                    return self._json({"runs": store.list_runs()})
                if path == "/api/files":
                    return self._json({"files": store.list_files()})
                if path == "/api/raw":
                    return self._json(store.read_raw_file(_qstr(qs, "file"), _qint(qs, "page", 1), _qint(qs, "limit", 100)))
                if path == "/api/alerts":
                    return self._json(engine.query_alerts(_qstr(qs, "q"), _qstr(qs, "sev"), _qint(qs, "page", 1), _qint(qs, "limit", 15)))
                if path == "/api/bundles":
                    return self._json(engine.query_bundles())
                if path == "/api/numerical":
                    return self._json(engine.query_numerical())
                if path == "/api/distributed":
                    return self._json(engine.query_distributed())
                if path == "/api/hardware":
                    return self._json(engine.query_hardware())
                if path == "/api/diff":
                    return self._json(
                        engine.query_diff(
                            _qstr(qs, "base"),
                            _qstr(qs, "cand"),
                            _qstr(qs, "q"),
                            _qstr(qs, "status"),
                            _qint(qs, "page", 1),
                            _qint(qs, "limit", 15),
                        )
                    )

                run_id = _qstr(qs, "run")
                if not run_id:
                    runs = store.list_runs()
                    if not runs:
                        return self._json({"empty": True})
                    run_id = runs[0]["id"]

                if path == "/api/overview":
                    an = engine.analyze_run(run_id)
                    exp = engine.query_explain(run_id)
                    return self._json({
                        "run_id": run_id,
                        "summary": an["summary"],
                        "devices": an["flow"]["devices"],
                        "timeline_series": an["timeline_series"],
                        "causes": exp["causes"][:4],
                        "wall_ns": an["wall_ns"],
                    })
                if path == "/api/flow":
                    an = engine.analyze_run(run_id)
                    return self._json({"run_id": run_id, **an["flow"]})
                if path == "/api/kernels":
                    return self._json(
                        engine.query_kernels(
                            run_id,
                            q=_qstr(qs, "q"),
                            bound=_qstr(qs, "bound"),
                            sort=_qstr(qs, "sort", "sum_ns"),
                            dir_=-1 if _qstr(qs, "dir", "-1") != "1" else 1,
                            page=_qint(qs, "page", 1),
                            limit=_qint(qs, "limit", 15),
                        )
                    )
                if path == "/api/timeline":
                    return self._json(
                        engine.query_events(
                            run_id,
                            q=_qstr(qs, "q"),
                            kind=_qstr(qs, "kind"),
                            stream=_qstr(qs, "stream"),
                            page=_qint(qs, "page", 1),
                            limit=_qint(qs, "limit", 25),
                        )
                    )
                if path == "/api/explain":
                    return self._json(engine.query_explain(run_id, _qstr(qs, "baseline") or None))
                if path == "/api/memory":
                    return self._json(engine.query_memory(run_id, _qint(qs, "page", 1), _qint(qs, "limit", 12)))
                if path == "/api/serving":
                    return self._json(
                        engine.query_serving(
                            run_id,
                            q=_qstr(qs, "q"),
                            phase=_qstr(qs, "phase"),
                            sort=_qstr(qs, "sort", "total_ms"),
                            dir_=-1 if _qstr(qs, "dir", "-1") != "1" else 1,
                            page=_qint(qs, "page", 1),
                            limit=_qint(qs, "limit", 15),
                        )
                    )
                return self._json({"error": f"unknown endpoint: {path}"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                return
            except FileNotFoundError as exc:
                return self._json({"error": str(exc)}, 404)
            except ValueError as exc:
                return self._json({"error": str(exc)}, 400)
            except Exception as exc:
                return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    return UiHandler


def build_store(stores: list[str], remotes: list[str], shm_names: list[str], token: str = "") -> StoreBackend:
    backends: list[StoreBackend] = []
    for i, s in enumerate(stores):
        nid = Path(s).resolve().name if len(stores) > 1 or remotes else "local"
        backends.append(LocalStore(s, shm_names=shm_names if i == 0 else [], node_id=nid))
    for r in remotes:
        backends.append(RemoteStore(r, token=token))
    if not backends:
        backends.append(LocalStore(os.environ.get("CUPROOF_STORE", "."), shm_names=shm_names))
    return backends[0] if len(backends) == 1 else FederatedStore(backends)


def serve_ui(
    stores: list[str] | None = None,
    remotes: list[str] | None = None,
    shm_names: list[str] | None = None,
    host: str = "127.0.0.1",
    port: int = 3000,
    token: str = "",
) -> None:
    tok = token or os.environ.get("CUPROOF_UI_TOKEN", "")
    store = build_store(stores or [os.environ.get("CUPROOF_STORE", ".")], remotes or [], shm_names or [], tok)
    engine = AnalyticsEngine(store)
    httpd = ThreadingHTTPServer((host, port), make_handler(store, engine, tok))
    httpd.daemon_threads = True
    print(f"cuproof ui listening on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
