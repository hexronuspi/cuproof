from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import os
from pathlib import Path
import threading
import urllib.parse
import urllib.request

from ..core.native import iter_event_batches, lib, read_summary

_MAX_RAW_BYTES = 2 * 1024 * 1024
_FILE_KINDS = (
    (".cplog", "cplog"),
    (".cprepro", "bundle"),
    (".spans.jsonl", "spans"),
    (".counters.json", "counters"),
    (".host_samples.json", "host_samples"),
    (".oom_report.json", "oom"),
    (".jsonl", "alerts"),
    (".json", "report"),
)


def _kind_of(name: str) -> str:
    for suf, k in _FILE_KINDS:
        if name.endswith(suf):
            return k
    return "file"


def _fmt_size(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.2f} MB"
    if n >= 1 << 10:
        return f"{n / 1024:.1f} KB"
    return f"{n} B"


def _discover_shm_rings(explicit: list[str]) -> list[str]:
    found = list(dict.fromkeys(explicit))
    shm_dir = Path("/dev/shm")
    if shm_dir.is_dir():
        try:
            for p in sorted(shm_dir.iterdir()):
                if p.name.startswith("cuproof-") and f"/{p.name}" not in found:
                    found.append(f"/{p.name}")
        except OSError:
            pass
    return found


class StoreBackend(ABC):
    @abstractmethod
    def list_runs(self) -> list[dict]: ...

    @abstractmethod
    def read_run_summary(self, run_id: str) -> dict: ...

    @abstractmethod
    def run_cache_key(self, run_id: str) -> tuple: ...

    @abstractmethod
    def iter_run_events(self, run_id: str, telemetry: bool = True): ...

    @abstractmethod
    def read_sidecar(self, run_id: str, suffix: str): ...

    @abstractmethod
    def list_files(self) -> list[dict]: ...

    @abstractmethod
    def read_raw_file(self, rel_path: str, page: int = 1, limit: int = 100) -> dict: ...

    @abstractmethod
    def read_json_glob(self, patterns: tuple[str, ...]) -> list[tuple[str, dict | list]]: ...

    @abstractmethod
    def resolve_local_path(self, run_id: str) -> Path | None: ...


class LocalStore(StoreBackend):
    def __init__(self, root: str | Path, shm_names: list[str] | None = None, node_id: str = "local"):
        self.root = Path(root).resolve()
        self.shm_names = list(shm_names or [])
        self.node_id = node_id
        self._lock = threading.Lock()
        self._sum_cache: dict[tuple[str, int, int], dict] = {}

    def _safe_path(self, rel: str) -> Path:
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"invalid path: {rel}")
        p = (self.root / rel).resolve()
        p.relative_to(self.root)
        return p

    def _read_shm_summary(self, shm_name: str) -> dict | None:
        c = lib()
        h = c.cuproof_ring_open(shm_name.encode())
        if not h:
            return None
        try:
            ptr = c.cuproof_ring_live_summary_json(h)
            if not ptr:
                return None
            try:
                return json.loads(ctypes.string_at(ptr).decode("utf-8", errors="replace"))
            finally:
                c.cuproof_free_str(ptr)
        finally:
            c.cuproof_ring_close(h)

    def list_runs(self) -> list[dict]:
        runs: list[dict] = []
        for shm in _discover_shm_rings(self.shm_names):
            s = self._read_shm_summary(shm)
            if s is None:
                continue
            runs.append({
                "id": f"shm://{shm.lstrip('/')}",
                "label": f"[LIVE] {shm} ({s.get('event_count', 0):,} ev)",
                "node": self.node_id,
                "live": True,
                "rank": s.get("rank", -1),
                "size": 0,
                "mtime": 0.0,
            })
        if self.root.is_dir():
            cands = sorted(
                (p for p in self.root.rglob("*.cplog") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for p in cands[:256]:
                rel = p.relative_to(self.root).as_posix()
                st = p.stat()
                rank = -1
                mode = 0
                evc = 0
                try:
                    sm = self.read_run_summary(rel)
                    rank = sm.get("rank", -1)
                    mode = sm.get("mode", 0)
                    evc = sm.get("event_count", 0)
                except Exception:
                    pass
                m_lbl = "record" if mode else "flight"
                rk_lbl = f" · r{rank}" if rank >= 0 else ""
                runs.append({
                    "id": rel,
                    "label": f"{rel} ({m_lbl}{rk_lbl} · {evc:,} ev)",
                    "node": self.node_id,
                    "live": False,
                    "rank": rank,
                    "size": st.st_size,
                    "mtime": st.st_mtime,
                })
        return runs

    def run_cache_key(self, run_id: str) -> tuple:
        if run_id.startswith("shm://"):
            return (run_id, -1, 0)
        p = self._safe_path(run_id)
        st = p.stat()
        return (run_id, st.st_mtime_ns, st.st_size)

    def read_run_summary(self, run_id: str) -> dict:
        if run_id.startswith("shm://"):
            s = self._read_shm_summary("/" + run_id[6:])
            if s is None:
                raise FileNotFoundError(f"live ring not available: {run_id}")
            return s
        p = self._safe_path(run_id)
        st = p.stat()
        key = (run_id, st.st_mtime_ns, st.st_size)
        with self._lock:
            hit = self._sum_cache.get(key)
        if hit is not None:
            return hit
        data = read_summary(str(p))
        with self._lock:
            if len(self._sum_cache) > 64:
                self._sum_cache.clear()
            self._sum_cache[key] = data
        return data

    def iter_run_events(self, run_id: str, telemetry: bool = True):
        if run_id.startswith("shm://"):
            return iter(())
        p = self._safe_path(run_id)
        return iter_event_batches(str(p), batch_size=8192, telemetry=telemetry)

    def read_sidecar(self, run_id: str, suffix: str):
        if run_id.startswith("shm://"):
            return None
        p = self._safe_path(run_id)
        stem = p.with_suffix("")
        cands = [Path(f"{p}{suffix}"), Path(f"{stem}{suffix}")]
        if suffix.startswith("."):
            cands.append(p.parent / suffix.lstrip("."))
            cands.append(self.root / suffix.lstrip("."))
        for c in cands:
            try:
                rc = c.resolve()
                rc.relative_to(self.root)
            except (OSError, ValueError):
                continue
            if not rc.is_file():
                continue
            try:
                if rc.suffix == ".jsonl":
                    rows = []
                    with rc.open("r", encoding="utf-8", errors="replace") as fh:
                        for line in fh:
                            line = line.strip()
                            if line:
                                rows.append(json.loads(line))
                    return rows
                return json.loads(rc.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                return None
        return None

    def list_files(self) -> list[dict]:
        if not self.root.is_dir():
            return []
        exts = (".cplog", ".cprepro", ".json", ".jsonl")
        out = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or not p.name.endswith(exts):
                continue
            rel = p.relative_to(self.root).as_posix()
            st = p.stat()
            out.append({
                "name": rel,
                "kind": _kind_of(rel),
                "size": _fmt_size(st.st_size),
                "bytes": st.st_size,
                "mtime": st.st_mtime,
                "signed": rel.endswith(".cplog"),
                "node": self.node_id,
            })
            if len(out) >= 512:
                break
        return out

    def read_raw_file(self, rel_path: str, page: int = 1, limit: int = 100) -> dict:
        p = self._safe_path(rel_path)
        if not p.is_file():
            raise FileNotFoundError(rel_path)
        if rel_path.endswith(".cplog"):
            return {"name": rel_path, "kind": "cplog", "data": self.read_run_summary(rel_path), "total": 1, "page": 1, "limit": 1}
        if rel_path.endswith(".cprepro"):
            st = p.stat()
            return {"name": rel_path, "kind": "bundle", "data": {"file": rel_path, "bytes": st.st_size, "size": _fmt_size(st.st_size)}, "total": 1, "page": 1, "limit": 1}
        if rel_path.endswith(".jsonl"):
            rows, total = [], 0
            start = max(0, (page - 1) * limit)
            end = start + limit
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    if start <= total < end:
                        try:
                            rows.append(json.loads(s))
                        except ValueError:
                            rows.append({"raw": s})
                    total += 1
            return {"name": rel_path, "kind": _kind_of(rel_path), "data": rows, "total": total, "page": page, "limit": limit}
        raw = p.read_bytes()[:_MAX_RAW_BYTES].decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = raw
        return {"name": rel_path, "kind": _kind_of(rel_path), "data": obj, "total": 1, "page": 1, "limit": 1, "truncated": p.stat().st_size > _MAX_RAW_BYTES}

    def read_json_glob(self, patterns: tuple[str, ...]) -> list[tuple[str, dict | list]]:
        if not self.root.is_dir():
            return []
        seen: set[Path] = set()
        out: list[tuple[str, dict | list]] = []
        for pat in patterns:
            for p in sorted(self.root.rglob(pat)):
                if p in seen or not p.is_file():
                    continue
                seen.add(p)
                rel = p.relative_to(self.root).as_posix()
                try:
                    if p.suffix == ".jsonl":
                        rows = [json.loads(l) for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
                        out.append((rel, rows))
                    else:
                        out.append((rel, json.loads(p.read_text(encoding="utf-8", errors="replace"))))
                except (OSError, ValueError):
                    continue
        return out

    def resolve_local_path(self, run_id: str) -> Path | None:
        if run_id.startswith("shm://"):
            return None
        p = self._safe_path(run_id)
        return p if p.is_file() else None


class RemoteStore(StoreBackend):
    def __init__(self, base_url: str, node_id: str | None = None, token: str = "", timeout: float = 5.0):
        u = urllib.parse.urlparse(base_url.rstrip("/"))
        if u.scheme not in ("http", "https") or not u.netloc:
            raise ValueError(f"invalid remote URL: {base_url}")
        self.base_url = base_url.rstrip("/")
        self.node_id = node_id or u.netloc
        self.token = token
        self.timeout = timeout

    def _get(self, path: str, params: dict | None = None):
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        req = urllib.request.Request(f"{self.base_url}{path}{qs}")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def list_runs(self) -> list[dict]:
        try:
            runs = self._get("/api/runs").get("runs", [])
        except Exception:
            return []
        for r in runs:
            r["node"] = self.node_id
            r["id"] = f"{self.node_id}::{r['id']}"
            r["label"] = f"[{self.node_id}] {r['label']}"
        return runs

    def _strip(self, rid: str) -> str:
        pref = f"{self.node_id}::"
        return rid[len(pref):] if rid.startswith(pref) else rid

    def proxy_get(self, path: str, params: dict) -> dict:
        p = dict(params)
        for k in ("run", "base", "cand", "file"):
            if k in p and p[k]:
                p[k] = self._strip(p[k])
        return self._get(path, p)

    def read_run_summary(self, run_id: str) -> dict:
        return self._get("/api/overview", {"run": self._strip(run_id)}).get("summary", {})

    def run_cache_key(self, run_id: str) -> tuple:
        return (self.node_id, run_id, 0)

    def iter_run_events(self, run_id: str, telemetry: bool = True):
        return iter(())

    def read_sidecar(self, run_id: str, suffix: str):
        return None

    def list_files(self) -> list[dict]:
        try:
            files = self._get("/api/files").get("files", [])
        except Exception:
            return []
        for f in files:
            f["node"] = self.node_id
            f["name"] = f"{self.node_id}::{f['name']}"
        return files

    def read_raw_file(self, rel_path: str, page: int = 1, limit: int = 100) -> dict:
        return self._get("/api/raw", {"file": self._strip(rel_path), "page": page, "limit": limit})

    def read_json_glob(self, patterns: tuple[str, ...]) -> list[tuple[str, dict | list]]:
        return []

    def resolve_local_path(self, run_id: str) -> Path | None:
        return None


class FederatedStore(StoreBackend):
    def __init__(self, backends: list[StoreBackend], max_workers: int = 16):
        self.backends = backends
        self._by_node = {getattr(b, "node_id", str(i)): b for i, b in enumerate(backends)}
        self._pool = ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(backends))))

    def route(self, ident: str) -> tuple[StoreBackend, str]:
        if "::" in ident:
            node, rest = ident.split("::", 1)
            if node in self._by_node:
                return self._by_node[node], rest
        return self.backends[0], ident

    def list_runs(self) -> list[dict]:
        futs = [self._pool.submit(b.list_runs) for b in self.backends]
        out = []
        for f in futs:
            try:
                out.extend(f.result(timeout=6.0))
            except Exception:
                continue
        return out

    def read_run_summary(self, run_id: str) -> dict:
        b, rid = self.route(run_id)
        return b.read_run_summary(rid)

    def run_cache_key(self, run_id: str) -> tuple:
        b, rid = self.route(run_id)
        return (getattr(b, "node_id", "local"), *b.run_cache_key(rid))

    def iter_run_events(self, run_id: str, telemetry: bool = True):
        b, rid = self.route(run_id)
        return b.iter_run_events(rid, telemetry=telemetry)

    def read_sidecar(self, run_id: str, suffix: str):
        b, rid = self.route(run_id)
        return b.read_sidecar(rid, suffix)

    def list_files(self) -> list[dict]:
        futs = [self._pool.submit(b.list_files) for b in self.backends]
        out = []
        for f in futs:
            try:
                out.extend(f.result(timeout=6.0))
            except Exception:
                continue
        return out

    def read_raw_file(self, rel_path: str, page: int = 1, limit: int = 100) -> dict:
        b, rp = self.route(rel_path)
        return b.read_raw_file(rp, page=page, limit=limit)

    def read_json_glob(self, patterns: tuple[str, ...]) -> list[tuple[str, dict | list]]:
        futs = [self._pool.submit(b.read_json_glob, patterns) for b in self.backends]
        out = []
        for f in futs:
            try:
                out.extend(f.result(timeout=6.0))
            except Exception:
                continue
        return out

    def resolve_local_path(self, run_id: str) -> Path | None:
        b, rid = self.route(run_id)
        return b.resolve_local_path(rid)
