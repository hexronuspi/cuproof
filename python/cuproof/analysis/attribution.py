import functools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

SEP = " @ "
_RE_FILE = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', re.M)
_RE_PTX = re.compile(r"\.entry\s+([\w$.]+)|^\s*\.loc\s+(\d+)\s+(\d+)", re.M)
_RE_ELF = re.compile(r'^\.text\.([\w$.]+):|//## File "([^"]+)", line (\d+)', re.M)
_SKIP = tuple({sysconfig.get_path(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")} | {str(Path(__file__).resolve().parents[1]), "<"})


def _is_user(code) -> bool:
    path = code.co_filename
    return not path.startswith(_SKIP) and "-packages/" not in path


def _label(code, line: int) -> str:
    return f"{os.path.basename(code.co_filename)}:{line} ({code.co_name})"


class SourceTagger:
    def __init__(self, intern, set_id, current_layer):
        self._mon = getattr(sys, "monitoring", None)
        if self._mon is None:
            raise RuntimeError("source attribution needs Python 3.12 or newer")
        self._intern, self._set, self._layer = intern, set_id, current_layer
        self._ids: dict[tuple, int] = {}

    def _tag(self, code, line):
        layer = self._layer()
        key = (code, line, layer[0])
        lid = self._ids.get(key)
        if lid is None:
            lid = self._ids[key] = self._intern(f"{layer[1]}{SEP}{_label(code, line)}")
        self._set(lid)

    def _start(self, code, _offset):
        if _is_user(code):
            ev = self._mon.events
            self._mon.set_local_events(self._tool, code, ev.LINE | ev.PY_RETURN)
        return self._mon.DISABLE

    def _return(self, _code, _offset, _value):
        caller = sys._getframe(1).f_back
        if caller is not None and _is_user(caller.f_code):
            self._tag(caller.f_code, caller.f_lineno)

    def start(self):
        mon, ev = self._mon, self._mon.events
        self._tool = next((i for i in (3, 4) if mon.get_tool(i) is None), None)
        if self._tool is None:
            raise RuntimeError("no free sys.monitoring tool id for source attribution")
        mon.use_tool_id(self._tool, "cuproof")
        mon.register_callback(self._tool, ev.PY_START, self._start)
        mon.register_callback(self._tool, ev.LINE, self._tag)
        mon.register_callback(self._tool, ev.PY_RETURN, self._return)
        mon.set_events(self._tool, ev.PY_START)
        mon.restart_events()
        return self

    def stop(self):
        self._mon.set_events(self._tool, 0)
        self._mon.free_tool_id(self._tool)
        self._set(self._layer()[0])


def triton_meta(jit_fn, kernel, constants: dict) -> dict:
    code = getattr(jit_fn, "fn", jit_fn).__code__
    meta = getattr(kernel, "metadata", None) or {}
    get = meta.get if isinstance(meta, dict) else lambda k: getattr(meta, k, None)
    return {
        "name": get("name") or code.co_name,
        "source_file": code.co_filename,
        "line": code.co_firstlineno,
        "num_warps": get("num_warps"),
        "num_stages": get("num_stages"),
        "constants": constants,
    }


def hook_triton(tracker):
    from triton.runtime import JITFunction

    orig, seen = JITFunction.run, set()

    @functools.wraps(orig)
    def run(self, *args, **kwargs):
        code = self.fn.__code__
        with tracker.layer(f"{tracker.current_layer()[1]}{SEP}{_label(code, code.co_firstlineno)}"):
            kernel = orig(self, *args, **kwargs)
        if tracker.out_dir and id(kernel) not in seen:
            seen.add(id(kernel))
            consts = {k: v for k, v in kwargs.items() if k.isupper() and isinstance(v, (int, float, bool, str))}
            tracker.out_dir.mkdir(parents=True, exist_ok=True)
            with (tracker.out_dir / "triton_kernels.jsonl").open("a") as f:
                f.write(json.dumps(triton_meta(self, kernel, consts)) + "\n")
        return kernel

    JITFunction.run = run
    return lambda: setattr(JITFunction, "run", orig)


def ptx_sources(text: str) -> dict[str, str]:
    files, out, cur = dict(_RE_FILE.findall(text)), {}, None
    for entry, fid, line in _RE_PTX.findall(text):
        if entry:
            cur = entry
        elif cur and fid in files:
            out.setdefault(cur, f"{files[fid]}:{line}")
    return out


def _disassemble(blob: bytes) -> str:
    exe = shutil.which("nvdisasm") or "/usr/local/cuda/bin/nvdisasm"
    if not os.path.exists(exe):
        raise RuntimeError("nvdisasm is needed to read line tables from a cubin; install the CUDA toolkit")
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(blob)
        f.flush()
        r = subprocess.run([exe, "-g", "-c", f.name], capture_output=True, text=True, timeout=60)
    if r.returncode:
        raise RuntimeError(f"nvdisasm failed: {r.stderr.strip()}")
    return r.stdout


def binary_sources(blob: bytes) -> dict[str, str]:
    if not blob.startswith(b"\x7fELF"):
        return ptx_sources(blob.decode(errors="replace"))
    if b".debug_line" not in blob:
        return {}
    out, cur = {}, None
    for entry, path, line in _RE_ELF.findall(_disassemble(blob)):
        if entry:
            cur = entry
        elif cur:
            out.setdefault(cur, f"{path}:{line}")
    return out


def triton_cache_sources(root: str | Path = "~/.triton/cache") -> dict[str, dict]:
    out = {}
    for p in Path(root).expanduser().glob("*/*.json"):
        meta = json.loads(p.read_text())
        name, ptx = meta.get("name") or p.stem, p.with_suffix(".ptx")
        rec = {k: meta.get(k) for k in ("source_file", "line", "num_warps", "num_stages", "constants")}
        if not rec["source_file"] and ptx.exists():
            src = ptx_sources(ptx.read_text()).get(name)
            if src:
                path, line = src.rsplit(":", 1)
                rec |= {"source_file": path, "line": int(line)}
        out[name] = rec
    return out


def attach_sources(summary: dict, binaries=(), triton: dict | None = None) -> dict:
    lines = {k: v for blob in binaries for k, v in binary_sources(blob).items()}
    for name, k in summary.get("kernels", {}).items():
        if name in lines:
            k["source"] = lines[name]
        elif triton and name in triton:
            k["triton"] = triton[name]
            if triton[name]["source_file"]:
                k["source"] = f"{triton[name]['source_file']}:{triton[name]['line']}"
    return summary
