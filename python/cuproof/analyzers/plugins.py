import ctypes
import json
import os
import shutil
import subprocess

from .. import CauseNode, analyzer


class _CuproofCauseNodeC(ctypes.Structure):
    _fields_ = [
        ("analyzer", ctypes.c_char_p),
        ("summary", ctypes.c_char_p),
        ("confidence", ctypes.c_char_p),
        ("evidence_json", ctypes.c_char_p),
    ]


_ANALYZE_FN = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.POINTER(_CuproofCauseNodeC),
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_uint32),
)


class _CuproofAnalyzer(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("name", ctypes.c_char_p),
        ("cost_tier", ctypes.c_char_p),
        ("analyze", _ANALYZE_FN),
    ]


def load_cpp_analyzer(so_path: str):
    lib = ctypes.CDLL(so_path)
    init_fn = lib.cuproof_plugin_init
    init_fn.restype = ctypes.POINTER(_CuproofAnalyzer)
    ptr = init_fn()
    if not ptr or ptr.contents.abi_version != 1:
        raise RuntimeError(f"unsupported C++ analyzer ABI in {so_path}")
    desc = ptr.contents
    aname = desc.name.decode()
    cost = desc.cost_tier.decode()

    @analyzer(aname, cost=cost)
    def _wrapped(_target, ctx):
        buf = (_CuproofCauseNodeC * 16)()
        count = ctypes.c_uint32(0)
        rc = desc.analyze(
            json.dumps(ctx.summary).encode(),
            json.dumps(ctx.baseline).encode(),
            buf,
            16,
            ctypes.byref(count),
        )
        if rc != 0:
            return []
        nodes = []
        for i in range(min(count.value, 16)):
            ev = json.loads(buf[i].evidence_json.decode()) if buf[i].evidence_json else {}
            nodes.append(
                CauseNode(
                    buf[i].analyzer.decode() if buf[i].analyzer else aname,
                    buf[i].summary.decode() if buf[i].summary else "",
                    buf[i].confidence.decode() if buf[i].confidence else "SUSPECTED",
                    ev,
                )
            )
        return nodes

    return _wrapped


@analyzer("ncu", cost="tier3")
def ncu_analyzer(target, ctx) -> CauseNode:
    ncu = shutil.which("ncu")
    if not ncu:
        return CauseNode("ncu", "UNAVAILABLE: Nsight Compute (ncu) not found in PATH", "SUSPECTED")
    cmd = target.get("replay_cmd") if isinstance(target, dict) else None
    if not cmd:
        return CauseNode("ncu", "UNAVAILABLE: no replay_cmd provided", "SUSPECTED")
    p = subprocess.run([ncu, "--csv", "--metrics", "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed", *cmd], capture_output=True, text=True)
    return CauseNode("ncu", "NCU replay completed" if p.returncode == 0 else f"NCU failed ({p.returncode})", "SUSPECTED", {"stdout": p.stdout[:2000]})


@analyzer("nvbit", cost="tier3")
def nvbit_analyzer(target, ctx) -> CauseNode:
    lib = os.environ.get("CUPROOF_NVBIT_LIB")
    if not lib or not os.path.exists(lib):
        return CauseNode("nvbit", "UNAVAILABLE: set CUPROOF_NVBIT_LIB to user-installed NVBit tool", "SUSPECTED")
    cmd = target.get("replay_cmd") if isinstance(target, dict) else None
    if not cmd:
        return CauseNode("nvbit", "UNAVAILABLE: no replay_cmd provided", "SUSPECTED", {"lib": lib})
    env = os.environ.copy()
    prev = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = f"{lib}:{prev}" if prev else lib
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return CauseNode(
        "nvbit",
        "NVBit replay completed" if p.returncode == 0 else f"NVBit failed ({p.returncode})",
        "SUSPECTED",
        {"lib": lib, "returncode": p.returncode, "stdout": p.stdout[:2000], "stderr": p.stderr[:1000]},
    )
