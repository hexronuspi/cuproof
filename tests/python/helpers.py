import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import textwrap

import pytest

from cuproof.core.native import read_summary

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
FAULT, BENCH = str(BUILD / "fault_app"), str(BUILD / "bench_cuda")
needs_gpu = pytest.mark.skipif(not Path(FAULT).exists(), reason="CUDA binaries not built")


def cli(*args, timeout=40, stdin=None, **env):
    p = subprocess.Popen(
        [sys.executable, "-m", "cuproof.cli", *map(str, args)],
        env={**os.environ, "PYTHONPATH": str(ROOT / "python"), **env},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = p.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        pytest.fail(f"cuproof {args[0]} hung for {timeout}s")
    r = subprocess.CompletedProcess(p.args, p.returncode, out, err)
    r.leaked_shm = Path(f"/dev/shm/cuproof-{p.pid}").exists()
    return r


def run_rules(tmp, rules, *app, **env):
    (tmp / "rules.py").write_text("import os, time, cuproof\n" + textwrap.dedent(rules))
    log, rep = tmp / "r.cplog", tmp / "r.json"
    r = cli("run", "--rules", tmp / "rules.py", "--report", rep, "--out", log, "--", *app, **env)
    assert rep.exists(), r.stderr
    return r, json.loads(rep.read_text()), read_summary(str(log))
