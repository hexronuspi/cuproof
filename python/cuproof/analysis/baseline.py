import json
from pathlib import Path

from ..core.native import read_summary


def load_baseline(path: str) -> dict:
    p = Path(path)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    return read_summary(str(p))


def promote_baseline(cplog_path: str, out_json: str) -> dict:
    summary = read_summary(cplog_path)
    Path(out_json).write_text(json.dumps(summary, indent=2) + "\n")
    return summary
