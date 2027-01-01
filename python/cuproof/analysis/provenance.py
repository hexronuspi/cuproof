import json
from pathlib import Path
import re

from .. import CauseNode


def parse_triton_meta(src: str | Path | dict) -> dict:
    data = src if isinstance(src, dict) else json.loads(Path(src).read_text())
    return {
        "compiler": "triton",
        "kernel": data.get("name", ""),
        "num_warps": data.get("num_warps"),
        "num_stages": data.get("num_stages"),
        "constants": data.get("constants", {}),
        "source": data.get("source", ""),
    }


_RE_HLO_FUSION = re.compile(r"^\s*%?([A-Za-z0-9_.-]+)\s*=\s*.*fusion\(([^)]*)\).*metadata=\{([^}]*)\}")


def parse_xla_hlo(hlo_text: str) -> list[dict]:
    out = []
    for line in hlo_text.splitlines():
        m = _RE_HLO_FUSION.match(line)
        if not m:
            continue
        meta_raw = m.group(3)
        meta = {}
        for kv in re.finditer(r'([a-z_]+)="([^"]*)"|([a-z_]+)=([0-9]+)', meta_raw):
            if kv.group(1):
                meta[kv.group(1)] = kv.group(2)
            elif kv.group(3):
                meta[kv.group(3)] = int(kv.group(4))
        out.append({"compiler": "xla", "kernel": m.group(1), "operands": m.group(2), "metadata": meta})
    return out


def diff_provenance(base_meta: dict, cand_meta: dict) -> CauseNode | None:
    changes = {}
    for k in sorted(set(base_meta.keys()) | set(cand_meta.keys())):
        if base_meta.get(k) != cand_meta.get(k):
            changes[k] = {"base": base_meta.get(k), "cand": cand_meta.get(k)}
    if not changes:
        return None
    kname = cand_meta.get("kernel") or base_meta.get("kernel") or "kernel"
    comp = cand_meta.get("compiler") or base_meta.get("compiler") or "compiler"
    return CauseNode(
        analyzer="provenance",
        summary=f"{comp} provenance changed for {kname}: {', '.join(changes.keys())}",
        confidence="SUSPECTED",
        evidence={"kernel": kname, "compiler": comp, "changes": changes},
    )
