import json
from pathlib import Path
import re


def _parse_jsonl_tolerant(
    jp: Path, expand: bool = True, intern: dict[str, str] | None = None, kv: list[dict] | None = None
) -> tuple[list[dict], bool]:
    out: list[dict] = []
    incomplete = False
    loads = json.loads
    _setdefault = intern.setdefault if intern is not None else None
    last_rids: list[str] | None = None
    with jp.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln or ln == "\n":
                continue
            try:
                obj = loads(ln)
            except json.JSONDecodeError:
                if not ln.strip():
                    continue
                incomplete = True
                continue
            if not isinstance(obj, dict):
                continue
            if "kv_step" in obj:
                if kv is not None:
                    kv.append(obj)
                continue
            if obj.get("incomplete") and "phase" not in obj:
                incomplete = True
                continue
            if _setdefault is not None and "phase" in obj:
                ph_s = obj["phase"]
                obj["phase"] = _setdefault(ph_s, ph_s)
            rids = obj.get("request_ids")
            if isinstance(rids, list):
                if _setdefault is not None:
                    rids = [_setdefault(r, r) for r in rids]
                    if not expand:
                        if last_rids is not None and rids == last_rids:
                            rids = last_rids
                        else:
                            last_rids = rids
                        obj["request_ids"] = rids
                if expand:
                    ph = obj["phase"]
                    st = obj["start_ns"]
                    en = obj["end_ns"]
                    dur = obj["duration_ns"]
                    toks = obj["tokens"]
                    pid = obj["pid"]
                    if "device_id" in obj:
                        dev = obj["device_id"]
                        out.extend(
                            {
                                "request_id": rid,
                                "phase": ph,
                                "start_ns": st,
                                "end_ns": en,
                                "duration_ns": dur,
                                "tokens": toks,
                                "pid": pid,
                                "device_id": dev,
                            }
                            for rid in rids
                        )
                    else:
                        out.extend(
                            {
                                "request_id": rid,
                                "phase": ph,
                                "start_ns": st,
                                "end_ns": en,
                                "duration_ns": dur,
                                "tokens": toks,
                                "pid": pid,
                            }
                            for rid in rids
                        )
                    continue
            elif _setdefault is not None and "request_id" in obj:
                rid = obj["request_id"]
                obj["request_id"] = _setdefault(rid, rid)
            out.append(obj)
    return out, incomplete


def load_spans(path: str | Path, expand: bool = True) -> dict:
    p = Path(path)
    pid_json_re = re.compile(rf"^{re.escape(p.stem)}\.p[0-9]+{re.escape(p.suffix)}$")
    pid_jsonl_re = re.compile(rf"^{re.escape(p.stem)}\.p[0-9]+{re.escape(p.suffix)}\.spans\.jsonl(\.old)?$")

    json_parts: list[Path] = []
    if p.exists():
        json_parts.append(p)
    orphan_jsonls: list[Path] = [p.with_suffix(p.suffix + ".spans.jsonl")]
    if p.parent.is_dir():
        for child in sorted(p.parent.iterdir()):
            if pid_json_re.match(child.name):
                json_parts.append(child)
            elif pid_jsonl_re.match(child.name):
                base_jl = child.with_suffix("") if child.name.endswith(".old") else child
                orphan_jsonls.append(base_jl)

    seen_jsonl: set[Path] = set()
    all_reqs: dict[str, dict] = {}
    all_spans: list[dict] = []
    kv_steps: list[dict] = []
    any_trunc = False
    intern: dict[str, str] = {}

    def _read_jsonl(jp: Path) -> list[dict]:
        nonlocal any_trunc
        out_s: list[dict] = []
        for cand in (jp.with_suffix(jp.suffix + ".old"), jp):
            if not cand.exists() or cand in seen_jsonl:
                continue
            seen_jsonl.add(cand)
            sp, inc = _parse_jsonl_tolerant(cand, expand=expand, intern=intern, kv=kv_steps)
            out_s.extend(sp)
            if inc:
                any_trunc = True
        return out_s

    for fp in json_parts:
        data = json.loads(fp.read_text())
        extra = _read_jsonl(fp.with_suffix(fp.suffix + ".spans.jsonl"))
        if isinstance(data, dict):
            any_trunc = any_trunc or bool(data.get("spans_truncated", False))
            all_reqs.update(data.get("requests", {}))
            kv_steps.extend(data.get("kv_steps", []))
            all_spans.extend(extra)
            all_spans.extend(data.get("spans", []))
        else:
            all_spans.extend(extra)
            all_spans.extend(data)

    for jp in orphan_jsonls:
        all_spans.extend(_read_jsonl(jp))

    if not json_parts and not seen_jsonl:
        raise FileNotFoundError(str(p))
    return {"requests": all_reqs, "spans": all_spans, "kv_steps": kv_steps, "spans_truncated": any_trunc}
