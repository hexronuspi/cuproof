from contextlib import nullcontext
import importlib.util
from itertools import product
import json
from math import ceil, prod
from pathlib import Path
import subprocess
import tempfile

from .verify import interleaved_replay_pair, run_replay, verify_replay

_SMEM_SCALES = (0.25, 0.5, 0.75, 1.5, 2.0)
_CLUSTERS = (1, 2, 4, 8)
_FIELDS = ("block", "grid", "smem_bytes", "cluster")


def _dims(v) -> str:
    return ",".join(map(str, v))


def block_configs(d: dict) -> list[dict]:
    total = [b * g for b, g in zip(d["block"], d["grid"])]
    limit = d["max_threads_per_block"]
    single = sum(t > 1 for t in total) == 1
    axes = [[n for n in range(1, min(t, limit) + 1) if t % n == 0 and (single or n.bit_count() == 1)] for t in total]
    out = []
    for block in map(list, product(*axes)):
        grid = [t // b for t, b in zip(total, block)]
        if block != d["block"] and prod(block) % 32 == 0 and prod(block) <= limit and not any(g % c for g, c in zip(grid, d["cluster"])):
            out.append({"block": block, "grid": grid})
    return out


def smem_configs(d: dict) -> list[dict]:
    sizes = {ceil(d["smem_bytes"] * s / 16) * 16 for s in _SMEM_SCALES} - {d["smem_bytes"], 0}
    return [{"smem_bytes": n} for n in sorted(sizes) if n + d["static_smem_bytes"] <= d["max_smem_bytes"]]


def cluster_configs(d: dict) -> list[dict]:
    if d["sm_arch"] < 90:
        return []
    return [{"cluster": [c, 1, 1]} for c in _CLUSTERS if [c, 1, 1] != d["cluster"] and d["grid"][0] % c == 0]


def triton_configs(source: str, spec: dict, workdir: str) -> tuple[list[dict], list[dict]]:
    from triton.compiler import ASTSource, compile

    path, _, func = source.rpartition(":")
    mod_spec = importlib.util.spec_from_file_location("cuproof_triton_source", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    names, configs, failed = list(spec["sweep"]), [], []
    for i, values in enumerate(product(*spec["sweep"].values())):
        params = dict(zip(names, values))
        options = {k: params[k] for k in ("num_warps", "num_stages") if k in params}
        consts = {**spec.get("constants", {}), **{k: v for k, v in params.items() if k not in options}}
        try:
            k = compile(ASTSource(getattr(mod, func), spec["signature"], consts), options=options)
        except Exception as exc:
            failed.append({"config": {"triton": params}, "status": "COMPILE_FAILED", "reason": str(exc).strip()[-200:]})
            continue
        cubin = Path(workdir) / f"{i}.cubin"
        cubin.write_bytes(k.asm["cubin"])
        blocks = prod(ceil(n / consts[name]) for name, n in spec["extent"].items())
        configs.append(
            {
                "triton": params,
                "block": [k.metadata.num_warps * 32, 1, 1],
                "grid": [blocks, 1, 1],
                "smem_bytes": k.metadata.shared,
                "module": str(cubin),
                "kernel": k.metadata.name,
            }
        )
    return configs, failed


def _overrides(cfg: dict) -> dict:
    out = {f"override_{k}": _dims(cfg[k]) for k in ("block", "grid", "cluster") if k in cfg}
    if "smem_bytes" in cfg:
        out["override_smem"] = cfg["smem_bytes"]
    return out | {k: cfg[k] for k in ("module", "kernel") if k in cfg}


def config_diff(d: dict, cfg: dict) -> str:
    changed = [k for k in _FIELDS if k in cfg and cfg[k] != d[k]]
    lines = [f"--- {d['kernel']} (captured)", f"+++ {d['kernel']} (tuned)"]
    lines += [f"-{k} = {d[k]}" for k in changed] + [f"+{k} = {cfg[k]}" for k in changed]
    return "\n".join(lines + [f"+{k} = {v}" for k, v in cfg.get("triton", {}).items()])


def autotune(bundle: str, dtype: str = "bytes", atol: float = 1e-4, top: int = 5, trials: int = 20, triton: str | None = None, triton_spec: dict | None = None) -> dict:
    d = run_replay(bundle, describe=True)
    if d["is_graph"]:
        raise ValueError("autotune works on single kernel launches, not on captured graphs")
    quick = {"trials": 3, "warmup": 1, "l2_flush": False, "dtype": dtype}
    base = run_replay(bundle, **quick)
    if base["redacted"] or not base["has_ref"]:
        raise ValueError("bundle has no reference output, so changes cannot be checked")
    if verify_replay(base, base, atol=atol).status == "REJECTED_ACCURACY":
        raise ValueError("the captured configuration does not reproduce its own output, so changes cannot be checked")
    rows = []

    def screen(cfg: dict) -> dict:
        row = {"config": cfg}
        try:
            res = run_replay(bundle, **quick, **_overrides(cfg))
            wrong = verify_replay(base, res, atol=atol).status == "REJECTED_ACCURACY"
            row |= {"status": "WRONG_OUTPUT" if wrong else "OK", "p50_ns": res["p50_ns"], "max_abs_err": res["max_abs_err"]}
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            row |= {"status": "FAILED", "reason": str(exc)[-200:]}
        rows.append(row)
        return row

    def best(found: list[dict], n: int) -> list[dict]:
        return sorted((r for r in found if r["status"] == "OK"), key=lambda r: r["p50_ns"])[:n]

    with tempfile.TemporaryDirectory(prefix="cuproof_tune_") if triton else nullcontext() as work:
        if triton:
            configs, failed = triton_configs(triton, triton_spec, work)
            rows += failed
            for cfg in configs:
                screen(cfg)
        else:
            axes = [[screen(c) for c in find(d)] for find in (block_configs, smem_configs, cluster_configs)]
            faster = [[{}, *(r["config"] for r in best(a, 2) if r["p50_ns"] < base["p50_ns"])] for a in axes]
            for parts in product(*faster):
                cfg = {k: v for p in parts for k, v in p.items()}
                if sum(map(bool, parts)) > 1 and not any(g % c for g, c in zip(cfg.get("grid", d["grid"]), cfg.get("cluster", d["cluster"]))):
                    screen(cfg)
        finalists = best(rows, top)
        for r in finalists:
            pair = interleaved_replay_pair(bundle, trials=trials, dtype=dtype, **_overrides(r["config"]))
            r["verify"] = verify_replay(*pair, atol=atol, alpha=0.05 / len(finalists)).__dict__
            r["config"].pop("module", None)
            r["diff"] = config_diff(d, r["config"])
    finalists.sort(key=lambda r: (r["verify"]["status"] != "CONFIRMED", -round(r["verify"]["speedup_pct"]), len(r["config"])))
    pruned = [{k: v for k, v in r.items() if k != "config"} | {"config": {k: v for k, v in r["config"].items() if k != "module"}} for r in rows if r["status"] != "OK"]
    return {"captured": d, "tried": len(rows), "ranking": finalists, "pruned": pruned}


def format_report(res: dict) -> str:
    d, out = res["captured"], []
    out.append(f"{d['kernel']}: tried {res['tried']} configurations, {len(res['pruned'])} dropped (failed or wrong output)")
    out.append(f"{'#':>2}  {'p50 before':>11}  {'p50 after':>11}  {'faster by':>9}  {'95% CI':>16}  {'p':>7}  {'max error':>9}  {'verdict':<17}  config")
    for i, r in enumerate(res["ranking"], 1):
        v, c = r["verify"], r["config"]
        shown = c.get("triton") or {k: c[k] for k in _FIELDS if k in c}
        ci = f"[{v['ci95_low_pct']:.1f}, {v['ci95_high_pct']:.1f}]"
        out.append(
            f"{i:>2}  {v['base_p50_ns'] / 1e3:>9.1f}us  {v['cand_p50_ns'] / 1e3:>9.1f}us  {v['speedup_pct']:>8.1f}%  {ci:>16}  {v['p_value']:>7.4f}  {v['max_abs_err']:>9.2e}  {v['status']:<17}  "
            + " ".join(f"{k}={_dims(x) if isinstance(x, list) else x}" for k, x in shown.items())
        )
    win = next((r for r in res["ranking"] if r["verify"]["status"] == "CONFIRMED"), None)
    out.append("\n" + win["diff"] + "\n\nChecked against the captured inputs only." if win else "\nNo configuration was proven faster than the captured one.")
    return "\n".join(out)


def load_spec(path: str) -> dict:
    spec = json.loads(Path(path).read_text())
    if missing := {"signature", "extent", "sweep"} - spec.keys():
        raise ValueError(f"triton spec lacks {', '.join(sorted(missing))}")
    return spec
