from .. import CauseNode, Suggestion, analyzer


@analyzer("env", cost="tier0")
def env_analyzer(target, ctx) -> list[CauseNode]:
    nodes: list[CauseNode] = []
    env = ctx.summary.get("env", {})
    benv = ctx.baseline.get("env", {})
    thr = env.get("throttle_reasons", 0)
    if thr & ~0x7:
        nodes.append(
            CauseNode(
                "env",
                f"Hardware/thermal throttle active (0x{thr:x})",
                "SUSPECTED",
                {"throttle_reasons": thr, "temp_c": env.get("temp_c", 0)},
                [Suggestion.config("lock_clocks", True)],
            )
        )
    elif thr & 0x4:
        nodes.append(
            CauseNode(
                "env",
                "GPU hit software power limit (0x4)",
                "SUSPECTED",
                {"throttle_reasons": thr, "power_mw": env.get("power_mw", 0)},
            )
        )
    for clk in ("sm_clock_mhz", "mem_clock_mhz"):
        b, c = benv.get(clk, 0), env.get(clk, 0)
        if b > 0 and c > 0 and (b - c) / b > 0.05:
            nodes.append(
                CauseNode(
                    "env",
                    f"{clk} dropped {b} -> {c} MHz",
                    "SUSPECTED",
                    {"baseline": b, "current": c},
                    [Suggestion.config("lock_clocks", True)],
                )
            )
    kname = getattr(target, "kernel_name", None) or (target.get("kernel") if isinstance(target, dict) else None)
    if kname and kname in ctx.summary.get("kernels", {}) and kname in ctx.baseline.get("kernels", {}):
        bc = ctx.baseline["kernels"][kname].get("count", 0)
        cc = ctx.summary["kernels"][kname].get("count", 0)
        if bc > 0 and cc > bc * 1.1:
            nodes.append(
                CauseNode(
                    "env",
                    f"Launch count increased for {kname}: {bc} -> {cc}",
                    "SUSPECTED",
                    {"base_count": bc, "cand_count": cc},
                )
            )
    return nodes
