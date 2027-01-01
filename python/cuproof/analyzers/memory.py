from .. import CauseNode, analyzer


@analyzer("memory", cost="tier0")
def analyze_memory(_target, ctx) -> list[CauseNode]:
    alloc = ctx.summary.get("alloc", {})
    if not alloc:
        return []
    nodes: list[CauseNode] = []
    steady = int(alloc.get("steady_allocs", 0))
    if steady > 0:
        nodes.append(
            CauseNode(
                analyzer="memory",
                summary=f"{steady} cuMemAlloc calls in steady state (possible allocator thrashing/OOM risk)",
                confidence="SUSPECTED",
                evidence={"steady_allocs": steady, "alloc_count": alloc.get("alloc_count", 0)},
            )
        )
    peak = int(alloc.get("peak_bytes", 0))
    cur = int(alloc.get("current_bytes", 0))
    base_peak = int(ctx.baseline.get("alloc", {}).get("peak_bytes", 0))
    if base_peak > 0 and peak > int(base_peak * 1.2):
        pct = round((peak - base_peak) / base_peak * 100.0, 1)
        nodes.append(
            CauseNode(
                analyzer="memory",
                summary=f"Peak GPU memory grew +{pct}% ({base_peak >> 20} -> {peak >> 20} MiB)",
                confidence="SUSPECTED",
                evidence={"base_peak_bytes": base_peak, "cand_peak_bytes": peak},
            )
        )
    if peak > 0 and cur > 0 and alloc.get("alloc_count", 0) > alloc.get("free_count", 0) + 128:
        nodes.append(
            CauseNode(
                analyzer="memory",
                summary=f"High live allocation count ({alloc['alloc_count'] - alloc['free_count']} unfreed blocks, {cur >> 20} MiB)",
                confidence="SUSPECTED",
                evidence=alloc,
            )
        )
    return nodes
