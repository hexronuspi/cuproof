import sys

from ..core.native import read_summary
from ..worker import run_worker

EXIT_INCONCLUSIVE = 2


def _spawn_worker(
    ctx,
    args,
    shm: str,
    report_path: str,
    restarted: bool = False,
    raw_cap: str | None = None,
    ready_ev=None,
):
    wp = ctx.Process(
        target=run_worker,
        args=(
            shm,
            args.mode,
            args.out,
            args.rules,
            args.warmup,
            args.rule_timeout_ms,
            args.window,
            report_path,
            restarted,
            args.baseline,
            raw_cap,
            args.capture_out,
            args.redact_tensors,
            args.multi_process,
            args.snapshot_interval_s,
            args.alert_jsonl,
            args.alert_webhook,
            ready_ev,
            args.canary_idle_s,
            args.pm_sampling,
        ),
    )
    wp.start()
    return wp


def _by_rank(paths: list[str]) -> dict[int, tuple[str, dict]]:
    items = [(p, read_summary(p)) for p in paths]
    ranks = [int(s.get("rank", -1)) for _, s in items]
    if min(ranks) < 0 or len(set(ranks)) < len(ranks):
        if max(ranks) >= 0:
            print("warning: rank numbers are missing or repeated; numbering ranks by file order", file=sys.stderr)
        ranks = range(len(items))
    return dict(zip(ranks, items))
