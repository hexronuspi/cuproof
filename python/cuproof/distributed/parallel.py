from collections import deque
from functools import lru_cache
import inspect
import os
from pathlib import Path
import re
import threading

from ..core.events import TELEMETRY, find_emitter
from ..core.importhook import hook_imports

ROLES = (
    ("ep", {"ep", "expert", "moe"}),
    ("pp", {"pp", "pipe", "pipeline"}),
    ("tp", {"tp", "mp", "tensor", "model"}),
    ("dp", {"dp", "data", "ddp", "fsdp"}),
)
_COLLECTIVES = (
    "allreduce", "allreduce_coalesced", "allgather", "_allgather_base", "allgather_coalesced",
    "allgather_into_tensor_coalesced", "reduce_scatter", "_reduce_scatter_base",
    "reduce_scatter_tensor_coalesced", "broadcast", "reduce", "gather", "scatter", "barrier",
)
_IB_ERRORS = frozenset((
    "symbol_error", "link_downed", "link_error_recovery", "port_rcv_errors", "port_xmit_discards", "port_xmit_wait",
    "out_of_sequence", "packet_seq_err", "local_ack_timeout_err", "rnr_nak_retry_err", "rp_cnp_handled", "np_cnp_sent",
))
_WORD_RE = re.compile(r"[^a-z]+")
_COMM_RE = re.compile(r"(\w+)\[([\d,]+)(?:-(\d+)(?::(\d+))?)?\](?:/(\d+)>(\d+))?")


def role_of(desc: str) -> str:
    words = set(_WORD_RE.split(desc.lower()))
    return next((role for role, keys in ROLES if keys & words), "")


def comm_tag(role: str, ranks: list[int], edge: tuple[int, int] | None = None) -> str:
    rs = sorted(ranks)
    step = rs[1] - rs[0] if len(rs) > 1 else 1
    if len(rs) > 1 and rs == list(range(rs[0], rs[-1] + 1, step)):
        span = f"{rs[0]}-{rs[-1]}" + (f":{step}" if step > 1 else "")
    else:
        span = ",".join(map(str, rs))
    return f"{role}[{span}]" + (f"/{edge[0]}>{edge[1]}" if edge else "")


@lru_cache(maxsize=4096)
def _parse_comm_cached(tag: str) -> tuple[str, tuple[int, ...] | None, tuple[int, int] | None]:
    m = _COMM_RE.fullmatch(tag)
    if not m:
        return role_of(tag), None, None
    role, lo, hi, step, src, dst = m.groups()
    ranks = tuple(range(int(lo), int(hi) + 1, int(step or 1))) if hi else tuple(int(r) for r in lo.split(","))
    return role, ranks, (int(src), int(dst)) if src else None


def parse_comm(tag: str) -> tuple[str, list[int] | None, tuple[int, int] | None]:
    role, ranks, edge = _parse_comm_cached(tag)
    return role, list(ranks) if ranks is not None else None, edge


class MoeRecorder:
    def __init__(self):
        self._emit = find_emitter()
        self._pending: deque = deque()

    def record(self, layer: str, counts, step: int = 0) -> None:
        ready = None
        if getattr(counts, "is_cuda", False):
            import torch

            counts = counts.detach().to("cpu", non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        self._pending.append((layer, step, counts, ready))
        self.drain()

    def record_indices(self, layer: str, idx, num_experts: int, step: int = 0) -> None:
        flat = idx.detach().flatten() + 1
        self.record(layer, flat.new_zeros(num_experts + 1).index_add_(0, flat, flat.new_ones(flat.shape))[1:], step)

    def drain(self, wait: bool = False) -> None:
        while self._pending and (wait or self._pending[0][3] is None or self._pending[0][3].query()):
            layer, step, counts, ready = self._pending.popleft()
            if ready is not None:
                ready.synchronize()
            values = counts.tolist() if hasattr(counts, "tolist") else counts
            self._emit(TELEMETRY, "moe:expert_tokens", [(0, 0, step, layer, i, int(v)) for i, v in enumerate(values)])


def _patch_moe(tracker, cls, method: str, pick) -> None:
    orig = getattr(cls, method, None)
    if not callable(orig) or hasattr(orig, "_cuproof"):
        return
    sig = inspect.signature(orig)
    names: dict[int, str] = {}

    def call(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        idx, n = pick(self, sig.bind(self, *args, **kwargs).arguments, out)
        layer = tracker.current_layer()[1] or names.setdefault(id(self), f"moe.{len(names)}")
        tracker.moe.record_indices(layer, idx, int(n), tracker._cur_step())
        return out

    call._cuproof = True
    setattr(cls, method, call)


class CommTagger:
    def __init__(self, tracker, dist):
        self.tracker, self.dist = tracker, dist
        self._groups: dict = {}
        self._tags: dict = {}

    def install(self) -> None:
        dist, orig = self.dist, self.dist.new_group
        if hasattr(orig, "_cuproof"):
            return

        def new_group(ranks=None, *args, **kwargs):
            pg = orig(ranks, *args, **kwargs)
            caller = inspect.currentframe().f_back.f_locals.get("group_name")
            role = role_of(str(kwargs.get("group_desc") or caller or ""))
            if role and isinstance(pg, dist.ProcessGroup):
                self._groups[pg] = (role, sorted(ranks if ranks is not None else range(dist.get_world_size())))
            return pg

        new_group._cuproof = True
        dist.new_group = new_group
        for meth in _COLLECTIVES:
            self._wrap(meth, "")
        for meth in ("alltoall", "alltoall_base"):
            self._wrap(meth, "ep")
        for meth in ("send", "recv"):
            self._wrap(meth, "pp", meth)

    def _lookup(self, pg) -> tuple[str, list[int]]:
        if pg not in self._groups:
            ranks = sorted(self.dist.get_process_group_ranks(pg))
            self._groups[pg] = (role_of(str(getattr(pg, "group_desc", ""))), ranks)
        return self._groups[pg]

    def _wrap(self, meth: str, hint: str, p2p: str = "") -> None:
        cls = self.dist.ProcessGroup
        orig = getattr(cls, meth, None)
        if orig is None:
            return

        def call(pg, *args, **kwargs):
            if self.tracker._comm_stack()[-1]:
                return orig(pg, *args, **kwargs)
            role, ranks = self._lookup(pg)
            edge = None
            if p2p:
                me, peer = self.dist.get_rank(), ranks[args[1]]
                edge = (me, peer) if p2p == "send" else (peer, me)
            key = (pg, hint, edge)
            tag = self._tags.get(key)
            if tag is None:
                tag = comm_tag(role or hint or "pg", ranks, edge)
                self._tags[key] = tag
            with self.tracker.comm(tag):
                return orig(pg, *args, **kwargs)

        setattr(cls, meth, call)


class IbPoller:
    def __init__(self, root: str = "/sys/class/infiniband", interval_s: float = 1.0):
        self.files = [
            p for d in ("counters", "hw_counters") for p in Path(root).glob(f"*/ports/*/{d}/*") if p.name in _IB_ERRORS
        ]
        self._labeled = [(p, f"ib:{p.parts[-5]}/{p.parts[-3]}/{p.name}") for p in self.files]
        self.interval_s, self._emit, self._stop = interval_s, find_emitter(), threading.Event()
        self._last = {p: v for p in self.files if (v := self._read(p)) is not None}

    @staticmethod
    def _read(p: Path) -> int | None:
        try:
            return int(p.read_text())
        except (OSError, ValueError):
            return None

    def poll(self) -> dict[str, int]:
        out = {}
        for p, label in self._labeled:
            cur = self._read(p)
            if cur is None:
                continue
            prev = self._last.get(p)
            self._last[p] = cur
            if prev is not None and cur > prev:
                out[label] = cur - prev
        for name, delta in out.items():
            self._emit(TELEMETRY, name, [(0, 0, 0, "", 0, delta)])
        return out

    def start(self) -> "IbPoller":
        if self.files:
            threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.poll()

    def stop(self) -> None:
        self._stop.set()


def install_parallel_hooks(tracker) -> IbPoller:
    by_name = lambda _self, a, _out: (a["topk_idx"], a["num_experts"])

    def deep_ep(mod):
        for meth in ("get_dispatch_layout", "low_latency_dispatch"):
            _patch_moe(tracker, mod.Buffer, meth, by_name)

    hook_imports(
        {
            "torch.distributed": lambda mod: CommTagger(tracker, mod).install(),
            "megablocks.layers.router": lambda mod: _patch_moe(
                tracker, mod.LearnedRouter, "forward", lambda s, _a, out: (out[-1], s.args.moe_num_experts)
            ),
            "vllm.model_executor.layers.fused_moe.layer": lambda mod: _patch_moe(
                tracker,
                mod.FusedMoE,
                "forward",
                lambda s, a, _out: (a["router_logits"].topk(s.top_k, dim=-1).indices, s.global_num_experts),
            ),
            "deep_ep.buffer": deep_ep,
        }
    )
    poller = IbPoller()
    if os.environ.get("LOCAL_RANK", "0") == "0":
        poller.start()
    return poller
