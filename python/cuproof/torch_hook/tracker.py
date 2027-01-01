from bisect import bisect_right
from contextlib import contextmanager
import json
from pathlib import Path
import threading
import time

from ..distributed.parallel import MoeRecorder, install_parallel_hooks
from .bindings import _find_inject_fns, _find_set_comm
from .nan_watch import install_nan_watch


class TorchTracker:
    def __init__(self, out_dir: str | None = None, nvtx: bool = False, source_lines: bool = False, memory: bool = False):
        self.out_dir = Path(out_dir) if out_dir else None
        self.nvtx = nvtx
        self.params: dict[int, dict] = {}
        self._param_starts: list[int] = []
        self._param_ranges: list[tuple[int, dict]] = []
        self._param_idx_dirty = False
        self.steps: list[dict] = []
        self.nan_events: list[dict] = []
        self._handles: list = []
        self._tls = threading.local()
        self._layer_ids: dict[str, int] = {}
        self._set_comm = _find_set_comm()
        self.moe = MoeRecorder()
        self._nvtx_push = None
        self._nvtx_pop = None
        (
            self._set_step,
            self._set_layer,
            self._intern_layer,
            self._set_layer_id,
            self._report_loss,
            self._poll_capture,
        ) = _find_inject_fns()
        if nvtx:
            try:
                import torch

                if hasattr(torch, "cuda") and hasattr(torch.cuda, "nvtx"):
                    self._nvtx_push = torch.cuda.nvtx.range_push
                    self._nvtx_pop = torch.cuda.nvtx.range_pop
            except ImportError:
                pass
        self._layer_names: dict[int, str] = {0: ""}
        self._tagger = self.finite = None
        if memory:
            from ..memory.memory_history import MemoryHistory

            self.memory = MemoryHistory(self).start()
        if source_lines and self._set_layer_id is not None:
            from ..analysis.attribution import SourceTagger

            self._tagger = SourceTagger(self._intern, self._set_layer_id, self.current_layer).start()

    def current_layer(self) -> tuple[int, str]:
        lid = self._layer_stack()[-1]
        return lid, self._layer_names.get(lid, "")

    def _layer_stack(self) -> list[int]:
        st = getattr(self._tls, "layer_stack", None)
        if st is None:
            st = [0]
            self._tls.layer_stack = st
        return st

    def _comm_stack(self) -> list[str]:
        st = getattr(self._tls, "comm_stack", None)
        if st is None:
            st = [""]
            self._tls.comm_stack = st
        return st

    def _cur_step(self) -> int:
        return int(getattr(self._tls, "step", 0))

    def _intern(self, name: str) -> int:
        lid = self._layer_ids.get(name)
        if lid is not None:
            return lid
        lid = int(self._intern_layer(name.encode())) if self._intern_layer is not None else 0
        self._layer_ids[name] = lid
        self._layer_names[lid] = name if lid else ""
        return lid

    def register_model(self, model, backward: bool = False, leaf_only: bool = False) -> dict[int, dict]:
        self.params.clear()
        self._param_idx_dirty = True
        for idx, (name, p) in enumerate(model.named_parameters(), 1):
            self.params[idx] = {
                "param_id": idx,
                "name": name,
                "ptr": int(p.data_ptr()),
                "nbytes": int(p.numel() * p.element_size()),
                "shape": list(p.shape),
                "stride": list(p.stride()),
                "dtype": str(p.dtype),
            }
        set_lid = self._set_layer_id
        nvtx_push = self._nvtx_push
        for name, mod in model.named_modules():
            if not name:
                continue
            if leaf_only and hasattr(mod, "children") and any(True for _ in mod.children()):
                continue
            fwd_id = self._intern(name)
            if hasattr(mod, "register_forward_pre_hook") and hasattr(mod, "register_forward_hook"):
                if set_lid is not None and nvtx_push is None:
                    def _pre(_m, _i, lid=fwd_id):
                        self._layer_stack().append(lid)
                        set_lid(lid)

                    def _post(_m, _i, _o):
                        st = self._layer_stack()
                        if len(st) > 1:
                            st.pop()
                        set_lid(st[-1])

                    self._handles.append(mod.register_forward_pre_hook(_pre))
                    try:
                        self._handles.append(mod.register_forward_hook(_post, always_call=True))
                    except TypeError:
                        self._handles.append(mod.register_forward_hook(_post))
                else:
                    self._handles.append(
                        mod.register_forward_pre_hook(lambda _m, _i, n=name, l=fwd_id: self._enter(n, l))
                    )
                    try:
                        self._handles.append(
                            mod.register_forward_hook(lambda _m, _i, _o: self._exit(), always_call=True)
                        )
                    except TypeError:
                        self._handles.append(
                            mod.register_forward_hook(lambda _m, _i, _o: self._exit())
                        )
            if (
                backward
                and hasattr(mod, "register_full_backward_pre_hook")
                and hasattr(mod, "register_full_backward_hook")
            ):
                bwd_name = f"{name}.bwd"
                bwd_id = self._intern(bwd_name)
                if set_lid is not None and nvtx_push is None:
                    def _bpre(_m, _go, lid=bwd_id):
                        self._layer_stack().append(lid)
                        set_lid(lid)

                    def _bpost(_m, _gi, _go):
                        st = self._layer_stack()
                        if len(st) > 1:
                            st.pop()
                        set_lid(st[-1])

                    self._handles.append(mod.register_full_backward_pre_hook(_bpre))
                    self._handles.append(mod.register_full_backward_hook(_bpost))
                else:
                    self._handles.append(
                        mod.register_full_backward_pre_hook(
                            lambda _m, _go, n=bwd_name, l=bwd_id: self._enter(n, l)
                        )
                    )
                    self._handles.append(
                        mod.register_full_backward_hook(lambda _m, _gi, _go: self._exit())
                    )
        if self.out_dir:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "params.json").write_text(json.dumps(list(self.params.values()), indent=2) + "\n")
        return self.params

    def lookup_param(self, ptr: int) -> dict | None:
        if not self.params:
            return None
        if self._param_idx_dirty or len(self._param_starts) != len(self.params):
            ordered = sorted(self.params.values(), key=lambda x: x["ptr"])
            self._param_starts = [x["ptr"] for x in ordered]
            self._param_ranges = [(x["ptr"] + x["nbytes"], x) for x in ordered]
            self._param_idx_dirty = False
        idx = bisect_right(self._param_starts, ptr) - 1
        if idx >= 0 and ptr < self._param_ranges[idx][0]:
            return self._param_ranges[idx][1]
        return None

    def _enter(self, name: str, lid: int):
        self._layer_stack().append(lid)
        if self._set_layer_id is not None:
            self._set_layer_id(lid)
        elif self._set_layer is not None:
            self._set_layer(name.encode())
        if self._nvtx_push:
            self._nvtx_push(f"cuproof:layer={name}")

    def _exit(self):
        if self._nvtx_pop:
            self._nvtx_pop()
        st = self._layer_stack()
        if len(st) > 1:
            st.pop()
        if self._set_layer_id is not None:
            self._set_layer_id(st[-1])

    def _enter_layer(self, name: str):
        self._enter(name, self._intern(name))

    def _exit_layer(self):
        self._exit()

    @contextmanager
    def layer(self, name: str):
        lid = self._intern(name)
        self._enter(name, lid)
        try:
            yield
        finally:
            self._exit()

    @contextmanager
    def comm(self, name: str):
        set_comm = self._set_comm or (lambda _name: None)
        st = self._comm_stack()
        st.append(name)
        set_comm(name.encode())
        try:
            yield
        finally:
            st.pop()
            set_comm(st[-1].encode())

    def record_moe_routing(self, layer: str, expert_counts) -> None:
        self.moe.record(layer, expert_counts, self._cur_step())

    def hook_parallelism(self) -> "TorchTracker":
        self._ib_poller = install_parallel_hooks(self)
        return self

    def wrap_optimizer(self, optimizer, name: str = "optimizer"):
        lid = self._intern(name)
        orig_step = optimizer.step

        def _wrapped(*args, **kwargs):
            self._enter(name, lid)
            try:
                return orig_step(*args, **kwargs)
            finally:
                self._exit()

        optimizer.step = _wrapped
        return optimizer

    def _refresh_inject_fns(self):
        fns = _find_inject_fns()
        for attr, fn in zip(
            ("_set_step", "_set_layer", "_intern_layer", "_set_layer_id", "_report_loss", "_poll_capture"), fns
        ):
            if getattr(self, attr) is None:
                setattr(self, attr, fn)

    def report_loss(self, step_num: int, loss: float):
        if self._report_loss is None:
            self._refresh_inject_fns()
        if self._report_loss:
            self._report_loss(int(step_num), float(loss))

    @contextmanager
    def step(self, step_num: int, loss: float | None = None):
        t0 = time.monotonic_ns()
        if self._set_step is None:
            self._refresh_inject_fns()
        self._tls.step = int(step_num)
        if self._set_step:
            self._set_step(int(step_num))
        if loss is not None and self._report_loss:
            self._report_loss(int(step_num), float(loss))
        if self._nvtx_push:
            self._nvtx_push(f"cuproof:step={step_num}")
        rec = {"step": step_num, "start_ns": t0, "loss": loss}
        try:
            yield rec
        finally:
            if self._nvtx_pop:
                self._nvtx_pop()
            self.moe.drain()
            self._tls.step = 0
            if self._set_step:
                self._set_step(0)
            rec["end_ns"] = time.monotonic_ns()
            self.steps.append(rec)
            if self.out_dir:
                self.out_dir.mkdir(parents=True, exist_ok=True)
                with (self.out_dir / "steps.jsonl").open("a") as f:
                    f.write(json.dumps(rec) + "\n")

    def watch_nan(
        self,
        model,
        check_every: int = 1,
        on_nan=None,
        capture_glob: str = "*",
        capture_out: str | None = None,
        max_bytes: int = 256 << 20,
    ):
        return install_nan_watch(
            self,
            model,
            check_every=check_every,
            on_nan=on_nan,
            capture_glob=capture_glob,
            capture_out=capture_out,
            max_bytes=max_bytes,
        )

    def watch_finite(self, every: int = 1, **options):
        from ..gpu.finite_watchdog import FiniteWatchdog

        self.finite = FiniteWatchdog(self, every, **options).install()
        return self

    def remove_hooks(self):
        if self._tagger is not None:
            self._tagger.stop()
            self._tagger = None
        for h in (*self._handles, *(self.finite.handles if self.finite else ())):
            h.remove()
        self._handles.clear()
        self._layer_stack()[:] = [0]


def install(
    model,
    out_dir: str | None = None,
    nvtx: bool = False,
    backward: bool = False,
    leaf_only: bool = False,
    source_lines: bool = False,
) -> TorchTracker:
    tracker = TorchTracker(out_dir=out_dir, nvtx=nvtx, source_lines=source_lines)
    tracker.register_model(model, backward=backward, leaf_only=leaf_only)
    return tracker
