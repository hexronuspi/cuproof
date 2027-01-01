import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys

if os.environ.get("CUPROOF_SERVING_OUT"):
    try:
        from cuproof.serving import install_serving_autohook

        install_serving_autohook(os.environ["CUPROOF_SERVING_OUT"])
    except Exception as exc:
        print(f"cuproof: serving autohook failed: {exc}", file=sys.stderr)

if os.environ.get("CUPROOF_PARALLELISM") or os.environ.get("CUPROOF_NAN_PROBE_EVERY"):
    try:
        import atexit

        from cuproof.core.importhook import hook_imports
        from cuproof.torch_hook import TorchTracker

        _tracker = TorchTracker(os.environ.get("CUPROOF_NAN_OUT"))
        if os.environ.get("CUPROOF_PARALLELISM"):
            atexit.register(_tracker.hook_parallelism().moe.drain, True)
        if _every := int(os.environ.get("CUPROOF_NAN_PROBE_EVERY", 0)):
            hook_imports({"torch.optim": lambda _mod: _tracker.watch_finite(_every)})
    except Exception as exc:
        print(f"cuproof: autohook failed: {exc}", file=sys.stderr)

_self_dir = str(Path(__file__).resolve().parent)
_other_paths = [p for p in sys.path if p and str(Path(p).resolve()) != _self_dir]
_spec = importlib.machinery.PathFinder.find_spec("sitecustomize", _other_paths)
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
