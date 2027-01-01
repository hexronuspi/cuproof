import importlib.util
import sys


class _Finder:
    def __init__(self, targets: dict):
        self.targets = targets

    def find_spec(self, fullname, path, target=None):
        patch = self.targets.get(fullname)
        if patch is None:
            return None
        at = sys.meta_path.index(self)
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(at, self)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def _exec(module):
            orig_exec(module)
            patch(module)

        spec.loader.exec_module = _exec
        return spec


def hook_imports(targets: dict) -> None:
    for name, patch in targets.items():
        if name in sys.modules:
            patch(sys.modules[name])
    sys.meta_path.insert(0, _Finder(targets))
