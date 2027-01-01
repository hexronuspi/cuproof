import json
import shutil
import subprocess
import sys
import textwrap
import types

import pytest

from cuproof.analysis import attribution as attr
from cuproof.core.native import display_name, read_events, read_summary
from cuproof.torch_hook import TorchTracker
import cuda_app
from cuda_app import PTX
from helpers import ROOT, cli, needs_gpu

SYM = "_Z12scale_kernelIfEvPT_f"
CUTLASS = "_ZN7cutlass7Kernel2INS_4gemm6kernel13GemmUniversalINS1_9GemmShapeILi128ELi64ELi8EEEfNS_6layout11ColumnMajorEfS7_EEEEvNT_6ParamsE"
CUTE = "_ZN7cutlass13device_kernelINS_4gemm6kernel13GemmUniversalIN4cute5ShapeIJSt17integral_constantIiLi128EES7_S6_IiLi64EEEEENS_6half_tENS_6layout8RowMajorESA_NSB_11ColumnMajorEEEEEvNT_6ParamsE"
needs_monitoring = pytest.mark.skipif(sys.version_info < (3, 12), reason="sys.monitoring needs 3.12")


@pytest.mark.parametrize(
    "symbol,short",
    [
        (CUTLASS, "cutlass::sgemm_128x64_nn"),
        ("_ZN7cutlass7Kernel2I42cutlass_80_simt_sgemm_128x64_8x5_nn_align1EEvNT_6ParamsE", "cutlass::sgemm_128x64_nn"),
        (CUTE, "cutlass::hgemm_128x128_tn"),
        ("_ZN2at6native12_GLOBAL__N_1L11relu_kernelIfEEvPT_i", "at::native::relu_kernel<float>"),
        ("_ZNK3FooIfE2opIdEEvT_i", "Foo<float>::op<double>"),
        ("_Z1fv", "f"),
        ("plain_c_name", "plain_c_name"),
        ("_Znot_a_symbol", "_Znot_a_symbol"),
    ],
)
def test_display_names(symbol, short):
    assert display_name(symbol) == short == display_name(symbol)


def test_long_template_arguments_are_dropped():
    sym = "_Z6kernelI" + "".join(f"8LongTy{i:02d}" for i in range(20)) + "Evv"
    assert display_name(sym) == "kernel<...>"


@needs_monitoring
def test_tagger_follows_lines_calls_and_returns(tmp_path):
    src = tmp_path / "model.py"
    src.write_text("def inner(op):\n    op()\n\ndef outer(op):\n    op()\n    inner(op); op()\n")
    ns, names, cur, seen = {}, [""], [0], []
    exec(compile(src.read_text(), str(src), "exec"), ns)

    def intern(n):
        names.append(n)
        return len(names) - 1

    op = eval("lambda: seen.append(cur[0])", {"seen": seen, "cur": cur})
    t = attr.SourceTagger(intern, lambda i: cur.__setitem__(0, i), lambda: (7, "enc.0")).start()
    try:
        for _ in range(3):
            ns["outer"](op)
    finally:
        t.stop()
    where = ["model.py:5 (outer)", "model.py:2 (inner)", "model.py:6 (outer)"]
    assert [names[i] for i in seen] == [f"enc.0 @ {w}" for w in where] * 3
    assert len(names) == len(set(names)) and cur[0] == 7


@needs_monitoring
@needs_gpu
def test_kernels_carry_layer_and_python_line(tmp_path):
    app = tmp_path / "train.py"
    app.write_text(textwrap.dedent("""
        import cuda_app
        from cuproof.torch_hook import TorchTracker
        gpu = cuda_app.Gpu()
        t = TorchTracker(source_lines=True)
        def forward():
            gpu.scale()
        with t.layer("enc.0"):
            forward()
        gpu.sync()
        t.remove_hooks()
        gpu.scale()
        gpu.sync()
    """))
    log = tmp_path / "t.cplog"
    r = cli("run", "--mode", "record", "--out", log, "--", sys.executable, app, PYTHONPATH=f"{ROOT}/python:{ROOT}/tests/python")
    assert r.returncode == 0, r.stderr
    launch_line = 1 + next(i for i, ln in enumerate(open(cuda_app.__file__)) if "getattr(self.cu" in ln)
    evs = [e for e in read_events(str(log)) if e["kernel"] == SYM]
    assert [(e["layer"], e["source"]) for e in evs] == [("enc.0", f"cuda_app.py:{launch_line} (call)"), ("", "")]
    k = read_summary(str(log))["kernels"][SYM]
    assert k["display"] == "scale_kernel<float>" and k["demangled"] == "void scale_kernel<float>(float*, float)"

    ptx = tmp_path / "k.ptx"
    ptx.write_bytes(PTX)
    r = cli("kernels", log, "--binary", ptx)
    assert json.loads(r.stdout)[SYM]["source"] == "/src/scale.cu:42"

    trace = tmp_path / "t.json"
    assert cli("export", log, "--perfetto", trace, "--prometheus", tmp_path / "m.prom").returncode == 0
    tr = json.loads(trace.read_text())
    assert tr["traceEvents"][0]["name"] == "scale_kernel<float>" and tr["otherData"][SYM] == "scale_kernel<float>"
    assert f'kernel="{SYM}",name="scale_kernel<float>"' in (tmp_path / "m.prom").read_text()


def test_triton_hook_and_cache(tmp_path, monkeypatch):
    class JITFunction:
        def __init__(self, fn):
            self.fn = fn

        def run(self, *args, **kwargs):
            return types.SimpleNamespace(metadata={"name": "relu", "num_warps": 4, "num_stages": 3})

    rt = types.ModuleType("triton.runtime")
    rt.JITFunction = JITFunction
    monkeypatch.setitem(sys.modules, "triton", types.ModuleType("triton"))
    monkeypatch.setitem(sys.modules, "triton.runtime", rt)
    t = TorchTracker(out_dir=str(tmp_path))
    layers = []
    t._intern_layer, t._set_layer_id = lambda n: layers.append(n.decode()) or len(layers), lambda _i: None
    orig = JITFunction.run
    undo = attr.hook_triton(t)

    def relu_impl():
        pass

    with t.layer("mlp"):
        JITFunction(relu_impl).run(None, BLOCK_SIZE=1024, x=object())
    undo()
    assert JITFunction.run is orig
    line = relu_impl.__code__.co_firstlineno
    assert layers == ["mlp", f"mlp @ test_attribution.py:{line} (relu_impl)"]
    rec = json.loads((tmp_path / "triton_kernels.jsonl").read_text())
    assert (rec["name"], rec["line"], rec["num_warps"], rec["num_stages"], rec["constants"]) == ("relu", line, 4, 3, {"BLOCK_SIZE": 1024})

    d = tmp_path / "cache" / "hash"
    d.mkdir(parents=True)
    (d / "scale.json").write_text(json.dumps({"name": SYM, "num_warps": 8}))
    (d / "scale.ptx").write_bytes(PTX)
    got = attr.triton_cache_sources(tmp_path / "cache")[SYM]
    assert (got["source_file"], got["line"], got["num_warps"]) == ("/src/scale.cu", 42, 8)
    s = attr.attach_sources({"kernels": {SYM: {}, "other": {}}}, triton={SYM: got})
    assert s["kernels"][SYM]["source"] == "/src/scale.cu:42" and s["kernels"]["other"] == {}


@needs_gpu
@pytest.mark.skipif(not shutil.which("nvcc") or not shutil.which("nvdisasm"), reason="needs the CUDA toolkit")
def test_cubin_line_table(tmp_path):
    src = tmp_path / "k.cu"
    src.write_text("template<class T> __global__ void scale_kernel(T* p, float a) {\n  *p *= a;\n}\ntemplate __global__ void scale_kernel<float>(float*, float);\n")
    for flag, want in ((["-lineinfo"], {SYM: f"{src}:1"}), ([], {})):
        out = tmp_path / "k.cubin"
        subprocess.run(["nvcc", *flag, "-arch=sm_120", "-cubin", str(src), "-o", str(out)], check=True)
        assert attr.binary_sources(out.read_bytes()) == want
