<div align="center">

<img src="docs/logo.svg" alt="cuproof" width="320" />

**A flight recorder for GPU programs**

[What it does](#what-cuproof-does) · [Install](#install) · [Normal runs](#normal-runs) · [Commands](#commands) · [Technical design](docs/DESIGN.md)

</div>

## What cuproof is for

A program that uses a GPU, such as a PyTorch training script or a vLLM server, runs as thousands of small GPU jobs called kernels. When training slows down, a request takes too long, or a loss becomes NaN, the cause is often in one of those kernels, and ordinary logs do not show them.

cuproof records them. It runs beside a program, notes what each kernel was and how long it took, and saves the result to a signed file. Its other commands read that file to explain a slowdown, compare two versions, or break down a slow request. cuproof can also save a single kernel with its inputs and run it again on its own.

It is meant for people who train models, run inference servers, write GPU kernels, or look after GPU machines.

## What cuproof does

| Situation | What cuproof provides |
| --- | --- |
| Training or inference is slow | The time spent in each kernel, and in each layer and step when the model is registered |
| An upgrade may have slowed things down | A `PASS`, `FAIL` or `INCONCLUSIVE` verdict that can stop a CI job |
| Some requests to a server are slow | Queue, prefill and decode time for each request, with the kernels behind them |
| A loss becomes NaN | The first layer that produced a bad value |
| The GPU runs out of memory | A report of which layers held the memory, and whether fragmentation was the cause |
| The GPU sits idle | The gaps, and what the CPU was doing during them |
| One kernel misbehaves | A file that replays that kernel without the model, data or framework |
| A kernel may be badly tuned | A search over launch settings that checks both speed and output |
| A GPU may be faulty | A calculation with a known answer, compared bit for bit |
| One rank slows a training cluster | The rank that arrived late, and the likely reason |

## How it works

`cuproof run` starts a program with a small C++ library that the CUDA driver loads. The library uses CUPTI, NVIDIA's profiling interface, to learn about each finished kernel, and writes a 64-byte record to shared memory. A separate worker process reads those records, runs any user rules, and writes the output file. The program itself needs no changes.

```mermaid
flowchart LR
    APP["GPU program<br/>+ recorder library"] --> SHM["Shared memory"] --> WK["Worker process"] --> OUT["Signed .cplog file"] --> CMD["diff · serving · explain · export"]
```

cuproof writes two kinds of file. A `.cplog` is the recording of a run. A `.cprepro` holds one captured kernel and its inputs.

## Install

cuproof needs Linux on x86-64, Python 3.10 or newer, CMake 3.25 or newer, a C++20 compiler, OpenSSL 3, zlib, and the CUDA Toolkit with CUPTI.

```bash
pip install .
```

## Normal runs

### Record a program

```bash
cuproof run --mode record --out train.cplog -- python train.py
cuproof kernels train.cplog
cuproof explain train.cplog
cuproof export train.cplog --perfetto trace.json
```

`kernels` lists each kernel with its timings, `explain` looks for likely causes of slowness, and `export` writes a timeline that opens at [ui.perfetto.dev](https://ui.perfetto.dev).

Without `--mode record`, cuproof keeps timing totals for the whole run but only the most recent kernels in detail. That default suits servers and long training jobs.

### Compare two versions

```bash
for i in 1 2 3 4 5; do
  cuproof run --out base$i.cplog -- python train.py
  cuproof run --out cand$i.cplog -- python train_new.py
done
cuproof diff --base base?.cplog --cand cand?.cplog --ci-gate --format markdown
```

The exit code is 0 for `PASS`, 1 for `FAIL`, and 2 for `INCONCLUSIVE`, which means the runs could not be compared fairly. By default, a change must reach 10% to count. The repository also includes a GitHub Action, [action.yml](action.yml), that runs the same check.

### Profile a vLLM or SGLang server

```bash
cuproof run --multi-process --mode record --serving-out spans.json --out server.cplog -- \
  python -m vllm.entrypoints.openai.api_server --model <model>
cuproof serving server.cplog --spans spans.json --format markdown
```

The report shows where each request spent its time and which kernels were responsible.

### Label kernels with their layer

```python
from cuproof.torch_hook import TorchTracker

tracker = TorchTracker()
tracker.register_model(model, backward=True)

for step, batch in enumerate(loader):
    with tracker.step(step):
        train_step(batch)
```

Recordings made with these lines in the training script show the layer and step for each kernel.

### Capture one kernel and replay it

```bash
cuproof run --capture-kernel "*gemm*" --capture-out gemm.cprepro -- python train.py
cuproof replay gemm.cprepro --dtype fp32
cuproof autotune gemm.cprepro --dtype fp32
```

`replay` runs the kernel alone and compares its output with the original. `autotune` looks for faster launch settings that keep the output correct.

A `.cprepro` contains real tensor data. Setting `CUPROOF_BUNDLE_KEY` encrypts it, and `--redact-tensors` removes the contents.

### Check a GPU

```bash
cuproof canary
```

The command exits with 0 if the answers are correct and 3 if they are wrong.

### Inspect live and recorded runs in the UI

```bash
cuproof ui --store runs --port 3000
```

Opens a live observability dashboard at `http://127.0.0.1:3000` backed directly by `.cplog` files, sidecar artifacts, and active `/dev/shm/cuproof-*` rings. For multi-node runs, aggregate remote instances concurrently:

```bash
cuproof ui --remote http://node1:3000 --remote http://node2:3000 --port 3000 --token "$CUPROOF_UI_TOKEN"
```

### Check that a recording is unchanged

```bash
cuproof verify train.cplog
cuproof verify train.cplog --key <public key>
```

cuproof signs each `.cplog` when it writes it, and its commands refuse to read one whose contents no longer match the signature. The first command prints the signer's public key. The second also confirms that a particular person or machine signed the file, using a public key obtained from them directly.

## Commands

| Command | Purpose |
| --- | --- |
| `run` | Record a program |
| `kernels`, `explain`, `export` | Read a recording, look for causes, or convert it to Perfetto, Parquet or Prometheus |
| `diff`, `baseline` | Compare runs, or save one as a baseline for rules |
| `serving` | Break down the time spent on each request |
| `straggler`, `merge` | Find the slow rank, or combine recordings |
| `verify` | Check a recording's signature |
| `replay`, `autotune`, `sdc`, `fp32-check` | Work with captured kernels |
| `canary`, `calibrate` | Check a GPU's correctness and speed |
| `nan-trace`, `provenance` | Trace a NaN through recorded buffers, or compare compiler metadata |
| `agent`, `webhook` | Record programs in Kubernetes |
| `ui` | Serve the live web UI on `:3000` (local store, SHM rings, or federated `--remote` nodes) |
| `mcp` | Let an AI assistant query recordings |

`cuproof <command> --help` lists the options. The design, file formats, rules, statistics and measurements are described in [docs/DESIGN.md](docs/DESIGN.md).

## License

cuproof is available under the [Apache License 2.0](LICENSE).

## Current limits

The [design document](docs/DESIGN.md#current-limits) gives the full list.
