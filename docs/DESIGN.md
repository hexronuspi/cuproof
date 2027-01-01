# cuproof technical design

This document explains how cuproof is built: how it records GPU work, what its files contain, and how each analysis reaches its result. The [README](../README.md) covers installation and everyday use.

## Contents

1. [Purpose](#1-purpose)
2. [Processes](#2-processes)
3. [Recording](#3-recording)
4. [Shared memory](#4-shared-memory)
5. [Rules and alerts](#5-rules-and-alerts)
6. [File formats](#6-file-formats)
7. [Signing](#7-signing)
8. [PyTorch integration](#8-pytorch-integration)
9. [Serving analysis](#9-serving-analysis)
10. [Comparing runs](#10-comparing-runs)
11. [Capture, replay and tuning](#11-capture-replay-and-tuning)
12. [Finding causes](#12-finding-causes)
13. [Hardware checks](#13-hardware-checks)
14. [Distributed training](#14-distributed-training)
15. [Deployment and integrations](#15-deployment-and-integrations)
16. [Measurements](#16-measurements)
17. [Repository layout and tests](#17-repository-layout-and-tests)
18. [Current limits](#current-limits)

## 1. Purpose

cuproof records the kernels a CUDA program runs and uses that record to answer practical questions: what the GPU was doing, why a run or request was slow, whether a new version is slower, where a bad value came from, and whether a proposed fix is both faster and correct.

Three decisions shape the design:

- **Recording is cheap.** The code that runs for every kernel is C++, does a small fixed amount of work, and never calls Python.
- **Analysis is separate.** File writing, user rules, alerts and reports run in other processes, so a failure there does not stop the recorded program.
- **Uncertain results are reported as uncertain.** Lost data or mismatched machines produce `INCONCLUSIVE`, not a number.

## 2. Processes

```mermaid
flowchart TD
    subgraph APP["Recorded program"]
        INJ["libcuproof_inject.so<br/>CUPTI, NVML, allocation tracking, capture"]
        VM["FastPathVM<br/>histograms and rule conditions"]
        INJ --> VM
    end
    SHM["Shared memory<br/>events, names, histograms, triggers"]
    subgraph WK["Worker process"]
        API["libcuproof_worker.so"]
        LOG[".cplog and .cprepro files"]
        API --> LOG
    end
    RULE["Rule process<br/>user Python"]
    AN["Analysis commands"]
    REP["cuproof-replay"]
    VM --> SHM --> API
    API <--> RULE
    LOG --> AN
    LOG --> REP
```

| Process | Role | If it fails |
| --- | --- | --- |
| Recorded program | Runs normally with `libcuproof_inject.so` loaded | If recording cannot start, the program runs without it |
| Worker | Drains shared memory, writes files, sends alerts | It is restarted, and the recording is marked `worker_restarted` |
| Rule process | Runs user rules | It is killed after `--rule-timeout-ms` (5,000 by default) and restarted |
| `cuproof-replay` | Runs captured kernels | The command reports an error; nothing else is affected |

The CUDA driver loads the recorder through the `CUDA_INJECTION64_PATH` variable. The recorder finds CUPTI, NVML and the CUDA driver at run time with `dlopen`, and hides its own symbols from the program.

Shared memory is reserved in full with `posix_fallocate` when it is created. A shortage therefore appears at startup, not as a crash later. Each recorded process needs about 40 MiB in `/dev/shm`.

With `--multi-process`, the first CUDA process uses the main shared-memory region and each further process creates its own. The worker finds these regions and merges them when it writes a file.

cuproof sends data over the network only when a webhook is configured. Its two servers, `agent` and `export --prometheus-port`, answer requests for metrics.

## 3. Recording

CUPTI reports each finished kernel with its name, start and end times, stream, device and graph identifiers. The recorder converts this into an event, updates the kernel's histogram, checks rule conditions, and writes the event to shared memory.

### Modes

| | `flight-recorder` (default) | `record` |
| --- | --- | --- |
| Timing totals per kernel | Whole run | Whole run |
| Individual events | The last `--window` (4,096 by default), and those around each rule trigger | All |
| Typical use | Servers and long jobs | Detailed investigation |

In `record` mode, the worker moves events to a temporary file as they arrive and packages them at exit. `--snapshot-interval-s` makes the worker write the output file periodically during the run.

### Controlling the cost

- `--sample N` records about N% of the time.
- `--max-overhead-pct N` keeps the estimated cost below N%. The recorder estimates its own load, first drops optional work, then shortens the part of the time it records. The recorded share is halved when the load is too high and rises in small steps when there is room, with a floor of 1%.

Both settings are stored in the file, and `diff` takes them into account. Neither can be combined with rules, which need every kernel.

### Other data

| Data | Source | Option |
| --- | --- | --- |
| Clocks, temperature, power, PCIe link, ECC errors, throttling | NVML polling | Always on |
| Device memory allocations and frees | CUDA driver callbacks | Always on |
| CPU stacks during idle gaps | eBPF, `perf`, or polling | `--host-stacks` |
| Hardware counters | CUPTI PM sampling, 1,000 to 5,000 Hz | `--pm-sampling` |
| Collective groups and tokens per expert | PyTorch hooks | `--parallelism` |

Only counters that can be collected in a single pass are used. The sampler adds them in priority order and switches to simpler alternatives when the preferred ones need more passes.

## 4. Shared memory

The structures in [`csrc/ipc/`](../csrc/ipc/) are fixed-layout C++ types used by both the recorder and the worker.

### Event

Each event is 64 bytes, one cache line.

| Offset | Field | Type | Meaning |
| ---: | --- | --- | --- |
| 0 | `event_id` | `uint64` | Sequence number |
| 8 | `timestamp_ns` | `uint64` | Start time |
| 16 | `correlation_id` | `uint64` | CUPTI correlation number |
| 24 | `name_id` | `uint32` | Kernel name, as an index into the name table |
| 28 | `payload_index` | `uint32` | Training step |
| 32 | `node_id` | `uint32` | Layer or phase name |
| 36 | `pid` | `uint32` | Process |
| 40 | `stream_id` | `uint32` | CUDA stream |
| 44 | `graph_node_id` | `uint32` | CUDA graph node, or communicator name outside a graph |
| 48 | `graph_id` | `uint32` | CUDA graph, or 0 |
| 52 | `device_id` | `uint16` | GPU |
| 54 | `kind` | `uint16` | 1 kernel, 2 telemetry, 3 allocation, 4 free |
| 56 | `flags` | `uint32` | Duration overflow, rule triggered, graph node |
| 60 | `duration_ns` | `uint32` | Duration, capped at about 4.29 seconds |

Telemetry events reuse the `correlation_id`, `stream_id` and `duration_ns` fields for their own values. `read_events` returns only kernels unless it is called with `telemetry=True`.

### Ring

Events go into a circular buffer with one writer and one reader and no locks. Its size is a power of two, 65,536 events by default.

The writer advances a `reserved` counter before it writes and a `head` counter afterwards. The reader copies events and then checks `reserved` to see whether any were overwritten during the copy. Two counters keep the outcomes apart: `overwritten_events` counts normal wraparound in flight-recorder mode, and `dropped_events` counts events the worker failed to read in time.

### Fixed capacities

| Structure | Capacity |
| --- | ---: |
| Names (kernels, layers, communicators) | 16,384 names, 8 MiB of text |
| Kernels with a histogram | 4,096 |
| Rules | 64 |
| Pending rule triggers | 1,024 |

Overflows are counted and stored in the recording.

### Histograms

Each kernel has a 1,728-bucket histogram. Times below 64 ns have a bucket each. Above that, every power of two is split into 64 buckets, so a bucket is at most 1.56% wide relative to its value. The p50, p95 and p99 values are interpolated within a bucket and kept between the recorded minimum and maximum. Histograms from several processes or ranks are combined by adding their buckets.

### Fast path

For most kernels, [`FastPathVM`](../csrc/inject/vm.h) updates the histogram, compares the duration with one cached threshold, and finishes. The full rule check runs only when the threshold is passed or a baseline is due for refresh. Names are looked up through a small cache keyed by pointer, so repeated kernels avoid string comparisons.

## 5. Rules and alerts

A rule pairs a condition with a Python function. The recorder checks conditions on kernels in C++; the worker checks the rest. The function runs in the rule process.

```python
import cuproof


@cuproof.rule(when=cuproof.kernel_end("*gemm*", where="duration_ns > 1.5 * baseline.p50_ns"))
def slow_matmul(event, ctx):
    ctx.emit_report(kernel=event.kernel_name, took_us=event.duration_ns / 1000)


@cuproof.rule(when=cuproof.nan_detected())
def loss_is_nan(event, ctx):
    ctx.fail_ci("loss became NaN")
```

```bash
cuproof run --rules rules.py --report report.json --out run.cplog -- python train.py
```

| Condition | Fires when |
| --- | --- |
| `kernel_end(name, where)` | A matching kernel finishes, optionally only past a time limit |
| `nan_detected()` | The reported loss is NaN or infinite, or a NaN watcher finds a bad value |
| `step_loss_spike(factor)` | The loss grows by that factor between reports |
| `gpu_idle_gap(min_ms)` | The GPU is idle for at least that long |
| `collective_stall(min_ms)` | A communication kernel takes at least that long |

`baseline.p50_ns` is the kernel's own median. It becomes available after `--warmup` launches (20 by default) and is recalculated from the whole run so far every 64 launches, or every `--warmup` launches if that is larger. `--baseline` loads a file saved by `cuproof baseline promote` and passes it to rule functions as `ctx.baseline`; it does not change the threshold above.

A rule can write to the report, make `cuproof run` exit with an error through `ctx.fail_ci`, capture the next matching kernel, run analyzers, or verify a suggested change. `--alert-jsonl` appends alerts to a file and `--alert-webhook` posts them to a URL.

## 6. File formats

Both formats are little-endian. cuproof creates the files with permissions that let only their owner read them.

### `.cplog`

| Order | Section | Contents |
| ---: | --- | --- |
| 1 | Header | Magic `0x63706c6f67000002`, version, mode, status and loss counters, environment, memory totals, section sizes |
| 2 | Names | Length-prefixed UTF-8 strings |
| 3 | Histograms | One per kernel |
| 4 | Processes | Process and parent process numbers |
| 5 | Events | 64-byte events, compressed with zlib |
| 6 | Signature | 104 bytes, described in [section 7](#7-signing) |

The current version is 11, and versions 7 to 10 can still be read. The environment section holds the GPU name, driver and CUDA versions, average clocks, peak temperature and power, PCIe link, ECC errors and throttling reasons.

Merging combines names and histograms, adds the counters, and orders events by time. When every input has a different rank, the merged events use the rank as their device number.

`cuproof export` converts a `.cplog` to Perfetto JSON, Parquet or Prometheus text. In Python, `read_summary` returns the totals, `read_events` returns events as dictionaries, and `iter_events` reads them in batches.

### `.cprepro`

A `.cprepro` contains what is needed to run one kernel launch, or one CUDA graph, again:

- the kernel's machine code, and its PTX when the program included it;
- grid, block, shared-memory, cluster and other launch settings;
- parameters, input buffers and module globals;
- the output buffers from the original run, used as the reference;
- the positions of device pointers and tensor maps, so they can be corrected for new addresses;
- the source GPU and the kernel's original duration.

The contents are compressed with zlib. The current version is 5, and versions 3 and 4 can still be read. The uncompressed size limit is 2 GiB.

When `CUPROOF_BUNDLE_KEY` is set, the file is encrypted with AES-256-GCM, using a key derived by scrypt (`N=16384, r=8, p=1`). The temporary file used during capture is encrypted with ChaCha20 under a one-time key. `--redact-tensors` replaces buffer contents with zeros and leaves out the reference output, while keeping sizes and launch settings.

## 7. Signing

The worker signs every `.cplog` as the last step of writing it, using Ed25519. The code is in [`seal.cpp`](../csrc/worker/seal.cpp).

| Bytes | Contents |
| ---: | --- |
| 8 | Magic `CPSEAL01` |
| 32 | Public key |
| 64 | Signature over the magic and the SHA-256 of everything before this section |

All readers use one function to open a `.cplog`, and that function checks the signature. If the contents have changed, the file is rejected.

| Setting | Effect |
| --- | --- |
| `CUPROOF_SIGNING_KEY` | Path of the private key. The default is `~/.config/cuproof/signing_key.pem`, created on first use |
| `CUPROOF_TRUSTED_KEYS` | Comma-separated public keys. When set, every command rejects files that are unsigned or signed by anyone else |
| `cuproof verify <file>` | Prints the signer. Exits with 0 if signed, 1 if unsigned, 2 if rejected |
| `cuproof verify <file> --key <key>` | Also requires that signer |

The public key should come from the signer through a separate channel, because the copy inside the file only shows which key was used. In containers, the private key is best mounted as a secret so that recordings keep the same signer. A merged file is signed by whoever merged it, after its inputs have been checked.

## 8. PyTorch integration

[`TorchTracker`](../python/cuproof/torch_hook.py) adds model information to a recording.

| Call | Effect |
| --- | --- |
| `register_model(model, backward=True)` | Labels kernels with their layer in the forward and backward passes |
| `step(n)` | Labels kernels with the training step |
| `wrap_optimizer(opt)` | Labels optimizer kernels |
| `report_loss(step, loss)` | Supplies the loss to rules |
| `watch_nan(model)` | Finds the first layer whose output is not finite |
| `watch_finite(every=n)` | Checks layer outputs and gradients on the GPU every `n` steps without waiting for the result |
| `hook_parallelism()` | Labels collectives with their group, and records tokens per expert |
| `TorchTracker(source_lines=True)` | Records the line of code behind each kernel |
| `TorchTracker(memory=True)` | Records allocation history for out-of-memory reports |

Under `cuproof run`, `--nan-probe-every N` enables the GPU check without changes to the script. After a CUDA out-of-memory error, cuproof writes `<out>.oom_report.json` showing which layers held memory, how usage changed, and whether fragmentation caused the failure.

`CheckpointManager` keeps a rolling set of checkpoints, three by default. With `canary=True`, it refuses to save one when the GPU fails the correctness check.

## 9. Serving analysis

`--serving-out` adds an import hook to the recorded program. When vLLM or SGLang is imported, the hook wraps the functions that run each batch, and writes the start and end of every queue, prefill and decode phase. In vLLM these functions are in `LLMEngine` and `EngineCore`; in SGLang they are `run_batch` and `process_batch_result` of `Scheduler`. Overlapping SGLang batches are adjusted so that no time is counted twice.

Phase records are written as one JSON line per step. Each process keeps its own file, which is rotated at 256 MiB. Other servers can record the same information with `RequestTracker`:

```python
from cuproof.serving import RequestTracker

tracker = RequestTracker("spans.json")
with tracker.track_batch(["req-1", "req-2"], "decode"):
    run_decode_batch()
tracker.save()
```

`cuproof serving` matches kernels to phases by time, GPU and process. A batch's kernel time is divided equally among its requests. Kernels that match no request are reported as `unattributed_events`. The result for each request includes queue, prefill and decode time, time to first token, time per output token, and the kernels that took longest.

The hook also records key-value cache use, prefix hits and preemptions. `cuproof serving --merge-nodes` joins recordings from separate prefill and decode servers, including the transfer between them.

## 10. Comparing runs

`cuproof diff` compares a baseline group with a candidate group in three stages.

**Integrity.** The result is `INCONCLUSIVE` if any run lost events, had a CUPTI error, restarted its worker, exceeded a fixed capacity, skipped a process, or recorded no kernels. A run that ended abruptly causes a warning, unless it has fewer than 80% of the launches of the largest run, in which case it is treated as truncated.

**Environment.** The result is `INCONCLUSIVE` if the runs used different GPU models, drivers, CUDA versions or PCIe links, or if ECC errors or thermal throttling occurred. With several runs per side, a power cap or a median clock change above 5% causes a warning.

**Statistics.** With several runs per side, cuproof compares the median of each kernel's p50 values and applies a two-sided Mann-Whitney U test. The test is exact for up to 12 runs in total and uses a normal approximation above that. Four runs per side are the minimum at the 5% level, and five are recommended. A regression must be statistically significant and reach `--min-delta`, 10% by default. Total time, p99 and newly added kernels are checked as well. With one run per side, the values are compared directly against `--min-delta`.

| Verdict | Exit code with `--ci-gate` |
| --- | ---: |
| `PASS` | 0 |
| `FAIL` | 1 |
| `INCONCLUSIVE` | 2 |

Alternating baseline and candidate runs spreads the effect of a warming GPU across both sides.

## 11. Capture, replay and tuning

### Capture

`--capture-kernel` takes a name pattern. When a matching kernel is launched, the recorder waits for earlier work on the stream, copies the buffers that the kernel's parameters point to, lets the kernel run, and copies the buffers again as the reference output. `--max-snapshot-mb` limits the size, 256 MiB by default. CUDA graphs, tensor maps, module globals and pointers stored inside buffers are handled.

### Replay

`cuproof-replay` loads the kernel, allocates its buffers, corrects the pointers, and runs five warm-up launches followed by the timed trials, 20 by default. Inputs are restored before every launch, and the L2 cache is flushed before each timed one. The output is compared with the reference byte by byte, or by largest absolute difference when `--dtype` names a number format.

The kernel's machine code is used when the GPU generation matches. Otherwise the driver compiles the PTX, which works on the generation it was built for and newer ones. `--compare-gpus` runs the same file on several GPUs. Event timing adds about 10 µs, so a speedup is marked unreliable when either time is below 100 µs.

### Verifying a change

Baseline and candidate trials run in four alternating rounds. The result is one of:

| Status | Meaning |
| --- | --- |
| `CONFIRMED` | At least 2% faster, a 95% bootstrap interval above zero, p ≤ 0.05, and correct output |
| `NO_EFFECT` | Correct output without a proven speedup |
| `REJECTED_ACCURACY` | The output differs by more than the allowed amount, or contains new non-finite values |
| `UNVERIFIED_NO_REF` | The file has no reference output |

### Autotuning

`cuproof autotune` first tries each legal block size, shared-memory size and cluster size with three quick trials. It discards settings that fail or change the output, and combines the best two of each kind. The top five are then verified as above, with the significance level divided by the number of finalists.

For Triton kernels, `--triton file.py:kernel --triton-spec spec.json` recompiles the source for each combination:

```json
{
  "signature": {"x": "*fp32", "y": "*fp32", "n": "i32"},
  "constants": {},
  "extent": {"BLOCK_N": 1048576},
  "sweep": {"BLOCK_N": [64, 256, 1024], "num_warps": [1, 4, 8]}
}
```

`extent` gives the problem size that each block constant divides. The result applies to the captured inputs.

## 12. Finding causes

`cuproof explain` runs four analyzers. Each returns a cause, supporting evidence and a confidence level. A cause starts as `SUSPECTED` and becomes `CONFIRMED` when a test such as a verified replay supports it.

| Analyzer | Looks for |
| --- | --- |
| `env` | Throttling, clock drops and changes in launch counts |
| `memory` | Repeated allocation during steady running, growth against a baseline, and blocks never freed |
| `roofline` | Whether kernels are limited by compute or memory, from measured counters when available |
| `host_bubble` | Idle gaps, and the CPU stacks recorded during them |

With hardware counters, kernels are labelled `COMPUTE_BOUND`, `MEMORY_BOUND`, `L2_THRASHING`, `TENSOR_CORE_UNDERUTILIZED` or `UNDERUTILIZED`. A counter sample is assigned to a kernel only if that kernel filled at least 90% of the sampling window.

Further tools cover particular problems:

| Tool | Method |
| --- | --- |
| `nan-trace` | Follows buffer reads and writes backward from a bad value to its origin |
| `fp32-check` | Compares low-precision and FP32 versions of a kernel to separate overflow from an algorithm error |
| `sdc` | Replays a kernel several times and checks that the output never changes |
| `provenance` | Compares Triton metadata or XLA fusion output between builds |
| `ablation.py` | Masks weights and accepts the change only if model quality stays within its limits |

Custom analyzers can be written in Python with `@cuproof.analyzer`, or in C++ through [`plugin_abi.h`](../include/cuproof/plugin_abi.h).

## 13. Hardware checks

`cuproof canary` multiplies matrices of exact integers in FP16, BF16 and FP8, and runs a separate arithmetic kernel on every streaming multiprocessor (SM). The correct results are known in advance and are the same on every GPU generation, so any difference points to a fault. A failing GPU is recorded in a taint file, and the command exits with 3. `--every-s` repeats the check, and `--canary-idle-s` on `cuproof run` performs it while the GPU is idle.

`cuproof calibrate` measures the speed of each SM, memory and L2 bandwidth, matrix multiplication throughput, and links between GPUs. A value is reported as an outlier when its distance from the median exceeds both `3.5 × 1.4826 × MAD` and `--min-gap` percent of the median (5% by default), where MAD is the median absolute deviation.

## 14. Distributed training

Each rank writes its own recording. `cuproof straggler` matches the same collective across ranks and works out who arrived late and who waited.

Clocks on different machines are aligned using collectives, which finish at nearly the same moment on every rank. Groups that share ranks extend the alignment to machines that never communicate directly. Point-to-point transfers between machines that cannot be aligned are listed separately and not analyzed.

| Cause | Evidence |
| --- | --- |
| `compute_skew` | One rank reached the collective late; an overloaded expert on that rank is named if there is one |
| `pipeline_bubble` | A pipeline stage waited for its input |
| `pipeline_backpressure` | A pipeline stage waited for the next stage |
| `network_stall` | All ranks arrived on time but the transfer was slow; InfiniBand counters are attached |

`cuproof diff --ranks` finds kernels that are slower on one rank, and `cuproof calibrate --fleet` compares calibration results across machines.

## 15. Deployment and integrations

**Kubernetes.** `cuproof webhook` is an admission webhook that acts on pods labelled `cuproof.dev/inject: "true"`. It mounts the recorder into the container that uses a GPU and adds a sidecar running `cuproof agent`, which serves Prometheus metrics on port 9464. The annotation `cuproof.dev/serving: "true"` also enables the serving hook. The sidecar takes the user ID set on the application container. The Helm chart is in [`deploy/helm/cuproof`](../deploy/helm/cuproof).

```bash
bash packaging/build_wheel.sh
docker build -f deploy/Dockerfile -t cuproof-agent:0.1.0 .
helm install cuproof deploy/helm/cuproof
```

**CI.** [`action.yml`](../action.yml) runs `cuproof diff` as a GitHub Action and adds the result to the job summary.

**AI assistants.** `cuproof mcp --store <dir>` serves recordings over the Model Context Protocol. File access is limited to the store directory. The tool that runs code is disabled unless `CUPROOF_MCP_ALLOW_EXEC=1` is set.

## 16. Measurements

All figures come from RTX 50-series GPUs with CUDA 13 on Linux.

### Recording cost

The first table compares the same program with and without cuproof on an RTX 5060, using the median of five alternating runs in flight-recorder mode.

| Time per kernel | Without cuproof | With cuproof | Added |
| --- | ---: | ---: | ---: |
| Short | 1.38 µs | 2.04 µs | 47% |
| Medium | 7.10 µs | 7.21 µs | 1.6% |
| Long | 64.3 µs | 64.5 µs | 0.3% |

Most of this is the cost of CUPTI. The part that belongs to cuproof, measured by `bench_overhead`, is about 4.2 ns per kernel on the same machine; the best figure recorded during development is 2.92 ns.

### Accuracy

| Comparison | Result |
| --- | --- |
| Kernel launches against `torch.profiler` | 30,570 of 30,570 matched, across 92 kernels |
| vLLM request time | 329 ms attributed, 344 ms measured |
| SGLang request time | 320 ms attributed, 324 ms measured |

### Reading and analysis

The first three rows are medians measured with signing enabled. The others were recorded earlier in development.

| Operation | Workload | Time |
| --- | --- | ---: |
| Merge | 2 × 50,100 events | 25.6 ms |
| Perfetto export | 50,100 events | 5.1 ms |
| `read_events` | 50,100 events | 33.3 ms |
| Request analysis | 50,000 events, 2,000 phases | 202 ms |
| `diff` with several runs | 10 runs × 2,000 kernels | 17.0 ms |
| Idle gap detection | 50,000 events | 18.8 ms |
| Straggler analysis | 4 ranks × 5,000 events | 12.4 ms |
| Backward NaN trace | 20,000 events | 7.5 ms |

## 17. Repository layout and tests

```text
csrc/ipc/         Shared-memory structures, histograms, rule conditions
csrc/inject/      Recorder library loaded into the program
csrc/worker/      File formats, signing, CPU stacks, replay program
csrc/gpu/         Canary, calibration, finite-value and statistics kernels
csrc/bpf/         eBPF stack sampler
include/cuproof/  C++ analyzer interface
python/cuproof/   Command line, worker, rules, analysis and integrations
deploy/           Container image and Helm chart
packaging/        Wheel build
tests/            C++ and Python tests
```

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
pytest -m "not speed"
pytest -m speed
```

The `speed` tests check timings and are meant to run alone on an idle GPU. The tests in `test_real_torch.py` run when PyTorch with CUDA is installed.

## Current limits

cuproof has been run only on RTX 50-series GPUs (SM120) with CUDA 13. The code for SM80, SM86, SM89, SM90 and SM100 GPUs and for CUDA 12 is written but has not been run on that hardware or version, and the same is true of multiple GPUs or machines, InfiniBand counters, hardware counter sampling, `perf` and eBPF stacks, a live Kubernetes cluster, and the MegaBlocks, DeepEP, NIXL and Mooncake hooks; distributed analysis has been tested with simulated recordings. Only one CUPTI subscriber can be active in a program, so cuproof cannot record alongside `torch.profiler` or Nsight. Hardware counters need administrator rights unless the NVIDIA driver is configured to allow them. The recorder runs inside the program it records, so process separation does not protect against a fault in the recorder itself, and capturing a kernel pauses its stream. Some launches cannot be captured, including certain cuBLASLt kernels that pass parameters in a single buffer. The vLLM and SGLang hooks wrap internal functions and may need updating when those projects change. Because a rule's baseline is recalculated during the run, a gradual slowdown raises the baseline with it and may not trigger the rule. `diff` tests each kernel separately without correcting for the number of kernels, and a comparison of one run per side involves no statistical test, even though it reports a p-value of 0. A signature shows that a `.cplog` has not changed since it was signed, but it does not prove when the recording was made or stop the key's owner from signing false data; without `CUPROOF_TRUSTED_KEYS`, a file with its signature removed opens with a warning, and a file signed again with another key is accepted. Captured kernels, exports, reports, and other files saved beside a recording are not signed. The agent's metrics endpoint has no authentication and listens on all network interfaces by default.
