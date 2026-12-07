# KernelForge

KernelForge is a library and performance lab for hand-written CUDA C++ and Triton kernels covering the core operators
of a Transformer block: GEMM, softmax, LayerNorm, RMSNorm, fused residual-add+norm, and attention. Every kernel is
checked against a float64/fp32 reference, benchmarked with a reproducible harness on NVIDIA L40S and A100 GPUs, and its
performance is explained with compiler and profiler evidence.

This is a learning and measurement project, not a replacement for cuBLAS or FlashAttention. The results below show
where the kernels reach those libraries and where they fall short.

**Contents:**
- [Results](#results)
- [Architecture](#architecture)
- [Operators](#operators)
- [Install](#install)
- [Quickstart](#quickstart)
- [Validation](#numerical-validation)
- [Benchmarks](#benchmark-methodology)
- [Profiling](#profiling)
- [SLURM](#running-on-a-slurm-cluster)
- [Testing](#testing)
- [Limitations](#limitations)
- [Docs](#documentation)

## Why
Library kernels hide the decisions that determine performance: tiling, data movement between memory levels, which
instructions are issued, occupancy versus instruction-level parallelism, and numerical precision. This project makes
those decisions explicit in CUDA, implements the same ops in Triton, and measures what each decision buys. The
measurements are on real data-center GPUs, with correctness checks and raw data committed alongside the code.

## Results
These are medians of CUDA-event timings with L2 flushed between reps. Full tables and plots are in
[`benchmarks/reports/`](benchmarks/reports/summary.md), and the analysis is in
[`docs/engineering-report.md`](docs/engineering-report.md).

**Matmul at 4096³ (TFLOPS, L40S).** Each cell is the median of 3 runs. L40S dense FP16/BF16 Tensor Core peak is 362
TFLOPS; FP32 peak is 91.6.

| variant | idea | fp32 | fp16 | bf16 |
|---|---|---|---|---|
| `naive` | 1 thread per output | 5.1 | 5.1 | 5.1 |
| `tiled` | shared-memory tiles | 4.6 | 4.8 | 4.8 |
| `regblock` | 128×128 block, 8×8 outputs/thread in registers | **35.2** | 37.6 | 37.2 |
| `wmma` | Tensor Cores (WMMA API) | — | 90.2 | 76.7 |
| `wmma_pipe` | + 3-stage `cp.async` pipeline | — | 147.4 | 123.7 |
| `mma_pipe` | PTX `ldmatrix` + `mma.sync`, swizzled smem | — | **172.6** | **181.7** |
| Triton (autotuned) | | 39.1 | 210.3 | 221.3 |
| cuBLAS (`torch.matmul`) | | 41.6 | 219.9 | 234.8 |

On A100 the same progression measured 14.7, 37.1, 98.3 and 128.8 TFLOPS for `regblock`, `wmma`, `wmma_pipe` and
`mma_pipe`, against 199.2 for cuBLAS (fp16).

**Normalization (bf16, 16384×4096, µs).** These kernels are memory-bound. On L40S, CUDA, Triton and torch all
converge to ~650 GB/s, which is about 93% of the board's measured copy bandwidth.

| op | L40S CUDA | L40S Triton | L40S torch | A100 CUDA | A100 Triton | A100 torch |
|---|---|---|---|---|---|---|
| layer_norm | 414 | 412 | 413 | **208** | 227 | 236 |
| add_rms_norm (fused) | **834** | 839 | 1024 | **394** | 424 | 521 |

**Attention (causal, B=1 H=8 N=16384 D=128, fp16, ms).**

| impl | L40S | A100 | peak memory |
|---|---|---|---|
| CUDA-core tiled | 36.1 | 76.3 | 32 MiB |
| CUDA `wmma` | 7.77 | 12.1 | 32 MiB |
| Triton | **2.98** | 4.22 | 32 MiB |
| SDPA flash | 3.43 | **3.83** | 33 MiB |
| SDPA cuDNN | **2.98** | 4.00 | 32 MiB |
| explicit reference | 107.8 | 69.1 | 12.3 GiB |

**Host↔device.**
- Pinned H2D reaches 25.2 GB/s, against 10.3 GB/s for pageable memory.
- A C++ H2D → kernel → D2H pipeline drops from 16.2 ms (synchronous, pageable) to 3.5 ms with pinned memory, 2 streams
  and CUDA graphs. Nsight Systems shows the kernel time fully overlapped with copies.

**What the numbers say:**
- Register blocking is the step that turns GEMM from load-bound into FMA-bound (7.6×).
- On their own, Tensor Cores reach only about 40% of cuBLAS. An asynchronous multi-stage copy pipeline is what
  raises the custom kernel to 78% of cuBLAS.
- Triton reaches 94-96% of cuBLAS for GEMM at 4096³ on L40S (75% on A100) and stays within about 10% of
  FlashAttention, from far less code.
- Shared-memory tiling alone gave **no** speedup on L40S, and fusion saves only the bytes it avoids. Both are
  documented as negative results.

<p>
<img src="benchmarks/reports/plots/cuda_progress.png" width="49%" alt="CUDA matmul optimization progression">
<img src="benchmarks/reports/plots/roofline.png" width="49%" alt="Roofline">
<img src="benchmarks/reports/plots/attn_latency.png" width="49%" alt="Attention latency vs sequence length">
<img src="benchmarks/reports/plots/norm_latency.png" width="49%" alt="Normalization latency">
</p>

## Architecture

```mermaid
flowchart LR
  U["kernelforge.matmul(a, b, backend=...)"] --> D["dispatch: validate inputs<br/>(UnsupportedError, no silent fallback)"]
  D -->|reference| R["ops/reference.py<br/>explicit fp64/fp32 math"]
  D -->|cuda| C["ops/cuda.py → JIT C++ extension<br/>csrc/*.cu (pybind11)"]
  D -->|triton| T["ops/triton/*.py<br/>@triton.jit + autotune"]
  C --> K["kernel on current CUDA stream"]
  T --> K
  K --> L["kernelforge.last_backend()<br/>e.g. 'cuda:mma_pipe'"]
```

```
csrc/                     CUDA C++: matmul/, normalization/, attention/, common/, microbench/ (standalone CMake)
src/kernelforge/          Python package: dispatch, validation, ops/{reference,cuda,triton}, benchmarking/,
                          profiling/, reporting/, cli.py
tests/                    unit/ (CPU), cuda/ (GPU, native), triton_kernels/ (GPU, Triton)
scripts/slurm, scripts/amarel   batch jobs and remote runner
benchmarks/results        raw JSONL (committed); benchmarks/traces: ptxas, SASS, occupancy, nsys, Triton IR
docs/                     design, per-operator notes, optimization logs, engineering report
```

## Operators
| op | CUDA | Triton | dtypes | autograd |
|---|---|---|---|---|
| `matmul` (2-D and batched) | naive, tiled, tiled16, regblock, wmma, wmma_pipe, mma_pipe | grouped, autotuned | fp32 / fp16 / bf16 (Tensor Core variants: fp16/bf16, `*_pipe` sm_80+) | ✓ |
| `softmax` (last dim) | warp-per-row / block-per-row, 128-bit vectorized | ✓ | all | – |
| `layer_norm`, `add_layer_norm` | vectorized, register-resident row, corrected two-pass variance | ✓ | all | – |
| `rms_norm`, `add_rms_norm` | vectorized; atomics-free backward | ✓ | all | ✓ (`rms_norm`) |
| `attention` `(B,H,N,D)`, D ∈ {32,64,128}, causal or not | tiled (CUDA cores), wmma (Tensor Cores) | online softmax, autotuned | all (wmma: fp16/bf16) | – |

- All ops accumulate in fp32 and return the input dtype.
- Inputs must be row-major contiguous.
- Forward-only ops raise if called with a tensor that requires grad.
- Kernels launch on PyTorch's current stream under the device guard, so they compose with `torch.cuda.Stream`.

## Install
Requirements:
- An NVIDIA GPU with sm_70 or newer. The Tensor Core pipelines need sm_80+. Tested on L40S (sm_89) and A100 (sm_80).
- A CUDA toolkit whose major version matches your PyTorch build (tested: CUDA 12.8.1, torch 2.11.0+cu128,
  triton 3.6.0).
- Python ≥ 3.10.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[gpu,dev]"
kernelforge doctor              # checks torch / CUDA / nvcc / triton / GPU
kernelforge build               # JIT-builds the CUDA extension (also happens on first use)
```
Without a GPU, `pip install -e ".[cpu,dev]"` runs the reference backend and the CPU unit tests.

## Quickstart
```python
import torch, kernelforge as kf
from kernelforge.ops import reference
from kernelforge.validation import assert_close

a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
c = kf.matmul(a, b, backend="cuda", variant="mma_pipe")
print(kf.last_backend())                      # cuda:mma_pipe

x = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
w = torch.ones(4096, device="cuda", dtype=torch.float16)
y, h = kf.add_rms_norm(x, x, w, backend="triton")   # fused residual add + RMSNorm

q = k = v = torch.randn(1, 8, 4096, 128, device="cuda", dtype=torch.float16)
o = kf.attention(q, k, v, causal=True, backend="triton")

assert_close(c, reference.matmul(a, b, upcast=True), "matmul", "cuda", k=4096)  # raises with error stats on failure
```
End-to-end example: [`examples/transformer_block.py`](examples/transformer_block.py) builds a pre-norm Transformer
block from KernelForge ops and compares it with PyTorch. On L40S in bf16 it is correct to 2.3e-3 rel-L2 and runs at
0.53 ms, against PyTorch's 0.33 ms.

## Numerical validation
- **Reference.** Explicit math in float64 (fp32 inputs) or fp32 (fp16/bf16 inputs). It is never a vendor kernel.
- **Tolerances.** Per (op, dtype), in [`validation.py`](src/kernelforge/validation.py). Matmul atol scales with √K.
  TF32 is off.
- **Logged metrics.** Max-abs, max-rel, rel-L2, RMSE, cosine and NaN/Inf counts.
- **Test inputs.**
  - Odd, non-tile-divisible and unaligned shapes.
  - ±1e4 and ±inf softmax rows; constant LayerNorm rows.
  - Batched matmul; non-default streams.
  - Gradients against float64 autograd, plus finite differences.
- **Results.**
  - L40S: 2858 tests passed.
  - `kernelforge validate`: CUDA 267/267 and Triton 147/147 on both L40S and A100.
  - compute-sanitizer memcheck, racecheck, synccheck and initcheck: 0 errors.
- **cuBLAS findings.** cuBLAS fp16/bf16 fails these tolerances at 1023×1025×1027 unless PyTorch's reduced-precision
  reduction is disabled. cuBLAS TF32 fails the fp32 tolerance.

Details: [`docs/numerical-correctness.md`](docs/numerical-correctness.md).

## Benchmark methodology
- **Timing.** CUDA events with warmup, then adaptive repetitions (5-200, about 300 ms of measurement). The median is
  reported, along with p95 and CV.
- **Cold cache.** A 192 MiB L2 flush runs between reps.
- **First call.** First-call time (JIT, autotune) is recorded separately.
- **Memory.** Peak memory is measured on a warm call.
- **Metadata.** Each JSONL row carries GPU, compute capability, driver, clocks/power/temperature, git SHA and SLURM
  job id.

See [Retrospective Git dates and benchmark provenance](docs/history-rewrite.md) for the original dates and the mapping from recorded source SHAs to published commits.
- **Non-ok cases.** Unsupported, OOM and failed cases are recorded with a reason.
- **Variability.** Run-to-run spread across 3 L40S repeats has a median of 1.3% and a 90th percentile of 4.1%.

```bash
kernelforge benchmark --suite matmul          # also: normalization | attention | transfers | microbench | all
kernelforge report --results benchmarks/results   # → benchmarks/reports/index.html, summary.md, plots/
```
See [`docs/benchmark-methodology.md`](docs/benchmark-methodology.md) and
[`docs/roofline-analysis.md`](docs/roofline-analysis.md).

## Profiling
```bash
kernelforge profile --operator matmul --backend cuda --variant mma_pipe --tool nsight-compute
kernelforge profile --suite transfers --tool nsight-systems      # copy/compute overlap from the GPU trace
kernelforge profile --operator attention --backend triton --tool torch
```
Nsight Compute counters are not permitted on the cluster used here (`ERR_NVGPUCTRPERM`). The committed evidence
therefore comes from:
- ptxas register and spill reports
- SASS opcode counts (`scripts/profiling/sass_counts.py`)
- theoretical occupancy from the CUDA occupancy API
- Nsight Systems timelines
- the PyTorch profiler
- Triton IR/PTX/SASS dumps

See [`docs/profiling.md`](docs/profiling.md) and [`docs/optimization-log.md`](docs/optimization-log.md).

## Running on a SLURM cluster
GPU work runs only on compute nodes. `scripts/amarel/remote.sh` rsyncs the tree and submits jobs. Every
`scripts/slurm/*.sbatch` rebuilds the extension for the node's architecture.
```bash
scripts/amarel/remote.sh gpu "pytest -q tests/cuda" --constraint=adalovelace     # sbatch --wait, prints log tail
scripts/amarel/remote.sh submit scripts/slurm/bench_matmul.sbatch --constraint=ampere
scripts/amarel/remote.sh fetch results/
```
Cluster-specific values (host, paths) live in a gitignored `scripts/amarel/.env`. See
[`docs/amarel-setup.md`](docs/amarel-setup.md).

## Testing
```bash
pytest tests/unit                      # CPU: dispatch, validation, reference ops, report generation
pytest -m cuda tests/cuda              # GPU: every CUDA variant × dtype × edge shapes, gradients, streams
pytest -m triton tests/triton_kernels  # GPU: Triton kernels, autotune configs, spill checks
```
CI (GitHub Actions) runs ruff, the CPU tests and a package build. GPU tests run on the cluster.

## Limitations
- Custom GEMM and attention are slower than cuBLAS and FlashAttention/cuDNN. The attention kernels lack the
  cp.async/mma.sync pipeline used by the matmul kernels.
- Attention is forward-only, with no dropout, arbitrary masks, GQA or KV cache. Norm backward exists only for
  `rms_norm`.
- There are no hardware counters, so roofline points use logical bytes.
- Single GPU only. The nodes were shared and clocks were not locked.
- The extension is JIT-built from source; there are no prebuilt wheels.

Full list: [`docs/limitations.md`](docs/limitations.md).

## Future work
- Pipelined Tensor Core attention: cp.async K/V, ldmatrix/mma.sync, register softmax.
- Split-K and 256-wide GEMM tiles; warp specialization; fused epilogues.
- A vectorized norm backward.
- CUDA graphs for the end-to-end block.
- Hardware-counter profiling on a node that permits it.

## Documentation
- **Design:** [architecture](docs/architecture.md), [GPU architecture primer](docs/gpu-architecture.md),
  [PyTorch integration](docs/pytorch-integration.md), [memory and streams](docs/memory-and-streams.md)
- **Kernels:** [CUDA kernels](docs/cuda-kernels.md), [Triton kernels](docs/triton-kernels.md),
  [matmul](docs/matmul-optimization.md), [normalization](docs/normalization.md), [attention](docs/attention.md)
- **Measurement:** [benchmark methodology](docs/benchmark-methodology.md), [profiling](docs/profiling.md),
  [roofline](docs/roofline-analysis.md), [numerical correctness](docs/numerical-correctness.md)
- **Findings:** [CUDA optimization log](docs/optimization-log.md), [Triton optimization log](docs/optimization-log-triton.md),
  [engineering report](docs/engineering-report.md), [limitations](docs/limitations.md), [decisions](docs/decisions/)

## License
MIT. See [LICENSE](LICENSE).
