# Benchmark methodology

Code: `src/kernelforge/benchmarking/`. Run: `kernelforge benchmark --suite matmul|normalization|attention|transfers|microbench|all [--quick]`
(GPU node only). Results: `benchmarks/results/<suite>/<gpu-slug>-<run_id>.jsonl`, one JSON object per measurement.

## Timing
- **CUDA events** bracket only the op closure; inputs are preallocated before timing (`timer.py`).
- **Warmup** (default 5, quick 2) runs first; **steady state** reps are adaptive (~300 ms of measurements, 5..200 reps)
  unless `--reps` fixes them. Reported: median (primary), mean, min, max, p95, std (sample), CV, reps.
- **First call** (JIT build, Triton compile/autotune, cuBLAS init) is timed separately as `first_call_ms` and never mixed into
  the steady-state numbers.
- **L2 flush**: before every timed rep a buffer of 2x the L2 size is zeroed (`L2Flusher`), so inputs come from DRAM.
  Cache-warm numbers are not reported by the suites.
- Events measure the GPU interval; for kernels under ~20 us the result is dominated by launch overhead/event resolution
  (see the launch-overhead microbenchmark).
- Each row stores `nvidia-smi` clocks/power/temperature/PCIe snapshots before and after, so thermal/clock throttling is visible.

## What is counted
| quantity | definition |
|---|---|
| GEMM FLOPs | `2*M*N*K`; logical bytes = A and B read once + C written once |
| Attention FLOPs | `4*B*H*N^2*D`, x0.5 when causal; logical bytes = q,k,v read + o written (the NxN matrix is not counted) |
| Normalization bytes | logical read + write of activations (+ weight/bias vectors); `add_*` ops read x and residual, write y and x+residual |
| TFLOPS / GB/s | FLOPs (or logical bytes) / median time |
| Intermediate bytes avoided | `2 * temporaries * rows * hidden * itemsize`: temporaries written then read back by the unfused reference (counted from `ops/reference.py`, `formulas.unfused_intermediates`); a lower bound |

Logical bytes are what the algorithm must move at minimum. Real DRAM traffic can be higher (re-reads) or lower (L2 hits); the
`ncu` profile gives measured `dram__bytes`. Peak-relative figures (`pct_peak_bw`) use the datasheet DRAM bandwidth.

## Correctness in every row
Each timed case is also compared against `ops.reference.<op>(..., upcast=True)` with `kernelforge.validation.compare` and the
tolerances in `validation.py` (never loosened). Outputs above 4M elements are compared on an evenly strided row sample
(`numerics.sampled = true`). Attention reference is skipped above N=8192 (the fp32 NxN reference does not fit). TF32 cuBLAS rows are
expected to exceed the fp32 tolerance: that is recorded (`passed=false`), not hidden.

## Implementations compared
- **matmul**: `cuda:<variant>` for every entry of `kernelforge.ops.cuda.MATMUL_VARIANTS`, `triton:auto` (autotuned) and
  `triton:cfg:<name>` for each config of `kernelforge.ops.triton.matmul_configs()` on selected shapes, `torch:cublas`
  (TF32 off) and, for fp32 only, `torch:cublas-tf32`. `naive` is skipped above `M*N*K > 2*4096^3` ("skipped: too slow").
- **normalization**: `unfused-pytorch` (reference module, multi-op), `torch-native` (`F.softmax/layer_norm/rms_norm`;
  add+norm = separate add then the native norm), `cuda`, `triton`.
- **attention**: `reference-explicit`, `cuda`, `triton`, and `torch-sdpa:{math,efficient,flash,cudnn}` forced with
  `torch.nn.attention.sdpa_kernel`; a backend that cannot run the dtype/shape is recorded `unsupported`.
  Peak memory = `max_memory_allocated` minus pre-call allocation, measured on a warm second call. OOM is caught (`status=oom`).

## Statuses and honesty rules
`ok | skipped | unsupported | error | oom` plus the message. Operators are called only through `kernelforge.<op>(..., backend=...)`;
a missing backend, op or variant is recorded and **never substituted**. After a CUDA error that poisons the context, remaining
rows are marked as not run. Rows never contain hostnames or usernames; `git_sha` comes from git or `$KF_GIT_SHA` (the rsync'd
Amarel copy has no `.git`).

## Reproducing
`scripts/slurm/bench_*.sbatch` (see `docs/amarel-setup.md`); cross-architecture: `scripts/slurm/cross_arch.sh <suite>`.
