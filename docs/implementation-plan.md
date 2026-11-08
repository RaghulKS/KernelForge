# Implementation plan

Flow per operator: workload spec → reference → CUDA C++ / Triton kernel → PyTorch integration →
numerical validation → benchmark → profiling → optimization analysis.

| # | Workstream | Contents | Owner path |
|---|---|---|---|
| 0 | Infra | package, dispatch, validation, CUDA JIT build, remote GPU runner, CI | `src/kernelforge/{__init__,_validate,validation}.py`, `scripts/amarel` |
| 1 | CUDA kernels | matmul naive/tiled/regblock/wmma (+backward), softmax, layer_norm, rms_norm (+backward), fused residual norms, tiled online-softmax attention | `csrc/`, `ops/cuda.py`, `tests/cuda` |
| 2 | Triton kernels | matmul (autotuned, grouped ordering), softmax, layer_norm, rms_norm (+backward), fused residual norms, attention | `ops/triton/`, `tests/triton_kernels` |
| 3 | Perf lab | hardware discovery, CUDA microbenchmarks (bandwidth, coalescing, reductions, launch overhead, transfers), H2D/compute/D2H pipeline (sync → pinned → async → double-buffered → CUDA graph), benchmark harness, Nsight/PyTorch-profiler workflows, roofline, reports, CLI, SLURM | `csrc/microbench`, `benchmarking/`, `profiling/`, `reporting/`, `cli.py`, `scripts/slurm` |
| 4 | Evidence | GPU runs on Amarel (L40S sm_89 primary; A100/V100 if schedulable), compute-sanitizer, ncu/nsys, reports | `benchmarks/` |
| 5 | Docs/release | docs/*, engineering report, limitations, release | `docs/` |

Hardware discovered: Amarel `gpu` partition; L40S (sm_89, 46 GB, driver 580) observed first. CUDA 12.8.1 module.
