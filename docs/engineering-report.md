# KernelForge engineering report

A small GPU performance study: hand-written CUDA and Triton kernels for the core operators of a Transformer block,
each validated against a high-precision reference and measured on real data-center GPUs. Every number in this report
comes from a file under `benchmarks/` and names its SLURM job. Where the evidence is weaker (no hardware counters,
shared nodes), the report says so.

## 1. Problem
Write the kernels that dominate a Transformer block: GEMM, softmax, LayerNorm/RMSNorm, fused residual-add+norm,
and attention. Do it twice: in CUDA C++, where tiling, memory movement and the instruction mix are explicit, and in
Triton, where the compiler does most of that. Then answer three questions with measurements:
1. How far does each optimization step move a kernel, and why?
2. How close do the kernels get to vendor libraries (cuBLAS, FlashAttention/cuDNN SDPA) and to the hardware ceiling?
3. Does any optimization cost numerical accuracy?

## 2. Hardware
| GPU | arch | SMs | memory | datasheet peaks used | role |
|---|---|---|---|---|---|
| NVIDIA L40S | Ada, sm_89 | 142 | 48 GB GDDR6, 864 GB/s, 96 MB L2 | FP32 91.6, FP16/BF16 TC 362 (dense) TFLOPS | primary: all suites |
| NVIDIA A100-PCIE-40GB | Ampere, sm_80 | 108 | 40 GB HBM2, 1555 GB/s, 40 MB L2 | FP32 19.5, FP16/BF16 TC 312 TFLOPS | all suites |
| NVIDIA V100-PCIE-32GB | Volta, sm_70 | 80 | 32 GB HBM2 | — | C++ microbenchmarks only (the torch cu128 wheel has no sm_70 kernels) |

The GPUs are Rutgers Amarel cluster nodes, reached through SLURM (`scripts/slurm/`). The nodes are shared and the
clocks are not locked. Every result row stores an `nvidia-smi` clock, power and temperature snapshot.

## 3. Software
CUDA 12.8.1 (nvcc, Nsight Systems, Nsight Compute, compute-sanitizer), PyTorch 2.11.0+cu128, Triton 3.6.0, Python 3.11,
GCC 11.5, driver 580.126.09. The CUDA extension is JIT-built with `torch.utils.cpp_extension` (`-O3`, per-arch
`-gencode`).

## 4. Operators
| op | CUDA variants | Triton | backward |
|---|---|---|---|
| matmul | naive, tiled, tiled16, regblock, wmma, wmma_pipe, mma_pipe | autotuned grouped GEMM | both |
| softmax, layer_norm, add_layer_norm, add_rms_norm | warp/row and block/row kernels, scalar + 128-bit vectorized paths | one program per row | no |
| rms_norm | same as above | same | both (CUDA backward avoids atomics) |
| attention | tiled (CUDA cores), wmma (Tensor Cores) | autotuned online-softmax kernel | no |

Each op is called through one dispatch function, `kf.<op>(..., backend=)`, and `kf.last_backend()` reports what
actually ran. Unsupported inputs raise `UnsupportedError`; nothing falls back silently.

## 5. Hypotheses tested
| # | hypothesis | outcome |
|---|---|---|
| H1 | Shared-memory tiling speeds up naive GEMM | **Rejected** on L40S (4.6 vs 5.1 TFLOPS). Both kernels are limited by load-instruction issue, and the 96 MB L2 already serves the naive kernel's re-reads. |
| H2 | Register blocking makes GEMM FMA-bound | **Confirmed**: 7.6×, 85% of cuBLAS fp32. |
| H3 | Tensor Cores alone get close to cuBLAS | **Rejected**: `wmma` reaches 41% of cuBLAS, because the memory pipeline starves the Tensor Cores. |
| H4 | An async multi-stage copy pipeline closes most of the gap | **Mostly confirmed**: `mma_pipe` reaches 78% of cuBLAS at 4096³. |
| H5 | Norms are DRAM-bound, so 128-bit loads plus a single DRAM read win on mid-size rows | **Confirmed**: up to 1.46×, landing at the board's measured copy ceiling. |
| H6 | Fusing residual-add into the norm saves ~20% (5 → 4 bytes/elem) | **Confirmed at DRAM-resident sizes** (−19% L40S, −24% A100). **Not at L2-resident sizes.** |
| H7 | Pinned memory plus multiple streams overlap H2D, compute and D2H | **Confirmed**: 16.2 → 3.5 ms; nsys shows kernel time fully overlapped. |
| H8 | Triton matches hand-written CUDA at a fraction of the code | **Confirmed**. Triton is ahead of our CUDA for GEMM and attention. On norms the two tie on L40S, and CUDA leads by 4-27% on A100. |

## 6. Numerical correctness methodology
- **Reference.** `ops.reference.<op>(..., upcast=True)` is explicit math in float64 (fp32 inputs) or fp32 (fp16/bf16
  inputs). It is never a vendor kernel.
- **Comparison.** `validation.assert_close` checks `|out − ref| ≤ atol + rtol·|ref|` element-wise, with per-(op, dtype)
  tolerances. Matmul atol scales with √(K/64).
- **Logged metrics.** Every comparison logs max-abs, max-rel, rel-L2, RMSE and cosine, plus NaN/Inf counts on both
  sides.
- **Precision settings.** TF32 is disabled. Tolerances were set from dtype rounding analysis before any kernel ran,
  and were never loosened to make a kernel pass.
- **Results.**
  - `pytest tests/` on L40S: 2858 passed and 206 skipped (fp32 on Tensor Core variants, a 2-GPU test; job 64926793).
  - The same suite on A100: 2857 passed and 1 failed. The failure was an L40S-specific register-spill assertion, which
    has since been made architecture-aware.
  - `kernelforge validate` on both GPUs: CUDA 267/267 supported cases pass (24 rejected by design), Triton 147/147
    (`benchmarks/results/correctness/`).
- **Memory safety.** compute-sanitizer memcheck, racecheck, synccheck and initcheck report 0 errors over every native
  kernel and the C++ pipeline (`docs/sanitizer-report.txt`).
- **Findings.**
  - cuBLAS fp16/bf16 *fails* our tolerance at 1023×1025×1027 because PyTorch enables reduced-precision reductions by
    default. With those disabled it passes (job 64918643). Our kernels always accumulate in fp32.
  - cuBLAS TF32 (100.5 TFLOPS) fails the fp32 tolerance at K = 4096, as expected from 10-bit mantissas.
  - No optimization in this project changed the error class. Vectorized norms change summation order (not
    bit-identical to scalar) and stay within the same tolerance.

## 7. Benchmark methodology
- Timing uses CUDA events. Each case gets 5 warmup runs, then an adaptive 5-200 repetitions (about 300 ms of
  measurement), and the median is reported.
- A 192 MB buffer is written between repetitions to flush L2.
- `first_call_ms` is recorded separately (JIT, autotune).
- Peak memory is measured on a warm call.
- Each result row carries git SHA, GPU, compute capability, driver, clocks and job id.
- Unsupported, skipped, OOM and failed cases are recorded with a reason, never dropped.
- Details: `docs/benchmark-methodology.md`.

## 8. Results

### Matmul (TFLOPS, 4096³; L40S median of 3 runs, A100 1 run)
| | naive | tiled | regblock | wmma | wmma_pipe | mma_pipe | Triton | cuBLAS |
|---|---|---|---|---|---|---|---|---|
| L40S fp32 | 5.1 | 4.6 | 35.2 | — | — | — | 39.1 | 41.6 |
| L40S fp16 | 5.1 | 4.8 | 37.6 | 90.2 | 147.4 | 172.6 | 210.3 | 219.9 |
| L40S bf16 | 5.1 | 4.8 | 37.2 | 76.7 | 123.7 | 181.7 | 221.3 | 234.8 |
| A100 fp16 | 1.9 | 3.9 | 14.7 | 37.1 | 98.3 | 128.8 | 148.5 | 199.2 |

### Normalization (bf16, µs, 16384×4096 unless noted)
| | L40S CUDA | L40S Triton | L40S torch | A100 CUDA | A100 Triton | A100 torch |
|---|---|---|---|---|---|---|
| softmax (4096×4096 on L40S) | 106.0 | 102.7 | 112.0 | 202.0 | 209.9 | 389.4 |
| rms_norm (4096×4096 on L40S) | 105.0 | 104.6 | 120.0 | 201.5 | 218.9 | 222.5 |
| add_rms_norm | 834.2 | 839.4 | 1024.0 | 393.7 | 424.1 | 521.4 |

### Attention (causal, D=128, B=1, H=8, N=16384, fp16)
| | cuda tiled | cuda wmma | Triton | SDPA flash | SDPA cuDNN | explicit reference |
|---|---|---|---|---|---|---|
| L40S ms | 36.1 | 7.77 | 2.98 | 3.43 | 2.98 | 107.8 (12.3 GiB) |
| A100 ms | 76.3 | 12.1 | 4.22 | 3.83 | 4.00 | 69.1 (12.3 GiB) |

### Data movement (L40S)
- Pinned vs pageable H2D at 256 MiB: 25.2 vs 10.3-10.5 GB/s (same on A100: 25.2 vs 10.3).
- C++ H2D → kernel → D2H pipeline, 64 MiB in 8 chunks:

  | mode | wall time |
  |---|---|
  | synchronous, pageable | 16.2 ms |
  | synchronous, pinned | 7.4 ms |
  | 2-stream async | 3.54 ms |
  | CUDA graph | 3.48 ms |

- Launch overhead: 4.8 µs synchronized, 1.8 µs back-to-back, 0.57 µs per kernel inside a CUDA graph (1000 launches).

### End-to-end: pre-norm Transformer block (`examples/transformer_block.py`, 2048 tokens, d=1024, 16 heads)
| L40S (job 64928898) | torch (cuBLAS + flash SDPA) | KernelForge CUDA | KernelForge Triton | rel-L2 vs torch |
|---|---|---|---|---|
| bf16 inference | 0.330 ms | 0.534 ms | 0.550 ms | 2.3e-3 |
| fp32 inference | 1.78 ms | 2.52 ms | 2.29 ms | 8e-7 |

- Both backends are numerically correct but 1.2-1.7× slower than stock PyTorch.
- PyTorch-profiler kernel shares (L40S job 64929019, fp16, 2×1024 tokens; `benchmarks/traces/torch/`; profiler
  overhead included, so these are shares, not latencies):

  | backend | GEMM share of CUDA time | attention share |
  |---|---|---|
  | torch | 72% (cuBLAS) | 10% (flash) |
  | CUDA | 65% (`mma_pipe`) | 26% (`wmma`) |
  | Triton | 80% (`_matmul_autotuned`) | 7% |

  The CUDA backend's extra time is mostly the single-stage `wmma` attention. The rest of the gap is in the GEMMs at
  these shapes and in launch and copy overhead (`.contiguous()` q/k/v copies take about 4% of CUDA time).
- MLP training gradients through the custom matmul and rms_norm backward kernels match torch autograd: 1.6e-6 in fp32,
  ≤ 1.3e-2 in fp16.
- A100 demo (job 64928304): torch timings for the same code varied 0.42-0.73 ms within the job, so that node was
  contended and only the error figures are used.

## 9. Profiler evidence
Nsight Compute hardware counters are **not available** on Amarel (`ERR_NVGPUCTRPERM`; changing that needs an admin
driver setting). The evidence comes from:
- **ptxas** (`-Xptxas=-v`): registers, spills and smem per kernel (`docs/ptxas-report.txt`). All production kernels
  run with 0 spills.
- **SASS opcode counts** (`scripts/profiling/sass_counts.py`, `cuobjdump -sass`):
  - `tiled`: 64 `LDS` per 32 `FFMA`, i.e. load-issue-bound.
  - `regblock`: 512 `FFMA` per 64 shared loads.
  - bf16 `wmma`: scalar `LDS` + `MOVM` instead of `LDSM`, which is why bf16 trailed fp16 until `mma_pipe`.
  - `wmma_pipe`: `LDGSTS` (cp.async) present.
  - Vectorized norms use `LDG.E.128`.
- **CUDA occupancy API**: theoretical occupancy for every launched instance (`benchmarks/traces/occupancy/`).
  Examples: `regblock` 2 blocks/SM (33%); `mma_pipe` 2 blocks/SM thanks to the 48 KB swizzled tile, vs 1 for
  `wmma_pipe`.
- **Nsight Systems**: timelines of the transfer modes. `nsys.py:overlap_stats` computes copy/kernel interval overlap.
  The multi-stream mode overlaps 138.6 of 138.7 ms of kernel time with copies; the synchronous modes overlap 0
  (`benchmarks/traces/nsys/`).
- **PyTorch profiler**: per-op CUDA time of the transformer workload for each backend (`benchmarks/traces/torch/`).
- **Triton IR/PTX/SASS** dumps (`benchmarks/traces/triton_ir/`): `mma.sync.m16n8k16`, `ldmatrix`, `cp.async`. These
  dumps also exposed the 214-word/thread spill that made fp32 D=128 attention 16× slower than needed.

## 10. Roofline
- Arithmetic intensity is logical FLOPs / logical bytes (`docs/roofline-analysis.md`), marked as an estimate because
  no DRAM counters were available.
- Norms and softmax sit at 1-3 FLOP/byte, far left of the ridge (106 FLOP/byte fp32, 419 fp16 Tensor Core on L40S).
  Their ceiling is bandwidth. They reach ~650 GB/s on L40S, which is 92-94% of the measured 512 MiB D2D copy rate
  (693-707 GB/s) and 75% of the datasheet.
- GEMM at 4096³ is compute-bound (AI ≈ 1365 FLOP/byte in fp16):
  - `mma_pipe` reaches 48-50% of the dense Tensor Core peak; cuBLAS reaches 61-65%.

## 11. Trade-offs
- **Register blocking** trades occupancy (33%) for instruction-level parallelism. At this tile size, more resident
  warps would have meant fewer FMAs per load.
- **Pipeline depth** costs shared memory and therefore resident blocks. Three or four stages is best for `mma_pipe`,
  two for `wmma_pipe` in bf16. Deeper is not monotonically better.
- **Inline PTX** (`ldmatrix`, `mma.sync`) gives control and fixes the bf16 lowering, at the cost of portability
  (sm_80+ only) and four template instances per dtype to cover operand alignment.
- **Vectorized norms** need 16-byte alignment and N divisible by 16 bytes of elements. Everything else takes the scalar
  path, which is kept, tested and switchable.
- **Fusion** saves exactly the avoided bytes and nothing more. On L2-resident tensors it can lose to two separate
  well-tuned kernels.

## 12. Negative findings
- Shared-memory tiling alone gives no speedup on L40S (H1), and the 32×32 tile is slower than 16×16 (1 block/SM).
- The single-stage `wmma` GEMM and `wmma` attention leave Tensor Cores idle. Tensor Cores without a memory pipeline
  reach about 40% of the library.
- CUDA-core attention is 10-20× slower than flash. The algorithm (online softmax) is not the bottleneck; the math
  units are.
- The end-to-end block is slower than PyTorch even though individual norm kernels win, because GEMM and attention
  dominate the time and launch count adds up.
- Triton fp32 D=128 attention initially picked a spilling config: 1143 ms, against 72 ms after fixing the config
  space. Autotuning alone did not catch it.
- On L40S, cuBLAS was beaten by Triton at 8192³ and 4096×11008×4096 in all three runs. We report the measurement
  without a mechanism, because the counters were unavailable.

## 13. Reproducibility
```
kernelforge doctor                                  # environment + GPU check
kernelforge validate --backend cuda                 # correctness matrix -> JSONL
kernelforge benchmark --suite matmul|normalization|attention|transfers|microbench
kernelforge report --results benchmarks/results     # HTML + plots + summary.md
scripts/amarel/remote.sh submit scripts/slurm/bench_matmul.sbatch --constraint=adalovelace
```
Raw results are JSONL, one row per measurement with full metadata. The report and plots regenerate from those
files alone.

## 14. Limitations
See `docs/limitations.md`. The main ones:
- No hardware counters.
- Forward-only attention without a cp.async pipeline.
- No split-K, no 256-wide tiles and no warp specialization in GEMM.
- Single-GPU only.
- Shared, unlocked-clock nodes. Across the 3 L40S matmul repeats, the spread for each shape, dtype and implementation
  has a median of 1.3% and a 90th percentile of 4.1%.

## 15. Future work
1. Apply the GEMM pipeline to attention: cp.async K/V double buffering, ldmatrix + mma.sync, register-resident softmax.
2. GEMM: split-K for skinny shapes, 256×128 tiles, warp-specialized producer/consumer, an epilogue fused with
   bias/activation.
3. Vectorized rms_norm backward; fused norm + matmul prologue.
4. Collect Nsight Compute counters on a node with profiling permission to replace the logical-byte estimates.
5. CUDA graphs for the Transformer block, to remove launch overhead from the end-to-end comparison.

## References
- NVIDIA CUDA C++ Programming Guide and PTX ISA (`ldmatrix`, `mma.sync`, `cp.async`): https://docs.nvidia.com/cuda/
- Nsight Systems / Nsight Compute: https://docs.nvidia.com/nsight-systems/ , https://docs.nvidia.com/nsight-compute/
- Triton: Tillet et al., MAPL 2019; https://triton-lang.org
- PyTorch C++ extensions: https://pytorch.org/tutorials/advanced/cpp_extension.html
- Dao et al., *FlashAttention*, NeurIPS 2022 (arXiv:2205.14135); Milakov & Gimelshein, *Online normalizer calculation
  for softmax* (arXiv:1805.02867)
- Williams, Waterman, Patterson, *Roofline*, CACM 2009
- Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019; Ba et al., *Layer Normalization* (2016)
