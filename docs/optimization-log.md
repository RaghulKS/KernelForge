# CUDA optimization log

Each entry: problem → evidence → change → correctness → measured impact → trade-offs → limitations.
GPU: NVIDIA L40S (sm_89). Timings: CUDA events, L2 flushed between reps, median. Nsight Compute counters are not
available on this cluster (`ERR_NVGPUCTRPERM`), so evidence is timing + ptxas + SASS opcode counts
(`scripts/profiling/sass_counts.py`) + CUDA occupancy API (`scripts/profiling/occupancy_report.py`).
Raw data: `benchmarks/results/optimization/`, `benchmarks/traces/{sass,occupancy,ptxas}/`.
Triton-side entry: `docs/optimization-log-triton.md`.

---

## 1. Register blocking (tiled → regblock)
1. **Problem.** Shared-memory tiling gave no speedup over the naive kernel (4096³ fp32: naive 5.3, tiled 4.6 TFLOPS; job 64917369).
2. **Evidence.** SASS of `matmul_tiled_kernel<float,32>`: 64 `LDS` vs 32 `FFMA` per unrolled body — 2 shared loads per FMA,
   so the kernel is bound by load-instruction issue / shared-memory bandwidth, not DRAM. The naive kernel has the same
   2-loads-per-FMA ratio from L1/L2 (58 `LDG` : 29 `FFMA`), and on a 96 MB-L2 GPU those hits are cheap — hence parity.
3. **Change.** 128×128×8 block tile, 8×8 outputs per thread held in registers, A stored transposed in smem, float4 loads.
4. **Implementation.** `csrc/matmul/regblock.cu`.
5. **Correctness.** `tests/cuda/test_matmul_cuda.py` (all dtypes, odd shapes, batched; job 64917083).
6. **Impact.** fp32 4096³: 4.6 → 35.1 TFLOPS (7.6×), 85% of cuBLAS (41.2). SASS: 512 `FFMA` per 32 `LDS` + 32 `LDS.128`
   (≈ 8 FMAs per shared load instruction).
7. **Trade-off.** 127-128 registers/thread → 2 blocks/SM, 33% theoretical occupancy; ILP replaces TLP. No spills.
8. **Limits.** Single-stage global→smem copy (no cp.async), fp16/bf16 still use CUDA-core FMAs (~38 TFLOPS).

## 2. Tensor Cores + cp.async pipeline (wmma → wmma_pipe → mma_pipe)
1. **Problem.** `wmma` reached 90.6 (fp16) / 77.0 (bf16) TFLOPS at 4096³ vs cuBLAS 210 / 221 (job 64926679).
2. **Evidence.** `wmma` loads global → registers → shared synchronously with one stage (SASS: `LDG.E.128` + `STS`,
   no `LDGSTS`), so Tensor Cores idle during every tile load. bf16 `wmma::load_matrix_sync` lowered to scalar `LDS` +
   `MOVM` (0 `LDSM` for bf16 vs 12 for fp16 in `wmma_pipe` SASS) — why bf16 trailed fp16.
3. **Changes.** (a) `wmma_pipe`: same math, `cp.async.cg` 16-byte global→shared copies (`LDGSTS`) through a 2/3/4-stage
   ring, one barrier per K step, zero-fill for partial tiles. (b) `mma_pipe`: hand-written PTX `ldmatrix.x4(.trans)` +
   `mma.sync.m16n8k16`, 128×128×32 block, 64×32 warp tile, XOR-swizzled padding-free smem (48 KB for 3 stages →
   2 blocks/SM vs 1 for `wmma_pipe`'s padded 56.8 KB), `st.global.v4` epilogue.
4. **Implementation.** `csrc/matmul/wmma.cu` (`wmma_pipe`), `csrc/matmul/mma_pipe.cu`, helpers in `csrc/common/common.cuh`.
5. **Correctness.** 2198 passed / 198 skipped (fp32 rejected by design) in `tests/cuda` (job 64926679), incl. odd
   M/N/K, unaligned views, batched; compute-sanitizer memcheck/racecheck/synccheck/initcheck (final job in
   `docs/sanitizer-report.txt`).
6. **Impact (TFLOPS, job 64926679).**

   | shape | dtype | wmma | wmma_pipe | mma_pipe | cuBLAS | Triton |
   |---|---|---|---|---|---|---|
   | 2048³ | fp16 | 66.5 | 124.3 | 159.4 | 192.6 | 186.0 |
   | 4096³ | fp16 | 90.6 | 145.0 | 166.4 | 210.1 | 202.3 |
   | 4096×11008×4096 | fp16 | 93.6 | 137.8 | 146.7 (157.6 @4 stages) | 157.2 | 191.4 |
   | 2047×2049×2051 | fp16 | 38.0 | 41.6 | 68.0 | 122.9 | 61.0 |
   | 2048³ | bf16 | 58.4 | 108.0 | 162.3 | 196.3 | 191.1 |
   | 4096³ | bf16 | 77.0 | 122.0 | 173.6 | 221.3 | 211.1 |

   `mma_pipe` = 1.8-2.3× over `wmma`, 79-83% of cuBLAS at 4096³; bf16 now matches fp16 (ldmatrix path).
   Stage sweep: 2 stages best for `wmma_pipe` bf16 (135 vs 121 at 3), 3-4 stages best for `mma_pipe` — deeper
   pipelines cost smem and therefore resident blocks.
7. **Trade-offs.** sm_80+ only (cp.async/ldmatrix); four template instances per dtype for operand alignment;
   inline PTX is less portable than the WMMA API.
8. **Limits.** No warp specialization, no split-K for skinny shapes, no larger 256-wide tiles, odd shapes take the
   element-wise load path (68 vs 123 TFLOPS for cuBLAS at 2047×2049×2051).

## 3. Vectorized, register-resident normalization rows
1. **Problem.** CUDA softmax / LayerNorm / RMSNorm trailed Triton on mid-size rows (bf16 4096×4096: layer_norm 154 µs
   vs Triton 103 µs; job 64917370).
2. **Evidence.** Scalar 2-byte loads (`LDG.E.U16`) and a second pass re-reading the row from L1/L2; achieved
   430-580 GB/s vs Triton's ~650 GB/s on the same shapes; the kernels are memory-bound (≈ 2-3 FLOPs/byte).
3. **Change.** 128-bit loads/stores (`LDG.E.128`/`STG.E.128`) when hidden % (16 B / elem) == 0 and pointers are
   16-byte aligned; the row stays in fp32 registers (1-8 vectors/thread), so x is read from DRAM once; warp-per-row
   for N ≤ 1024, block-per-row above. Scalar kernels remain as fallback (and as the A/B switch `set_norm_vec(0)`).
4. **Implementation.** `csrc/normalization/{softmax,layernorm,rmsnorm}.cu`, plan logic in `csrc/common/common.cuh`.
5. **Correctness.** `tests/cuda/test_vectorized_norms_cuda.py` (aligned/unaligned views, hidden not multiple of 8,
   constant rows, ±1e4 softmax) — part of the 2198 passing tests.
6. **Impact (bf16, 4096 rows, µs, same job 64926679, same process A/B).**

   | op / hidden | scalar | vec | Triton | torch native |
   |---|---|---|---|---|
   | softmax 768 | 28.2 | **20.0** | 23.5 | 28.1 |
   | softmax 4096 | 148.4 | **104.2** | 103.2 | 111.5 |
   | layer_norm 4096 | 154.2 | **105.3** | 103.4 | 116.6 |
   | layer_norm 16384 | 471.8 | **412.4** | 431.8 | 544.2 |
   | rms_norm 4096 | 137.7 | **105.6** | 103.5 | 115.8 |
   | add_rms_norm 768 | 54.7 | **48.5** | 56.6 | 52.1 |

   Up to 1.46× on mid-size rows; at hidden ≥ 8192 the scalar kernel was already ~650 GB/s (L1/L2 served the re-read)
   so vectorization is neutral there (±2%). fp32 rows were already near the bandwidth plateau (≤ 5% change).
7. **Trade-offs.** More template instances (ITEMS ∈ {1,2,4,8}); results not bit-identical to the scalar kernel
   (different summation order, same tolerance class).
8. **Limits.** ~650 GB/s ≈ 75% of the 864 GB/s datasheet — the same plateau as Triton, torch and the copy
   microbenchmark, i.e. the practical DRAM ceiling on this board; backward kernels still scalar.

## 4. Negative / neutral results kept on record
- `tiled` (32×32, 1024 threads) is slower than `tiled16` (256 threads): 1 block/SM (1536-thread limit), 66% occupancy
  and more `__syncthreads` stall per FMA; neither beats naive (entry 1).
- Fusing residual-add into the norm saves one full read+write of the activation; measured gain vs torch's separate
  add + norm is 0-20% depending on hidden size (bf16 16384×4096: 1023 → 815 µs, job 64917370) — torch's own kernels
  are already bandwidth-saturating, so the benefit equals the avoided bytes, nothing more.
- CUDA-core attention (`tiled`) is 13-15 TFLOPS vs ~190 for FlashAttention-class kernels: without Tensor Cores the
  kernel is FMA-bound; the `wmma` attention variant is the Tensor Core path (see `docs/attention.md`).
