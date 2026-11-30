# Triton kernels

Real `@triton.jit` kernels (triton 3.6.0, torch 2.11.0+cu128, validated on an NVIDIA L40S, sm_89) behind
`kernelforge.<op>(..., backend="triton")`. Code: `src/kernelforge/ops/triton/` (`matmul.py`, `softmax.py`,
`norm.py`, `attention.py`, shared validation in `_common.py`); tests: `tests/triton_kernels/`; IR dump:
`scripts/profiling/dump_triton_ir.py`. Importing the package without `triton` raises `ImportError`; CPU tensors raise
`UnsupportedError`. Every wrapper checks GPU / contiguous / dtype (fp32, fp16, bf16) / same device+dtype / shapes
before launch and launches on the current torch stream under `torch.cuda.device(x.device)`.

## Kernels

| op | program mapping | tiling | tuning space |
|---|---|---|---|
| `matmul` (2D or batched 3D, fwd + bwd) | grid `(cdiv(M,BM)*cdiv(N,BN), batch)`; axis-0 ids remapped in super-groups of `GROUP_M` row tiles so neighbours share a B panel in L2 | `BM x BN` output tile, K loop in `BK` steps, masked loads/stores (any M,N,K), fp32 accumulator | `@triton.autotune`, 8 configs (`BM/BN/BK/GROUP_M/num_warps/num_stages`), key = bucketed M,N,K (64/256/1024/4096) + operand dtype; `config=dict(...)` bypasses autotune (separate jit kernel); `matmul_configs()` is the sweep list |
| `softmax` | one program per row | `BLOCK = next_pow2(N)` in registers up to N=16384; above, online-softmax loop over 4096-wide chunks (running max + rescaled sum, then a write pass) | `num_warps = BLOCK/256` (<= 8) |
| `layer_norm`, `add_layer_norm` | one program per row | single block up to N=8192; above, 3 chunked passes (sum, centered sums, normalize) with `LOOP_BLOCK=2048` | `num_warps = BLOCK/256` (<= 8) |
| `rms_norm` (fwd + bwd), `add_rms_norm` | one program per row; backward is persistent (`min(rows, 4*SMs)` programs loop over rows) | same as above; backward: dx per row from saved fp32 rstd, dw from per-program fp32 partials summed afterwards (no atomics, deterministic), N <= 8192 | as above |
| `attention` (fwd only) | grid `(cdiv(N,BM), B*H)` | `BM` query rows per program, loop over `BN` key tiles, online softmax (`m_i`, `l_i`, acc rescaled by `exp2(m_old-m_new)`), exp2 with `scale*log2(e)` folded; causal: loop bound skips fully masked tiles, only diagonal tiles are masked; D in {32,64,128} | `@triton.autotune` over a dtype/head-dim aware space (`attention_configs(dtype, D)`, chosen by `early_config_prune`): the original 7 configs for fp16/bf16, 8 spill-free small-`BN` tiles for fp32 D=64/128, 6 wide spill-free tiles for fp32 D=32 (`BM/BN/num_warps/num_stages`); key = bucketed N, D, causal + dtype |

Numerics decisions
- fp32 matmul/attention use `tl.dot(..., input_precision="ieee")`: true fp32, **not TF32** (Triton's default for fp32
  dots on Ampere+ is TF32). It runs on CUDA cores, so it is far slower than fp16/bf16 but matches the fp32 reference.
- softmax matches `ops.reference.softmax` for non-finite rows exactly (non-finite row max replaced by 0: all `-inf` row
  -> NaN row; `+inf` element -> NaN there and 0 for the finite entries), including in the looped variant.
- LayerNorm uses a corrected two-pass fp32 algorithm (`mean += E[x-mean]`, `var = E[d^2]-E[d]^2`), which makes constant
  rows exact instead of amplifying the mean's rounding error by `1/sqrt(eps)`.
- Fused add: `h = x + residual` is rounded to the input dtype, stored, and the *rounded* h is normalized
  (same as `ops.reference.add_*`; `h` is bit-identical to the unfused sum in the tests).
- Attention is the online-softmax tiling of Dao et al. 2022 (forward only), not the FlashAttention library.

## What Triton automates vs hand-written CUDA

Triton generates (visible in `benchmarks/traces/triton_ir/`): the register layouts for each tile, the shared-memory
staging and its swizzle, `cp.async` multi-stage software pipelining of the K / key-tile loops (`num_stages`),
`ldmatrix` + `mma.sync` selection from the operand dtypes, vectorized/coalesced global accesses (from pointer
contiguity and the integer-argument divisibility-by-16 specialization), intra-/cross-warp reductions for `tl.max`/`tl.sum`,
and register allocation. What the author still decides: tile shapes and the program-id mapping (grouped ordering,
persistent row loops), masking, which dot precision to request, numerics (fp32 accumulate, online-softmax rescaling,
corrected variance), deterministic reduction structure (dw partials), and the autotune space.
The hand-written CUDA backend (`csrc/`) has to do all of the first group explicitly (smem tiles, bank-conflict padding,
`cp.async`/double buffering, WMMA/MMA fragment layout, register blocking, warp shuffles); here none of that is written.
Triton also does not remove the need to measure: fp32 attention at D=128 was 14x slower per FLOP than D=64 because 6 of its 7
autotune configs overflowed shared memory and the 7th compiled to a ~5 KB local-memory frame (`docs/optimization-log-triton.md`); e.g. large `BLOCK_*`/`num_stages` choices that exceed shared memory are
only discovered at launch (`OutOfResources`; surfaced as `UnsupportedError` on the explicit-config path, skipped by the autotuner).

## IR evidence (L40S sm_89, triton 3.6.0; `scripts/profiling/dump_triton_ir.py`, job 64916916)

One config per kernel, static instruction counts of the generated code (loop bodies appear once, so counts are per
loop-body copy, not dynamic). Full numbers: `benchmarks/traces/triton_ir/summary.json`; PTX + TTGIR kept for
`matmul_fp16`, `matmul_fp32_ieee`, `attention_fp16_d64_causal`.

| kernel (config) | PTX `mma.sync` | SASS | other | regs / spills (`n_spills` as reported by Triton) / smem |
|---|---|---|---|---|
| matmul fp16 (128x128x32, 4 warps) | 64 x `m16n8k16...f32.f16.f16.f32` | 64 HMMA, 0 FFMA | 16 ldmatrix, 32 cp.async | 252 / 0 / 32 KB |
| matmul bf16 (same) | 64 x `m16n8k16...f32.bf16.bf16.f32` | 64 HMMA, 0 FFMA | 16 ldmatrix, 32 cp.async | 252 / 0 / 32 KB |
| matmul fp32 `ieee` (64x64x32, 4 warps) | **0** | **0 HMMA**, 1024 FFMA | 1024 `fma.rn.f32`, 42 cp.async | 96 / 2 / 48 KB |
| attention fp16 causal, D=64 (64x64) | 128 (two loop bodies: unmasked + diagonal) | 128 HMMA, 36 FFMA | 68 `ex2.approx` = 68 MUFU.EX2 | 168 / 0 / 24 KB |
| attention bf16, D=64 | 64 | 64 HMMA | 34 `ex2.approx` | 156 / 0 / 24 KB |
| attention fp32 `ieee`, D=64 (the 64x64 dump config spills; the production fp32 space now excludes it, see below) | **0** | **0 HMMA**, 4104 FFMA | 40 MUFU.EX2 | 255 / 214 / 64 KB |
| probe: fp32 dot, `tf32` (positive control) | 32 x `m16n8k8...tf32` | 32 HMMA | | |
| probe: fp32 dot, `ieee` | **0** | 0 HMMA, 1024 FFMA | | |

So fp16/bf16 run on Tensor Cores (`mma.sync.m16n8k16`, fed by `ldmatrix` from `cp.async`-pipelined smem tiles), the
fp32 `ieee` kernels contain no Tensor Core instruction at all (pure FFMA), while the same fp32 dot compiled with `tf32`
does lower to `mma...tf32` -- confirming that `input_precision="ieee"` is what keeps fp32 results true-fp32.

## fp32 attention autotune space (L40S, jobs 64918676 / 64919257; details in `docs/optimization-log-triton.md`)

`scripts/profiling/triton_attention_configs.py` sweeps `(BM, BN, num_warps, num_stages)` per dtype/head dim and records
`n_regs`, `n_spills` (local-memory words/thread), SASS `LDL`/`STL`, smem and latency (`benchmarks/traces/triton_attention_configs.json`).
Triton's FMA `tl.dot` (fp32 `ieee`) holds both operands per thread with extent K (= D for `Q K^T`), so some tiles compile to a local frame of
thousands of words (0.3-5 TFLOPS) while spill-free ones reach ~14 TFLOPS. The fp32 spaces therefore contain only spill-free tiles
(`tests/triton_kernels` asserts `n_spills == 0` for every fp32 config, causal and not, D in {32, 64, 128}). Effect, same job, same GPU:
fp32 D=128 1,8,16384: 1143 -> 72.0 ms (13-16x non-causal, 2.3-2.4x causal), D=128 now at the D=64 FLOP rate (~14-15 TFLOPS);
fp16/bf16 unchanged.

## Validation (real GPU, L40S, jobs on Amarel)

Final run (job 64916923, L40S, torch 2.11.0+cu128, triton 3.6.0): `pytest tests/triton_kernels` -> **581 passed, 1 skipped**
(the skip is the 2-GPU `test_runs_on_non_current_device`; the node has one GPU); `tests/unit` 11 passed.
After the fp32 attention autotune-space change (adds per-config correctness/spill tests): job 64919576, **597 passed, 1 skipped** (same skip).
History: first full run on a cold Triton cache (job 64916788, 7m36s) gave 576 passed / 3 failed (below); the affected
subset after the fixes passed 209/209 (job 64916904).

Coverage (`tests/triton_kernels/`, `pytest.mark.triton`): every op x fp32/fp16/bf16 on shapes 1x1x1, odd, non-power-of-two,
K=4096, batched matmul, softmax rows up to 16384 (single block) and 16385 / 50000 (looped), norm rows up to 16384 and
33001 (looped); all 8 `matmul_configs()` x 3 dtypes on a 127x255x129 problem (boundary masking; every config fits for every dtype on L40S,
none skipped); softmax with +-1e4, wide range, all -inf rows and +inf elements in both paths (looped path also forced on short rows);
LayerNorm constant rows and a +1000 mean offset; attention B in {1,2}, H in {1,3}, N in {1,17,128,257,1000}, D in {32,64,128},
causal and not; rejection of unsupported D / dtype / non-contiguous / CPU / mismatched dtypes / bad weight shapes / grad on forward-only ops;
matmul and rms_norm gradients vs float64 autograd (fp32, bf16, 2D/3D, weight-only grad, 1500 rows > programs) plus fp32
central finite differences; autotune determinism; launches on a non-default stream (an in-place `x *= 2` queued behind a sleep on
the side stream must be seen by the op); import without triton -> ImportError; public-API dispatch and `last_backend()`.

Failures of the first run, and what they were:
1. `test_attention_peaky_scores_and_explicit_scale[fp32]` x2 (see numerical notes): test-regime conditioning, not a kernel bug.
2. `test_layer_norm_large_mean_offset_fp32[20000]`: a real bug in the looped LayerNorm (see below), fixed in `norm.py`.

Numerical notes
- Every comparison is `kernelforge.validation.assert_close` against `ops.reference.<op>(..., upcast=True)` computed on
  CPU in float64 from the same low-precision inputs; no tolerance in `validation.py` was changed.
- fp32 attention at extreme score range: with q,k ~ N(0, 3^2) (scores up to |s| ~ 40) the absolute error is ~3e-5, above
  the fp32 attention atol (1e-5). Plain fp32 PyTorch (`ops.reference.attention` without upcast, TF32 off) has the *same*
  error (3.0e-5 vs 3.0e-5 for the kernel at scale 3; 1.1e-5 vs 1.05e-5 at scale 2, measured in job 64916888): it is
  rounding of the scores amplified by softmax, not a kernel defect. The tolerance is right for O(1) scores, so that
  regime is tested relative to plain fp32 (`test_attention_fp32_error_is_conditioning_not_kernel`) and the main grid uses
  standard-normal inputs.
- Found by the tests: the first looped LayerNorm rounded `mean + E[x-mean]` onto the fp32 grid of |mean| (6e-5 at
  mean ~ 1000), giving 2e-5 output error; the correction is now applied to `x - mean` instead.

## Limitations
- `rms_norm` backward: N <= 8192 (single-block kernel); wider rows raise `UnsupportedError` at forward time when grad is needed. Forward works at any N.
- attention: forward only, D in {32,64,128}, equal q/k/v lengths, `B*H <= 65535`; no dropout, no arbitrary masks, no GQA.
- matmul: `batch <= 65535`, per-matrix size < 2^31 elements; backward uses the same kernel on transposed views (no fused epilogue); fp32 is true fp32 and therefore far from Tensor Core throughput.
- Autotune keys are coarse buckets (64/256/1024/4096): the pick is made at the first shape seen in a bucket and reused for every larger N in it (fp32 D=64 causal 1,8,16384 lost 9% to this); the first call per (bucket, D, causal, dtype) pays the tuning cost (benchmarks must warm up). The fp32 attention spaces are tuned on L40S only; nothing prunes spilling configs at run time on other GPUs. Different configs may round differently, so results are deterministic per process/config, not across configs.
- Performance claims are limited to the fp32 attention autotune section; otherwise this document and the tests are about correctness and code generation, benchmarks live elsewhere.
