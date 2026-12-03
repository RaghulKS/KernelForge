# Native CUDA kernels

Everything here is hand-written device code in `csrc/` (no cuBLAS/cuDNN/ATen math inside any kernel; ATen is
used only for allocation and validation). Python entry points live in `src/kernelforge/ops/cuda.py`
(`OPS_INFO` lists variants / dtypes / compute capability / backward support per op).

Common rules: fp32 / fp16 / bf16 in, same dtype out, **all accumulation and statistics in fp32**; row-major
contiguous only (non-contiguous inputs raise `UnsupportedError`, never silently copied); every host function
installs `OptionalCUDAGuard(x.device())`, launches on `getCurrentCUDAStream()` and calls `KF_LAUNCH_CHECK()`;
offsets that can exceed int32 use `int64_t`/`size_t`. All numbers below marked *ptxas* come from the real
`-Xptxas=-v` build on an L40S (sm_89, CUDA 12.8.1, `-O3`), full table in `docs/ptxas-report.txt`.

## Matmul (`csrc/matmul/`)
`C = A @ B`, `(M,K)@(K,N)` or batched `(B,M,K)@(B,K,N)` (batch on `gridDim.z`, so B <= 65535). Correct for
any M, N, K (K == 0 gives zeros). Autograd: `matmul` wraps a `torch.autograd.Function` whose backward calls
the *same* variant on explicit `.contiguous()` transposes: `dA = dC @ B^T`, `dB = A^T @ dC`.

| variant | tile / mapping | shared memory | registers (*ptxas*) |
|---|---|---|---|
| `naive` | 1 thread per C element, `threadIdx.x` -> column (coalesced B/C, broadcast A) | none | 40 |
| `tiled`, `tiled16` | TILE x TILE block (32 or 16), 1 thread per output; coalesced cooperative tile loads, `__syncthreads` x2 per K step, zero-filled boundary tiles | 2 x TILE x (TILE+1) floats (+1 padding), 8448 B / 2176 B | 38-39 |
| `regblock` | 128x128x8 block tile, 256 threads, 8x8 outputs per thread in registers, outer-product inner loop | A tile stored transposed `As[k][m]`, both tiles double-buffered (16 KB); next tile's global loads issued into registers before computing the current one, 1 barrier per step | 127-128, 0 spills |
| `wmma` | `nvcuda::wmma` 16x16x16, 128x128x32 block, 8 warps (2x4), warp tile 64x32 = 4x2 fragments, fp16/bf16 in, fp32 accumulate | A `[128][40]`, B `[32][136]` halves (+8 padding, fragment pointers stay 32 B aligned) + per-warp 16x20 fp32 epilogue staging, 29184 B | 152 |
| `wmma_pipe` | same tile / warp layout as `wmma` (sm_80+, fp16/bf16) but global->shared copies are `cp.async.cg` 16 B (LDGSTS) through a 3-stage pipeline, 1 barrier per BK=32 step; zero-fill by cp.async for partial tiles; vectorized 16 B epilogue | dynamic, 3 x (A `[128][40]` + B `[32][136]`) halves = 56832 B (opt-in > 48 KB); epilogue staging reuses the pipeline buffers | 131 (fp16) / 162 (bf16), 0 spills |
| `mma_pipe` | `wmma_pipe`'s pipeline with the Tensor Core instructions written directly in PTX: `ldmatrix.x4` (A) / `ldmatrix.x4.trans` (B) + `mma.sync.m16n8k16`, 128x128x32 block, warp tile 64x32 = 4 (m16) x 4 (n8) mma tiles, 3-stage `cp.async` pipeline, XOR-swizzled padding-free smem, `st.global.v4` epilogue (sm_80+, fp16/bf16) | dynamic, 3 x (A `[128][32]` + B `[32][128]`) halves = 49152 B, no padding (the 16 B chunk index is XOR-swizzled with a row function so ldmatrix / cp.async stay conflict free) | 128 (3-stage aligned, `__launch_bounds__(256, 2)`), 0 spills |

Vectorization: `regblock` uses `float4` global loads (A when `K%4==0`, B and C stores when `N%4==0`) only for fp32
with 16-byte-aligned pointers (checked on the host, so misaligned views fall back); otherwise the scalar path with
per-element bounds checks runs. `wmma` uses 16-byte loads when `K%8==0` / `N%8==0` and aligned. All variants
zero-fill partial tiles.
`wmma` limits: fp32 is rejected (`UnsupportedError`), bf16 needs sm_80+ (checked in Python and C++; the bf16
instantiation is a trap on `__CUDA_ARCH__ < 800`), fp16 needs sm_70+.
`wmma_pipe` takes the cp.async path per operand (`K%8==0` and A 16 B aligned for A; `N%8==0` and B aligned for B);
an operand that fails the check is loaded element-wise with zero fill into the same stage buffers (four kernel instances
per dtype), so any M, N, K and any contiguous view works. `ext().matmul_wmma_pipe(a, b, stages)` exposes the 2/3/4-stage
instances for tuning (2 and 4 only on the aligned path). The Python wrapper requires sm_80+ (fp16 and bf16 alike).
`mma_pipe` has the same operand-alignment split, boundary handling, stage instances (`ext().matmul_mma_pipe(a, b, stages)`)
and sm_80+ requirement. It exists because the SASS of the wmma-API kernels showed `wmma::load_matrix_sync` of bf16
fragments lowering to ~73 scalar `LDS` + `MOVM` per K tile (fp16 gets 12 `LDSM`), and because the +8-element padding that
`wmma_pipe` needs makes its 3-stage tile 56.8 KB, i.e. one block per SM; the swizzled 48 KB tile fits two.
Occupancy note from the register counts: `regblock` (128 regs x 256 threads) fits 2 blocks/SM, `wmma`
(152 x 256) fits 1 block/SM by registers. Per-kernel *theoretical* occupancy for every launched instance (CUDA occupancy
API, not achieved occupancy) is in `benchmarks/traces/occupancy/<gpu>.json`, produced by `scripts/profiling/occupancy_report.py`.

## Softmax (`normalization/softmax.cu`)
Last-dim softmax of `(..., N)`. `N <= 1024`: **one warp per row**, each lane keeps `ceil(N/32)` values in
registers (templated width 1,2,4,...,32), shuffle-butterfly max and sum, 4 rows per 128-thread block, x read
once (18-48 regs, no smem, *ptxas*). `N > 1024`: **one block per row** (128-1024 threads, ~N/4 rounded to a power of two),
strided loops with `block_reduce` (max, sum of exp, then write; row re-read from L1/L2). `expf` (not `__expf`)
and true division, so semantics match `ops.reference.softmax` exactly: all `-inf` row -> NaN, `+inf` element -> NaN
there and 0 elsewhere (row max not finite -> shift 0).

**Vectorized path** (default whenever `N % (16/sizeof(T)) == 0`, the input pointer is 16-byte aligned and the row fits in
at most 512 threads x 8 vectors; otherwise the scalar kernels above run unchanged): rows are read with 128-bit loads
(`LDG.E.128`) into fp32 registers once, reduced in registers (max, then sum of `expf`), and written with 128-bit stores.
`N <= 1024` keeps the one-warp-per-row structure (4 rows per 128-thread block); wider rows use one block per row of
`ceil(N/vec/items)` threads. `ext().set_norm_vec(0)` switches every norm / softmax launch back to the scalar kernels
(same-process before/after measurements; `set_norm_vec(n)` forces at least `n` vectors per thread).

## LayerNorm / add_layer_norm (`normalization/layernorm.cu`)
One block per row (threads = N/4 rounded to a power of two in [32, 1024]), strided coalesced loops, fp32
statistics via the **corrected two-pass** algorithm (mean0 = sum/N; dm = sum(x-mean0)/N; var = sum((x-mean0)^2)/N - dm^2;
output `((x - mean0) - dm) * rstd`). A constant row has zero variance and produces exactly `bias` (verified), and
the mean is never re-assembled in fp32 (which would cost `ulp(mean)` of accuracy when `|mean| >> std`). Weight and bias
are optional (`c10::optional`). `add_layer_norm` writes `h = x + residual` rounded to the input dtype and normalizes the
rounded `h` (matches `ops.reference.add_layer_norm`). The scalar kernel re-reads rows from L1/L2 for the later passes
(21-34 regs, 128 B smem).

**Vectorized path** (same applicability rule as softmax, plus 16-byte-aligned weight / bias / residual): the row is loaded
once with 128-bit loads into fp32 registers (`ITEMS` in {1, 2, 4, 8} vectors per thread), both passes of the corrected
two-pass statistics and the normalize / affine epilogue run on the registers, and the output is written with 128-bit
stores, so x is read from DRAM exactly once. The arithmetic is the same (fp32 accumulation, corrected two-pass); the
per-thread summation order differs from the scalar kernel, so results are not bit-identical to it but agree within the
validation tolerances, and a constant row still gives exactly `bias`.

## RMSNorm / add_rms_norm / backward (`normalization/rmsnorm.cu`)
Forward as above with one reduction; `rms_norm` also stores `rstd` (fp32, one per row). `add_rms_norm` is fused the same
way as `add_layer_norm`. **Backward**: `dx = r*dy*w - x*r^3*c/N` with `c = sum(dy*w*x)` (one block reduction per row);
`dw = sum_rows dy*x*r` is computed **without atomics**: the grid is capped at about one wave of resident blocks, block b
accumulates rows b, b+G, ... into its private fp32 partial row `partial[b][:]` (each column is owned by one thread, so no
race), then a second kernel sums the G partials per column in a fixed order with Neumaier compensation and rounds once
to the weight dtype. `rms_norm` is wired to `torch.autograd.Function` (gradients for x and weight). The forward kernels
(`rms_norm`, `add_rms_norm`) have the same register-cached 128-bit vectorized path as LayerNorm; the backward kernels are
unchanged (scalar loads).

## Attention (`attention/attention.cu`, `attention/attention_wmma.cu`)
`(B,H,N,D)` q/k/v, `D in {32,64,128}`, causal / non-causal, any N, `scale` default `1/sqrt(D)`, forward only. Both variants follow
the online-softmax tiling of Dao et al. 2022 in much narrower scope (forward only, fixed tiling, three head dims) -- they
are not FlashAttention. The N x N score matrix is never materialized; running max `m`, denominator `l` and the fp32 output
accumulator are rescaled by `exp(m_old - m_new)` once per KV tile; `O = acc / l`; causal tiles past the diagonal are skipped.

* `tiled` (CUDA cores): block = 64 query rows, 256 threads = 64 row-groups of 4 lanes (a lane owns an interleaved subset
  of the row's `D/4` float4 chunks, so K/V reads are conflict-free and broadcast across groups; the dot product is
  completed with two xor-shuffles). K and V tiles (BLOCK_N = 64, or 32 for D = 128) are staged in shared memory as fp32
  (16-32 KB). 128-164 registers, no spills (*ptxas*); 130 registers is just above the 128 needed for 2 blocks/SM at
  256 threads, so `__launch_bounds__(256, 2)` is an untested tuning knob.
* `wmma` (Tensor Cores, fp16/bf16 only): block = 4 warps, each warp owns 16 query rows; `S = QK^T` and `PV` use 16x16x16
  fragments (K read as a col-major B operand). Scores go through a per-warp shared-memory tile for the row-wise online
  softmax (lane = row x half-row, one xor-shuffle), P is rounded to the input dtype and its rounded values are summed into `l`,
  and the PV result is merged into register-resident running output rows. Dynamic shared memory 41984 / 54272 / 73728 B for
  D = 32 / 64 / 128 (opt-in above 48 KB via `cudaFuncSetAttribute`); 114-150 registers, no spills (*ptxas*). fp32 is rejected;
  bf16 needs sm_80+.

## Validation tooling
* `tests/cuda/` (real GPU): every variant x fp32/fp16/bf16 x odd / non-tile-divisible / non-multiple-of-4 shapes, K = 4096,
  N = 8192 / 16384 norms, batched matmul, adversarial softmax (+-1e4, wide dynamic range, all `-inf` rows, `+inf`, odd N),
  constant LayerNorm rows, attention B x H x N x D x causal sweep, gradient tests (matmul all variants; rms_norm vs float64
  autograd in fp32/bf16/fp16 plus an fp32 finite-difference check), rejection tests, non-default-stream tests.
  References are `ops.reference.<op>(..., upcast=True)` on the CPU in float64; tolerances are those of `validation.py`.
* `scripts/profiling/sanitize_cuda.py` runs every kernel once on small / odd shapes under `compute-sanitizer`
  (memcheck, racecheck, synccheck, `PYTORCH_NO_CUDA_MEMORY_CACHING=1`); summaries in `docs/sanitizer-report.txt`.

## Limitations / known gaps
* No fp64, no non-contiguous inputs, no empty tensors for norms / softmax / attention (rejected with `UnsupportedError`);
  matmul accepts empty M/N and K = 0.
* `matmul` per-matrix sizes must fit int32 (`M*K`, `K*N`, `M*N < 2^31`); batch <= 65535; attention `B*H <= 65535`.
* Norm / softmax forward kernels fall back to the scalar-load kernels (row re-read from L1/L2) when `N` is not a multiple of
  16 bytes of elements, a pointer is not 16-byte aligned, or the row is wider than 512 threads x 8 vectors (e.g. > 32768
  bf16 elements); the rms_norm backward is scalar-load. `tiled`/`regblock`/`wmma` are single-stage (regblock
  double-buffers smem, wmma does not); the cp.async pipelines are `wmma_pipe` / `mma_pipe` (sm_80+, fp16/bf16 only).
* Attention has no backward; `wmma` attention rounds P to fp16/bf16 before PV (the usual Tensor Core trade-off).
* fp32 accuracy is bounded by fp32 arithmetic: with attention logits of magnitude ~100-300 every fp32 implementation
  (including PyTorch's) is off by ~1e-4 against a float64 reference, beyond the unit-scale fp32 tolerance in `validation.py`;
  `test_attention_fp32_huge_logits_accuracy_parity` therefore checks the kernel is no worse than PyTorch's fp32 math there,
  and the unit-scale/large-logit (std ~10) tests use the stock tolerances.
* Measured before/after results for the optimizations above, with SASS / ptxas / occupancy evidence and job ids, are in
  `docs/optimization-log.md`; this document makes no speed claims.
