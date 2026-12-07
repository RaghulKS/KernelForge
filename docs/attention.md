# Attention: tiled forward with online softmax

`kf.attention(q, k, v, causal=False, scale=None, backend=...)`: `q, k, v` are `(B, H, N, D)` with equal N and
`D ∈ {32, 64, 128}`, in fp32, fp16 or bf16. Forward only. Implementations:

| impl | where | math units |
|---|---|---|
| `cuda` variant `tiled` | `csrc/attention/attention.cu` | CUDA cores (fp32 FMA) |
| `cuda` variant `wmma` | `csrc/attention/attention_wmma.cu` | Tensor Cores (`nvcuda::wmma` 16×16×16), fp16/bf16 only |
| `triton` | `src/kernelforge/ops/triton/attention.py` | Tensor Cores via `tl.dot` (fp32 uses `input_precision="ieee"`) |
| reference | `ops.reference.attention` | explicit `softmax(QKᵀ·scale)V` with the full N×N matrix |

All three kernels use the online-softmax tiling from FlashAttention (Dao et al., 2022, arXiv:2205.14135; online softmax
from Milakov & Gimelshein, 2018, arXiv:1805.02867). The scope is much narrower than FlashAttention: forward only, fixed
tiles, three head dims, no dropout or arbitrary masks. These are *not* FlashAttention, and the FlashAttention library is
used only as a benchmark baseline through `torch.nn.functional.scaled_dot_product_attention`.

## Online softmax over KV tiles

```mermaid
flowchart TB
  Q["Q tile (BM rows × D)<br/>loaded once into registers / smem"] --> L
  subgraph L["for each KV tile j (BN rows); causal: stop at the diagonal tile"]
    S["S = Q·K_jᵀ · scale<br/>(BM × BN, registers / per-warp smem)"] --> M["m_new = max(m, rowmax(S))"]
    M --> P["P = exp(S − m_new)"]
    M --> C["c = exp(m − m_new)"]
    P --> LS["l = l·c + rowsum(P)"]
    C --> LS
    P --> ACC["acc = acc·c + P·V_j  (fp32)"]
    C --> ACC
  end
  L --> O["O = acc / l  → store in input dtype"]
```

The N×N score matrix never exists in memory. Each program keeps three fp32 quantities: `m`, the running row max;
`l`, the running denominator; and `acc`, the unnormalized output row. Whenever a new tile raises the row max, the
old values are rescaled once. Extra memory is therefore O(B·H·N·D) instead of O(B·H·N²), visible in the
peak-memory column below. Causal masking skips every KV tile that lies entirely above the diagonal and masks only
the diagonal tile itself.

Numerical notes:
- Statistics and accumulation are always fp32.
- The `wmma` variant rounds P to the input dtype before the P·V Tensor Core product. It sums those *rounded* values
  into `l`, so the normalization stays consistent with what was actually multiplied.
- Triton computes `exp2` with `scale·log2(e)` folded in.
- The bf16 errors below (~2e-3 rel-L2) match SDPA flash and cuDNN on the same inputs. They come from bf16 storage
  of P and O, not from the algorithm.

## Hardware mapping
- **tiled (CUDA cores):**
  - A block holds 64 query rows and 256 threads, i.e. 4 lanes per row. Each lane owns D/4 of the row's float4 chunks.
  - Dot products are completed with two xor-shuffles.
  - K and V tiles are staged in shared memory as fp32 (16-32 KB).
  - The kernel is FMA-bound at about 13-15 TFLOPS on L40S. It does fp32 FMAs regardless of the storage dtype.
- **wmma (Tensor Cores):**
  - A block is 4 warps; each warp owns 16 query rows.
  - QKᵀ and PV use 16×16×16 fragments. Scores go through a per-warp shared-memory tile for the row-wise online softmax.
  - Dynamic shared memory is 41-72 KB depending on D, and the variant uses 114-150 registers with no spills.
  - It is single-stage: there is no cp.async prefetch of the next K/V tile, the same weakness that `wmma` matmul had
    before `wmma_pipe`.
- **Triton:**
  - The grid is `(cdiv(N, BM), B·H)`.
  - Configs are autotuned per dtype and D (`attention_configs`). The fp32 D=128 space was rebuilt from spill
    measurements, a 16× speedup recorded in `docs/optimization-log-triton.md`.

## Measured: causal, D=128, B=1, H=8, N=16384 (median ms, TFLOPS on causal FLOPs, peak extra memory)

`benchmarks/results/attention/`, L2 flushed. TFLOPS use the causal FLOP count (half of the dense count).

A100-PCIE-40GB (job 64926806):

| impl | fp16 ms | fp16 TFLOPS | bf16 ms | bf16 rel-L2 | peak mem |
|---|---|---|---|---|---|
| reference (explicit N×N) | 69.1 | 8.0 | 69.2 | 6.1e-3 | 12.3 GiB |
| SDPA math | 135.5 | 4.1 | 135.6 | 3.6e-5 | 19.3 GiB |
| cuda `tiled` | 76.3 | 7.2 | 76.1 | 5.6e-5 | 32 MiB |
| cuda `wmma` | 12.1 | 45.6 | 13.8 | 2.2e-3 | 32 MiB |
| triton | 4.22 | 130.4 | 4.11 | 2.2e-3 | 32 MiB |
| SDPA mem-efficient | 6.42 | 85.6 | 6.30 | 2.3e-3 | 32 MiB |
| SDPA flash | **3.83** | **143.6** | **3.75** | 2.2e-3 | 33 MiB |
| SDPA cuDNN | 4.00 | 137.5 | 3.89 | 2.2e-3 | 32 MiB |

L40S (job 64928949):

| impl | fp16 ms | fp16 TFLOPS | bf16 ms | bf16 rel-L2 | peak mem |
|---|---|---|---|---|---|
| reference (explicit N×N) | 107.8 | 5.1 | 108.0 | 5.9e-3 | 12.3 GiB |
| SDPA math | 166.5 | 3.3 | 166.5 | 5.0e-5 | 19.3 GiB |
| cuda `tiled` | 36.1 | 15.2 | 36.2 | 6.8e-5 | 32 MiB |
| cuda `wmma` | 7.77 | 70.8 | 9.53 | 2.1e-3 | 32 MiB |
| triton | **2.98** | **184.7** | 2.88 | 2.2e-3 | 32 MiB |
| SDPA mem-efficient | 4.74 | 116.0 | 4.64 | 2.2e-3 | 32 MiB |
| SDPA flash | 3.43 | 160.1 | 3.21 | 2.2e-3 | 33 MiB |
| SDPA cuDNN | **2.98** | **184.8** | **2.82** | 2.2e-3 | 32 MiB |

## Reading the numbers
- **Memory.** The explicit reference and SDPA-math materialize N×N scores, which take 12-19 GiB at N = 16384. Every tiled
  implementation needs 32 MiB, which is just q, k, v and o. That is the main point of the algorithm.
- **Triton is within 10% of flash and cuDNN.** On L40S at N = 16384, Triton is level with cuDNN and 13% ahead of SDPA flash. The
  Triton kernel file is 141 lines, and its tile loop, Tensor Core lowering, `cp.async` pipelining and autotuning come
  from the compiler.
- **The CUDA kernels are well behind.**
  - `tiled` uses CUDA cores and is 10× (L40S) to 20× (A100) slower than flash. Tensor Cores are the whole
    difference.
  - `wmma` recovers 4.6-6.3× over `tiled`, but it is still 2.6-2.9× slower than Triton.
  - The measured reasons are a single-stage memory pipeline (the K/V load is not overlapped with MMA), a softmax
    round-trip through shared memory, and 16-row warp tiles.
  - The fixes would be the same ones applied to matmul (cp.async multi-stage K/V, ldmatrix/mma.sync fragments,
    register-resident softmax). They were not done; see `docs/limitations.md`.
- **fp32.** SDPA flash and cuDNN reject fp32; those rows are recorded as `unsupported`, not dropped. `wmma` is also
  fp16/bf16 only. For fp32 the comparison is Triton `ieee` vs SDPA mem-efficient vs `tiled`.

## Reproduce
```
kernelforge benchmark --suite attention        # GPU node; scripts/slurm/bench_attention.sbatch
pytest tests/cuda/test_attention_cuda.py tests/triton_kernels/test_triton_attention.py
```
