# Normalization kernels: softmax, LayerNorm, RMSNorm, fused residual-add

Ops: `softmax`, `layer_norm`, `rms_norm` (+ backward), `add_layer_norm`, `add_rms_norm`. All reduce over the last dim of a
row-major contiguous tensor, accumulate statistics in fp32, and return the input dtype. Kernel-level detail (thread
mapping, register counts, the corrected two-pass variance) is in `docs/cuda-kernels.md`; Triton versions are in
`docs/triton-kernels.md`. This page is about *why* they perform the way they do.

## The workload is memory-bound
A row of `N` elements costs about 5-8 FLOPs per element (max/sum/exp or mean/var/scale) against `2 x sizeof(T)` bytes
(read + write), i.e. 1-3 FLOP/byte. The L40S ridge point is ~106 FLOP/byte (fp32 CUDA cores), so the only question is
**how close the kernel gets to DRAM bandwidth**. Everything below is about bytes and load instructions.

## Fused residual-add + norm

```mermaid
flowchart LR
  subgraph Unfused["torch: add, then norm (2 kernels)"]
    X1["x (read)"] --> ADD["h = x + r"]
    R1["r (read)"] --> ADD
    ADD --> H1["h (write)"]
    H1 --> H2["h (read again)"] --> N1["stats + normalize"] --> Y1["y (write)"]
  end
  subgraph Fused["kernelforge add_rms_norm (1 kernel)"]
    X2["x (read, 128-bit)"] --> REG["h = x + r in fp32 registers<br/>(row stays resident)"]
    R2["r (read, 128-bit)"] --> REG
    REG -->|"round to dtype"| H3["h (write)"]
    REG --> ST["warp/block reduce:<br/>sum(h^2) → rstd"] --> Y2["y = h·rstd·w (write)"]
  end
```

Bytes per element: unfused = read x, r, write h, read h, write y = **5**; fused = read x, r, write h, y = **4**.
So the best case for fusion is a 20% reduction, which is what was measured at large shapes (below). `h` is rounded to the
input dtype before the statistics are computed, matching `ops.reference.add_rms_norm` (and PyTorch's eager semantics).

## Row → hardware mapping (CUDA)
- `N ≤ 1024`: one **warp per row**, 4 rows per 128-thread block, values held in registers, butterfly `__shfl_xor_sync`
  reductions with no shared memory.
- `N > 1024`: one **block per row**; warp reductions followed by one shared-memory step across warps.
- **Vectorized path** (the default when `N·sizeof(T) % 16 == 0` and pointers are 16-byte aligned): 128-bit loads/stores
  (`LDG.E.128`/`STG.E.128` in SASS), the row is kept in fp32 registers (1-8 vectors/thread), and x is read from DRAM exactly
  once. Otherwise the scalar kernels run (2-byte loads, the second pass re-reads from L1/L2). `ext().set_norm_vec(0)`
  forces the scalar path for same-process A/B tests.

## Measured (bf16, median µs, L2 flushed, `benchmarks/results/normalization/*165012Z.jsonl`)

L40S (864 GB/s datasheet):

| op | shape | unfused PyTorch | torch native | CUDA | Triton |
|---|---|---|---|---|---|
| softmax | 4096×4096 | 206.3 | 112.0 | 106.0 | **102.7** |
| layer_norm | 4096×4096 | 314.1 | 116.9 | 104.4 | **103.9** |
| rms_norm | 4096×4096 | 183.5 | 120.0 | 105.0 | **104.6** |
| add_rms_norm | 16384×4096 | 2014.3 | 1024.0 | **834.2** | 839.4 |
| add_layer_norm | 16384×4096 | 3426.8 | 1026.2 | **834.0** | 846.0 |

A100-PCIE-40GB (1555 GB/s datasheet):

| op | shape | unfused PyTorch | torch native | CUDA | Triton |
|---|---|---|---|---|---|
| softmax | 16384×4096 | 1066.8 | 389.4 | **202.0** | 209.9 |
| layer_norm | 16384×4096 | 1942.4 | 236.0 | **207.8** | 227.2 |
| rms_norm | 16384×4096 | 916.0 | 222.5 | **201.5** | 218.9 |
| add_rms_norm | 16384×4096 | 1212.6 | 521.4 | **393.7** | 424.1 |
| add_layer_norm | 16384×4096 | 2239.8 | 536.3 | **396.6** | 428.2 |

"unfused PyTorch" = the op written with elementwise PyTorch primitives; "torch native" = `F.softmax`, `F.layer_norm`,
`F.rms_norm` (plus `x + r` for the fused ops).

## What the numbers say
- **Bandwidth plateau.** On L40S every good implementation (CUDA, Triton, torch native) converges to ~650 GB/s at large
  shapes, which is about 75% of the 864 GB/s datasheet figure. A plain device-to-device copy of 512 MiB, both
  `cudaMemcpy` and our own copy kernel, reaches 693-707 GB/s
  (`benchmarks/results/microbench/l40s-*-copy.jsonl`, L2 flushed). The norms therefore run at about 92-94% of the
  copy ceiling we measured on this board. On A100 the CUDA kernels reach ~1330-1364 GB/s, about 86-88% of 1555 GB/s.
- **Fusion.** The fused add+norm saves the one extra read+write of `h`: 1024 → 834 µs on L40S (−19%) and 521 → 394 µs on A100
  (−24%) at 16384×4096. That is the 20% predicted from bytes alone. At 4096×4096 on L40S the fused CUDA kernel is
  *slower* than torch's separate add + norm (219 vs 210 µs), because the working set fits in the 96 MB L2 and the
  "extra" pass is never a DRAM pass.
- **Vectorization** (A/B in the same process, `benchmarks/results/optimization/norm_l40s.jsonl`): bf16 4096-wide rows
  1.3-1.46× faster (layer_norm 154 → 105 µs, softmax 148 → 104 µs). It does not matter at hidden ≥ 8192, where the scalar
  kernel already reached the plateau. See `docs/optimization-log.md` entry 3.
- **Where we lose.** On L40S at 4096×4096 the CUDA kernels are 1-3% behind Triton, and the fused add+norm kernels are
  4-10% behind torch's separate add and norm, because the whole tensor stays resident in L2. At small shapes such as
  4096×768 all three good implementations land within 20-28 µs. Those shapes are launch- and latency-bound, and the
  ordering is close to run-to-run noise. The rms_norm backward kernel still uses scalar loads.
- **Numerics.** Vectorization changes the per-thread summation order, so the output is not bit-identical to the scalar path,
  but it stays in the same tolerance class (`tests/cuda/test_vectorized_norms_cuda.py`). A constant LayerNorm row still
  returns exactly `bias`, because of the corrected two-pass variance.

## Reproduce
```
kernelforge benchmark --suite normalization            # on a GPU node; or scripts/slurm/bench_normalization.sbatch
python scripts/profiling/bench_cuda_opt.py norm       # vec vs scalar A/B
```
