# Matrix multiplication: optimization progression

All numbers are from an NVIDIA L40S. Each is the median of CUDA-event timings with the L2 flushed and TF32 off unless
stated. The final campaign ran the matmul suite three times (jobs 64926800, 64928299 and 64928300;
`benchmarks/results/matmul/l40s-*.jsonl`), and each table cell is the median of those three runs. FLOPs = 2·M·N·K.
Datasheet ceilings: FP32 91.6 TFLOPS and FP16/BF16 dense Tensor Core 362 TFLOPS, with sparsity excluded. Per-step
evidence is in `docs/optimization-log.md`.

## Progression at 4096³ (TFLOPS)
| variant | fp32 | fp16 | bf16 | what changed |
|---|---|---|---|---|
| naive | 5.1 | 5.1 | 5.1 | 1 thread / output, global loads |
| tiled (32) | 4.6 | 4.8 | 4.8 | shared-memory tiles |
| regblock | **35.2** | 37.6 | 37.2 | 128×128×8 block, 8×8 outputs / thread in registers, float4 loads |
| wmma | — | 90.2 | 76.7 | Tensor Cores via `nvcuda::wmma` 16×16×16, fp32 accumulate, single stage |
| wmma_pipe | — | 147.4 | 123.7 | + `cp.async` 3-stage global→shared pipeline |
| mma_pipe | — | **172.6** | **181.7** | PTX `ldmatrix` + `mma.sync.m16n8k16`, swizzled smem, 2 blocks/SM |
| Triton (autotuned) | 39.1 | 210.3 | 221.3 | grouped ordering, `tl.dot`, multi-stage pipelining |
| cuBLAS (`torch.matmul`) | 41.6 | 219.9 | 234.8 | vendor library |
| cuBLAS TF32 | 100.5 (fails fp32 tolerance) | | | 10-bit mantissa inputs |

`mma_pipe` reaches 78-79% of cuBLAS at 4096³. At 8192³ it reaches 136-146 TFLOPS, against 172-184 for cuBLAS and
189-201 for Triton.

A100-PCIE-40GB, 4096³, single run (job 64926802): regblock 15.0 (fp32), wmma 37.1, wmma_pipe 98.3, mma_pipe 128.8,
Triton 148.5, cuBLAS 199.2 TFLOPS (fp16). On A100 the custom kernels reach 65% of cuBLAS (fp16), against 78% on L40S.
The progression has the same shape on both GPUs.

## Why each step does (or does not) help
- **naive → tiled: no gain (negative result).** Both are bound by load-instruction issue, not DRAM: per FMA the
  naive kernel issues 2 global loads (served by L1/L2 — B rows are coalesced, A is a warp broadcast — and the 96 MB L2
  holds whole operands), the tiled kernel issues 2 shared loads. Shared memory removes DRAM/L2 traffic that was not
  the bottleneck. Arithmetic per loaded element stays 1 FMA / 2 loads in both.
- **tiled → regblock: 7×.** Each thread keeps an 8×8 accumulator tile; per k-step it loads 8 A + 8 B values from shared
  memory and performs 64 FMAs (4 FMAs per load instead of 0.5). This is the step that converts a load-bound kernel into
  an FMA-bound one; fp32 reaches 85% of cuBLAS (35.2 vs 41.6) and 38% of the FP32 datasheet peak.
  ptxas: no spills (docs/ptxas-report.txt). ptxas: 127-128 registers, 16 KB smem → 2 blocks (16 warps) per SM, 33% theoretical occupancy — higher ILP per
  thread beats more resident warps here.
- **regblock (fp16/bf16) ≈ regblock (fp32):** CUDA-core FMAs in fp32 regardless of storage type; low precision only
  halves bytes, which were not the limit.
- **wmma: 2.3× over regblock but 41% of cuBLAS.** Tensor Cores raise the math ceiling 4×, which exposes the memory
  pipeline: the wmma kernel loads global → registers → shared synchronously, one stage, so the Tensor Cores wait on
  every K tile. SASS showed bf16 `load_matrix_sync` lowering to scalar `LDS` + `MOVM` (fp16 gets `LDSM`), explaining
  bf16 < fp16. The cp.async pipelined variants (`wmma_pipe`, `mma_pipe`) attack exactly this.
- **Triton ≈ cuBLAS:** Triton's compiler emits `mma.sync.m16n8k16` (64 per loop body, PTX/SASS in
  `benchmarks/traces/triton_ir/`), `ldmatrix`, and software-pipelines loads with `cp.async` (num_stages) — the same
  ingredients cuBLAS uses. On large shapes Triton measured above `torch.matmul` in all three L40S runs: bf16
  4096×11008×4096 gave 213.1 vs 180.1 TFLOPS and bf16 8192³ gave 201.1 vs 183.5. cuBLAS is faster at 4096³ (234.8 vs
  221.3). On A100, cuBLAS is ahead at every large shape (204.7 vs 144.8 at fp16 8192³). We have not identified the cause of
  the L40S inversion. Without hardware counters we cannot see which cuBLAS kernel was selected or why it is slower.
- **TF32** gives 2.4× over fp32 cuBLAS but fails the fp32 tolerance at K=4096 (expected: 10-bit mantissa products).
- **cuBLAS fp16/bf16 at 1023×1025×1027 fails the tolerance** because PyTorch enables cuBLAS reduced-precision
  reductions by default; with `allow_{fp16,bf16}_reduced_precision_reduction=False` it passes
  (job 64918643, `benchmarks/results/experiments/`). Custom kernels always accumulate in fp32 and pass.

## Kernel structure

```mermaid
flowchart LR
  subgraph Naive["naive: thread (m,n)"]
    A1["A row m (global)"] --> F1["for k: acc += A[m,k]·B[k,n]"]
    B1["B col n (global)"] --> F1
  end
  subgraph Tiled["tiled: block = 32×32 outputs"]
    G2["global A,B tiles"] -->|"coalesced cooperative load"| S2["smem As[32][32], Bs[32][32]"]
    S2 -->|"__syncthreads; 32 FMAs/thread"| R2["acc (1 per thread)"]
  end
  subgraph Reg["regblock: block = 128×128, thread = 8×8"]
    G3["global (float4)"] --> S3["smem A^T, B (double buffer)"]
    S3 -->|"8 + 8 loads → 64 FMAs"| R3["acc[8][8] in registers"]
  end
  subgraph TC["wmma / mma_pipe"]
    G4["global"] -->|"cp.async (LDGSTS), 3 stages"| S4["smem (swizzled)"]
    S4 -->|"ldmatrix"| F4["fragments"] -->|"mma.sync m16n8k16"| R4["fp32 accum"]
  end
```

## Shape effects
- Small GEMMs (≤ 512³) are launch/latency bound: every implementation is < 30 TFLOPS; Triton's autotuned launch and
  cuBLAS's small-tile kernels win, our 128×128 tiles leave most of the 142 SMs idle (a 256×256 output has only 4 tiles).
- Non-multiple-of-tile shapes (1023×1025×1027, 127×4097×129) cost the custom kernels 20-50% from masked edge tiles
  and from losing the vectorized fast path (alignment checks fail).
- Wide-N transformer shapes (4096×11008×4096) behave like 4096³.
