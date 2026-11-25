# GPU architecture notes (what the benchmarks depend on)

Measured device facts below come from the `devinfo` microbenchmark / `kernelforge doctor` on Amarel (job 64916776, L40S).

## L40S (Ada Lovelace, sm_89)
| property | value | source |
|---|---|---|
| SMs | 142 | devinfo |
| L2 cache | 96 MiB (100 663 296 B) | devinfo |
| shared memory | 48 KiB/block default, 99 KiB opt-in/block, 100 KiB/SM | devinfo |
| registers | 65 536 per SM and per block | devinfo |
| warp size / max threads per SM | 32 / 1536 | devinfo |
| memory | 48 GB GDDR6 (44.4 GiB usable), 384-bit, ECC on | devinfo |
| async copy engines | 2 | devinfo (`asyncEngineCount`) |
| DRAM bandwidth (datasheet) | 864 GB/s | NVIDIA datasheet; derived from memory clock x bus width = 864.1 GB/s |
| FP32 / TF32 / FP16-BF16 tensor (dense) | 91.6 / 183 / 362.05 TFLOPS | NVIDIA datasheet (sparsity figures are 2x) |
| PCIe | Gen4 x16 | nvidia-smi snapshot in result rows |

## Why these matter for the experiments
- **L2 size** sets the benchmark flush size (2x L2) and the minimum buffer for DRAM-bandwidth claims (>4x L2). Copies below ~96 MiB are
  partly served from L2 and read well above the DRAM peak; the microbenchmarks mark rows with `bytes_over_4x_l2`.
- **Warps and coalescing**: a warp's 32 loads in one instruction are merged into 32-byte sectors per 128-byte line. Stride-s access
  touches s times more sectors for the same useful bytes (`strided`, `coalescing` microbenchmarks).
- **Occupancy** is limited by registers/thread, shared memory/block and threads/SM (`ncu` Occupancy section; `kernelforge build --ptxas`
  prints register/smem usage).
- **Tensor cores** (FP16/BF16/TF32) provide ~4x the FP32 CUDA-core peak; only kernels that issue MMA instructions can approach it.
- **Copy engines**: with 2 async engines H2D and D2H can run concurrently with kernels, which is what the multi-stream pipeline exploits
  (`docs/memory-and-streams.md`).
- **Other architectures on Amarel** (`--constraint ampere|volta|adalovelace`): A100 (sm_80), V100 (sm_70, no BF16, no TF32), L40S (sm_89).
  Peaks for each are tabulated in `src/kernelforge/hardware.py`.

## Execution hierarchy

```mermaid
flowchart LR
  G["grid (kernel launch)"] --> B1["thread block 0<br/>(runs on one SM)"]
  G --> B2["thread block 1"]
  G --> Bn["…"]
  B1 --> W1["warp 0: threads 0-31<br/>(SIMT, one instruction / cycle / scheduler)"]
  B1 --> W2["warp 1: threads 32-63"]
  W1 --> T["thread: registers,<br/>threadIdx/blockIdx"]
  SM["SM: 4 warp schedulers,<br/>64K regs, ≤100 KiB smem (L40S)"] -.hosts.-> B1
```

## Memory hierarchy (latency ↑, capacity ↑ going down)

```mermaid
flowchart TB
  R["registers (per thread, ~1 cycle)"] --> S["shared memory / L1 (per SM, 32 banks × 4 B)"]
  S --> L2["L2 cache (96 MiB on L40S, shared by all SMs)"]
  L2 --> D["DRAM / GDDR6 (48 GB, 864 GB/s datasheet)"]
  D --> H["host memory over PCIe Gen4 x16 (~25 GB/s pinned, measured)"]
```
