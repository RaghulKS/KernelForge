# Progress log

## 2026-12-07
- **Environment.**
  - Development host: Windows 11 + WSL2 Ubuntu, with no local GPU.
  - GPU work runs on Rutgers Amarel through SLURM (`scripts/amarel/remote.sh`).
  - Toolchain: CUDA 12.8.1 module (nvcc, nsys, ncu, compute-sanitizer), torch 2.11.0+cu128, triton 3.6.0.
  - A first install pulled torch+cu132, which did not match the 12.8 toolkit for extension builds, so torch was
    reinstalled from the cu128 index.
- **Scaffold and naive CUDA matmul.** 31 tests passed on L40S (job 64916438).
- **Triton backend.** 581 passed (job 64916923).
- **CUDA backend** (matmul naive/tiled/regblock/wmma, norms, attention). 1645 passed and sanitizer-clean (job 64916965).
  Merged full suite on L40S: 2238 passed (job 64917083).
- **First benchmark campaign** (L40S full; A100 and V100 quick):
  - Nsight Compute counters are blocked (`ERR_NVGPUCTRPERM`), so the evidence comes from ptxas, SASS and the
    occupancy API.
  - V100 ran only the C++ microbenchmarks: the torch cu128 wheel has no sm_70 kernels.
- **Optimizations** (`docs/optimization-log.md`, `docs/optimization-log-triton.md`):
  - regblock matmul: 7.6× over tiled.
  - wmma_pipe and mma_pipe (cp.async + ldmatrix/mma.sync): up to 2.3× over wmma.
  - 128-bit register-resident norms: up to 1.46×.
  - Triton fp32 D=128 attention config space rebuilt: 16×.
- **Final campaign** (L40S + A100):
  - L40S tests: 2858 passed (job 64926793).
  - `kernelforge validate`: CUDA 267/267 and Triton 147/147 on both GPUs.
  - compute-sanitizer, 4 tools: 0 errors (job 64926797).
  - L40S matmul suite repeated 3× (jobs 64926800, 64928299, 64928300); run-to-run spread has a median of 1.3%.
  - Transfers, attention and normalization suites ran on both GPUs.
  - Transformer-block demo on L40S (job 64928898).
- **Docs and report.** Every section of `benchmarks/reports` is measured (no PENDING sections), and the engineering
  report is written.
