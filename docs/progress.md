# Progress log

## 2026-12-07
- Environment: Windows 11 + WSL2 Ubuntu; Amarel reachable through WSL SSH ControlMaster. No local GPU.
- Amarel: CUDA 12.8.1 module provides nvcc/nsys/ncu/compute-sanitizer; uv venv with torch 2.11.0+cu128, triton 3.6.0.
  (First attempt pulled torch 2.15.0+cu132 from PyPI — mismatched with the 12.8 toolkit for extension builds; reinstalled from the cu128 index.)
- Discovery jobs 64916373-5 all ran on an L40S node (sm_89, driver 580.126.09).
- Scaffold + naive CUDA matmul: job 64916438, 31 tests passed on L40S (unit + cuda naive matmul, fp32/fp16/bf16, batched).
- Merged Triton backend (agent-b; 581 passed job 64916923) and CUDA backend (agent-a; 1645 passed job 64916965; memcheck/racecheck/synccheck clean).
- Merged main full suite on L40S: 2238 passed, 151 skipped (fp32-on-wmma rejections, 2-GPU test) — job btw 64917xxx (see .kf/fulltest.log).
- Transformer block demo (job 64917177): both backends numerically match torch (bf16 rel-L2 2.3e-3, fp32 8e-7) but are slower than torch (cuBLAS + flash SDPA): bf16 0.33 ms torch vs 0.77 triton / 1.48 cuda.
