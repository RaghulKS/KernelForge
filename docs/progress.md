# Progress log

## 2026-12-07
- Environment: Windows 11 + WSL2 Ubuntu; Amarel reachable through WSL SSH ControlMaster. No local GPU.
- Amarel: CUDA 12.8.1 module provides nvcc/nsys/ncu/compute-sanitizer; uv venv with torch 2.11.0+cu128, triton 3.6.0.
  (First attempt pulled torch 2.15.0+cu132 from PyPI — mismatched with the 12.8 toolkit for extension builds; reinstalled from the cu128 index.)
- Discovery jobs 64916373-5 all ran on an L40S node (sm_89, driver 580.126.09).
- Scaffold + naive CUDA matmul: job 64916438, 31 tests passed on L40S (unit + cuda naive matmul, fp32/fp16/bf16, batched).
