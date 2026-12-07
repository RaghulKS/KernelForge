# KernelForge benchmark summary

Generated from 6923 measured result rows (GPUs: a100-pcie-40gb, l40s, v100-pcie-32gb).
All numbers come from `benchmarks/results`; sections without data are marked PENDING.

## Headlines

- NVIDIA A100-PCIE-40GB matmul 8192^3 fp32: torch:cublas-tf32 100.4, torch:cublas 17.4, triton:auto 16.8, cuda:regblock 15.5, cuda:tiled 3.8 TFLOPS
- NVIDIA A100-PCIE-40GB matmul 8192^3 fp16: torch:cublas 204.7, triton:auto 144.8, cuda:mma_pipe 126.9, cuda:wmma_pipe 97.5, cuda:wmma 40.6 TFLOPS
- NVIDIA A100-PCIE-40GB matmul 8192^3 bf16: torch:cublas 212.5, triton:auto 152.4, cuda:mma_pipe 133.9, cuda:wmma_pipe 87.1, cuda:wmma 37.2 TFLOPS
- NVIDIA A100-PCIE-40GB PyTorch H2D pinned: peak 25.2 GB/s
- NVIDIA A100-PCIE-40GB PyTorch H2D pageable: peak 15.9 GB/s
- NVIDIA A100-PCIE-40GB PyTorch pipeline sync_pageable (16 chunks): wall 57.57 ms, overlap -0.00, 4.7 GB/s
- NVIDIA A100-PCIE-40GB PyTorch pipeline sync_pinned (16 chunks): wall 24.38 ms, overlap -0.00, 11.0 GB/s
- NVIDIA A100-PCIE-40GB PyTorch pipeline async_single_stream (16 chunks): wall 24.26 ms, overlap -0.01, 11.1 GB/s
- NVIDIA A100-PCIE-40GB PyTorch pipeline multi_stream-2 (16 chunks): wall 14.02 ms, overlap 0.46, 19.1 GB/s
- NVIDIA A100-PCIE-40GB PyTorch pipeline multi_stream-3 (16 chunks): wall 12.95 ms, overlap 0.51, 20.7 GB/s
- NVIDIA A100-PCIE-40GB PyTorch pipeline multi_stream-4 (16 chunks): wall 14.48 ms, overlap 0.45, 18.5 GB/s
- NVIDIA L40S matmul 8192^3 fp32: torch:cublas-tf32 92.6, torch:cublas 39.8, triton:auto 36.9, cuda:regblock 30.6, cuda:tiled 4.3 TFLOPS
- NVIDIA L40S matmul 8192^3 fp16: triton:auto 186.9, torch:cublas 169.4, cuda:mma_pipe 134.1, cuda:wmma_pipe 118.5, cuda:wmma 74.0 TFLOPS
- NVIDIA L40S matmul 8192^3 bf16: triton:auto 199.3, torch:cublas 181.4, cuda:mma_pipe 144.2, cuda:wmma_pipe 115.1, cuda:wmma 65.1 TFLOPS
- NVIDIA L40S PyTorch H2D pinned: peak 25.2 GB/s
- NVIDIA L40S PyTorch H2D pageable: peak 16.8 GB/s
- NVIDIA L40S PyTorch pipeline sync_pageable (16 chunks): wall 59.70 ms, overlap -0.00, 4.5 GB/s
- NVIDIA L40S PyTorch pipeline sync_pinned (16 chunks): wall 27.08 ms, overlap -0.00, 9.9 GB/s
- NVIDIA L40S PyTorch pipeline async_single_stream (16 chunks): wall 26.89 ms, overlap -0.00, 10.0 GB/s
- NVIDIA L40S PyTorch pipeline multi_stream-2 (16 chunks): wall 15.09 ms, overlap 0.47, 17.8 GB/s
- NVIDIA L40S PyTorch pipeline multi_stream-3 (16 chunks): wall 12.93 ms, overlap 0.55, 20.8 GB/s
- NVIDIA L40S PyTorch pipeline multi_stream-4 (16 chunks): wall 14.24 ms, overlap 0.50, 18.8 GB/s

## Sections

| section | status |
|---|---|
| Runs and data provenance | measured |
| Skipped, unsupported, failed and OOM cases | measured |
| Kernel latency by implementation | measured |
| Matmul TFLOPS by shape | measured |
| Matmul TFLOPS by dtype | measured |
| CUDA matmul optimization progression | measured |
| Triton config comparison | measured |
| Normalization latency | measured |
| Fusion benefit | measured |
| Attention latency vs sequence length | measured |
| Attention peak memory vs sequence length | measured |
| Numerical error vs dtype | measured |
| H2D bandwidth: pageable vs pinned | measured |
| H2D / compute / D2H pipeline throughput by mode | measured |
| Microbenchmarks: logical bandwidth | measured |
| Occupancy and registers | measured |
| Roofline | measured |
| Hardware comparison | measured |
