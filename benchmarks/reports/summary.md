# KernelForge benchmark summary

Generated from 6767 measured result rows (GPUs: a100-pcie-40gb, l40s, v100-pcie-32gb).
All numbers come from `benchmarks/results`; sections without data are marked PENDING.

## Headlines

- matmul 8192^3 fp32: torch:cublas-tf32 100.44, torch:cublas-tf32 92.19, torch:cublas 39.98, triton:auto 37.27, cuda:regblock 30.82 TFLOPS
- matmul 8192^3 fp16: torch:cublas 204.74, triton:auto 188.73, torch:cublas 171.50, triton:auto 144.84, cuda:mma_pipe 135.86 TFLOPS
- matmul 8192^3 bf16: torch:cublas 212.46, triton:auto 202.28, torch:cublas 184.10, triton:auto 152.37, cuda:mma_pipe 145.90 TFLOPS
- PyTorch H2D pinned: peak 25.2 GB/s
- PyTorch H2D pageable: peak 17.1 GB/s
- PyTorch pipeline sync_pageable: wall 15.27 ms, overlap -0.00, 4.4 GB/s
- PyTorch pipeline sync_pinned: wall 6.32 ms, overlap -0.00, 10.6 GB/s
- PyTorch pipeline async_single_stream: wall 6.10 ms, overlap -0.01, 11.0 GB/s
- PyTorch pipeline multi_stream-2: wall 3.68 ms, overlap 0.43, 18.2 GB/s
- PyTorch pipeline multi_stream-3: wall 3.45 ms, overlap 0.47, 19.5 GB/s
- PyTorch pipeline sync_pageable: wall 56.03 ms, overlap -0.00, 4.8 GB/s
- PyTorch pipeline sync_pinned: wall 23.59 ms, overlap -0.00, 11.4 GB/s
- PyTorch pipeline async_single_stream: wall 23.37 ms, overlap -0.00, 11.5 GB/s
- PyTorch pipeline multi_stream-2: wall 13.55 ms, overlap 0.47, 19.8 GB/s
- PyTorch pipeline multi_stream-3: wall 12.75 ms, overlap 0.50, 21.1 GB/s
- PyTorch pipeline multi_stream-4: wall 14.24 ms, overlap 0.44, 18.9 GB/s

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
