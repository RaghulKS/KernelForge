# KernelForge benchmark summary

Generated from 692 measured result rows (GPUs: l40s).
All numbers come from `benchmarks/results`; sections without data are marked PENDING.

## Headlines

- matmul 8192^3 fp32: torch:cublas-tf32 91.77, torch:cublas 40.50 TFLOPS
- matmul 8192^3 fp16: torch:cublas 175.75 TFLOPS
- PyTorch H2D pinned: peak 25.1 GB/s
- PyTorch H2D pageable: peak 16.6 GB/s
- PyTorch pipeline sync_pageable: wall 15.27 ms, overlap -0.00, 4.4 GB/s
- PyTorch pipeline sync_pinned: wall 6.32 ms, overlap -0.00, 10.6 GB/s
- PyTorch pipeline async_single_stream: wall 6.10 ms, overlap -0.01, 11.0 GB/s
- PyTorch pipeline multi_stream-2: wall 3.68 ms, overlap 0.43, 18.2 GB/s
- PyTorch pipeline multi_stream-3: wall 3.45 ms, overlap 0.47, 19.5 GB/s

## Sections

| section | status |
|---|---|
| Runs and data provenance | measured |
| Skipped, unsupported, failed and OOM cases | measured |
| Kernel latency by implementation | measured |
| Matmul TFLOPS by shape | measured |
| Matmul TFLOPS by dtype | measured |
| CUDA matmul optimization progression | measured |
| Triton config comparison | PENDING — no measured data |
| Normalization latency | measured |
| Fusion benefit | measured |
| Attention latency vs sequence length | measured |
| Attention peak memory vs sequence length | measured |
| Numerical error vs dtype | measured |
| H2D bandwidth: pageable vs pinned | measured |
| H2D / compute / D2H pipeline throughput by mode | measured |
| Microbenchmarks: logical bandwidth | measured |
| Occupancy and registers (Nsight Compute) | PENDING — no measured data |
| Roofline | measured |
| Hardware comparison | PENDING — no measured data |
