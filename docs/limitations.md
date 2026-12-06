# Limitations and compatibility

## Tested environment
| item | version |
|---|---|
| GPUs (full suites) | NVIDIA L40S (Ada, sm_89, 48 GB, driver 580.126.09) |
| GPUs (full suites) | NVIDIA A100-PCIE-40GB (Ampere, sm_80, 40 GB): tests, validation, all benchmark suites |
| GPUs (microbenchmarks only) | NVIDIA V100-PCIE-32GB (sm_70) |
| CUDA toolkit | 12.8.1 (nvcc, nsys, ncu, compute-sanitizer) |
| PyTorch / Triton | 2.11.0+cu128 / 3.6.0 |
| Python / host compiler | 3.11 / GCC 11.5 |

## Support matrix
| op | cuda | triton | dtypes | min CC | backward |
|---|---|---|---|---|---|
| matmul | naive, tiled, tiled16, regblock (all dtypes); wmma (fp16 sm_70+, bf16 sm_80+); wmma_pipe / mma_pipe (fp16/bf16, sm_80+) | autotuned + explicit configs | fp32/fp16/bf16 | 7.0 (torch wheel: 7.5) | yes (same kernel) |
| softmax, layer_norm, add_layer_norm, add_rms_norm | yes | yes | fp32/fp16/bf16 | — | no (forward-only, raises) |
| rms_norm | yes | yes | fp32/fp16/bf16 | — | yes (triton: N ≤ 8192) |
| attention (B,H,N,D), D∈{32,64,128}, equal q/k length | tiled (CUDA cores), wmma (fp16/bf16 Tensor Cores) | yes | fp32/fp16/bf16 | — | no (forward-only, raises) |

## Known limitations
- **Hardware counters unavailable.** Nsight Compute returns `ERR_NVGPUCTRPERM` on Amarel L40S and A100 nodes (jobs 64917376, 64917377); enabling it needs an admin driver setting. Occupancy is therefore *theoretical* (CUDA occupancy API + ptxas), DRAM traffic is *logical* bytes, and roofline points are estimates. `kernelforge profile --tool nsight-compute` works where counters are permitted.
- **V100:** PyTorch 2.11 cu128 wheels ship no sm_70 kernels ("no kernel image is available"), so the PyTorch-based suites cannot run there; only the standalone CUDA microbenchmarks ran on V100.
- **Not faster than vendor libraries in general.** cuBLAS and FlashAttention/cuDNN SDPA remain faster than the custom CUDA GEMM/attention kernels; see `docs/engineering-report.md` for the measured gaps and reasons.
- Attention: forward only, no dropout, no arbitrary masks (causal or none), equal q/k sequence length, no GQA/MQA, no KV cache.
- Norms reduce over the last dim only; rows wider than the vectorized plan fall back to scalar-load CUDA kernels.
- Matmul inputs must be contiguous row-major; transposed views are rejected (no implicit copies).
- Single-GPU only; no multi-GPU / NCCL work.
- Benchmarks ran on a shared cluster without exclusive-node guarantees or locked clocks; each row stores an nvidia-smi clock/temperature/power snapshot, and medians over adaptive 5-200 reps (~300 ms of measurement) with L2 flush are reported.
- The CUDA extension is JIT-built from source (requires nvcc matching torch's CUDA major version); there is no prebuilt wheel.
