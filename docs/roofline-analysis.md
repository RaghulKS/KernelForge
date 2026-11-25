# Roofline analysis

Code: `src/kernelforge/reporting/roofline.py`; plot in the report (`benchmarks/reports`).

attainable(AI) = min(peak_compute, AI x peak_DRAM_bandwidth); ridge point = peak_compute / peak_bandwidth.
For the L40S (datasheet 864 GB/s): FP32 CUDA-core ridge = 91.6e12 / 864e9 = 106 FLOP/byte; FP16/BF16 tensor ridge = 362.05e12 / 864e9 = 419 FLOP/byte.

## Ceiling choice (labelled on every point)
| kernel | ceiling |
|---|---|
| fp32 / any non-tensor kernel | FP32 CUDA-core peak |
| `cuda:wmma`, cuBLAS/Triton/SDPA fp16, bf16 | FP16/BF16 tensor peak, dense, FP32 accumulate, **no sparsity** |
| `torch:cublas-tf32` | TF32 tensor peak, dense |
| fp16/bf16 non-tensor kernels | FP32 CUDA-core peak (proxy; no FP16 CUDA-core peak is tabulated) |
Triton fp32 `tl.dot` may use TF32; it is plotted against the FP32 ceiling so a point above it exposes that.
Normalization/softmax are never tensor-core kernels.

## Arithmetic intensity
Estimated AI = logical FLOPs / logical bytes (`benchmarking/formulas.py`), labelled `logical-estimate`. With Nsight Compute data,
measured AI = logical FLOPs / `dram__bytes` is reported as **hardware-counter**. The two differ when a kernel re-reads data or hits L2.

## Datasheet peaks (`hardware.py`, `PeakSpec`)
Dense numbers only. L40S: 864 GB/s, FP32 91.6, TF32 183, FP16/BF16 tensor **362.05** TFLOPS. NVIDIA's table prints `362.05 | 733*`
where `*` = with sparsity, so 733 is the sparsity figure; the dense rate is the unstarred 362.05
(https://www.nvidia.com/en-us/data-center/l40s/, checked 2026-12-07). A100 (312 dense / 624 sparse), V100 (125 SXM2 / 112 PCIe, FP16 in
FP32 accumulate) and the L40S were checked against NVIDIA product pages; entries marked `[recalled]` in `hardware.py` were not
re-fetched. Unknown GPU -> no peaks, no roofline. Peaks are theoretical: measured points sit below them.
