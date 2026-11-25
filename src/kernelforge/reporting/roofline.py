"""Roofline math.

attainable(AI) = min(peak_compute, AI * peak_bandwidth), with the compute ceiling chosen to match what the kernel
can actually execute:
  * fp32 / non-tensor kernels       -> FP32 CUDA-core peak
  * tf32 tensor-core kernels        -> TF32 tensor peak (dense)
  * fp16/bf16 tensor-core kernels   -> FP16/BF16 tensor peak (dense, FP32 accumulate, no sparsity)
  * fp16/bf16 non-tensor kernels    -> FP32 CUDA-core peak (proxy; no separate FP16 CUDA-core peak is tabulated)
Arithmetic intensity (AI) here is the LOGICAL estimate flops / logical_bytes (formulas.py). When ncu DRAM byte
counts are available, `measured_ai` = logical flops / measured DRAM bytes, labelled "hardware-counter".
Peaks are datasheet numbers (hardware.py), so measured points can only approach, never exceed, the ceiling.
"""

from __future__ import annotations

import math

from ..hardware import PeakSpec

NORM_OPS = ("softmax", "layer_norm", "rms_norm", "add_rms_norm", "add_layer_norm")


def ridge_point(peak_tflops: float, bw_gbs: float) -> float:
    """AI (FLOP/byte) where the memory and compute roofs meet."""
    return peak_tflops * 1e12 / (bw_gbs * 1e9)


def attainable_tflops(ai: float, peak_tflops: float, bw_gbs: float) -> float:
    return min(peak_tflops, ai * bw_gbs / 1e3)


def uses_tensor_core(op: str, impl: str, dtype: str) -> bool | None:
    """Best-effort classification from the implementation name (True/False). The rules are heuristics:
    - cuda:wmma and cublas-tf32 are tensor-core by construction; cuBLAS/SDPA fp16/bf16 GEMMs use tensor cores.
    - Triton fp16/bf16 matmul/attention use tl.dot -> tensor cores. Triton fp32 may use TF32 (tl.dot default);
      reported as non-tensor here, so points above the FP32 ceiling flag that.
    - Hand-written CUDA kernels other than wmma, and all normalization ops, are CUDA-core."""
    if op in NORM_OPS:
        return False
    low = dtype in ("fp16", "bf16")
    if impl in ("cuda:wmma", "torch:cublas-tf32"):
        return True
    if impl.startswith("cuda") or impl.startswith("reference"):
        return False
    if impl.startswith(("triton", "torch:cublas", "torch-sdpa")):
        return low
    return None


def ceiling(spec: PeakSpec, op: str, impl: str, dtype: str) -> tuple[float | None, str]:
    """(peak TFLOPS, human label) for a row."""
    tc = uses_tensor_core(op, impl, dtype)
    if tc and impl == "torch:cublas-tf32":
        return spec.tf32_tensor_tflops, "TF32 tensor-core peak (dense)"
    if tc and dtype == "fp16":
        return spec.fp16_tensor_tflops, "FP16 tensor-core peak (dense, FP32 acc)"
    if tc and dtype == "bf16":
        return spec.bf16_tensor_tflops, "BF16 tensor-core peak (dense, FP32 acc)"
    if dtype == "fp32" or tc is False:
        suffix = "" if dtype == "fp32" else " (proxy for non-tensor FP16/BF16 kernel)"
        return spec.fp32_tflops, "FP32 CUDA-core peak" + suffix
    return None, "unknown"


def roofline_point(row: dict, spec: PeakSpec | None, dram_bytes: float | None = None) -> dict | None:
    """Roofline coordinates for a measured result row (needs flops, bytes, tflops, status == ok)."""
    if spec is None or row.get("status") != "ok" or not row.get("flops") or not row.get("bytes") or not row.get(
            "tflops"):
        return None
    peak, label = ceiling(spec, row["op"], row["impl"], row["dtype"])
    if not peak:
        return None
    ai = row["flops"] / row["bytes"]
    att = attainable_tflops(ai, peak, spec.dram_gbs)
    ridge = ridge_point(peak, spec.dram_gbs)
    pt = {"ai": ai, "ai_source": "logical-estimate", "ceiling_tflops": peak, "ceiling_label": label,
          "ridge": ridge, "attainable_tflops": att, "achieved_tflops": row["tflops"],
          "pct_of_attainable": 100 * row["tflops"] / att, "bound": "memory" if ai < ridge else "compute"}
    if dram_bytes:
        pt["measured_ai"] = row["flops"] / dram_bytes
        pt["measured_ai_source"] = "hardware-counter (ncu dram bytes)"
    return pt


def measured_ai(flops: float, dram_bytes: float) -> float:
    return flops / dram_bytes if dram_bytes else math.nan
