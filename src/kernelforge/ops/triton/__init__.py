"""Triton backend: real ``@triton.jit`` kernels for matmul, softmax, layer/RMS norm (+ fused residual add)
and tiled online-softmax attention. Targets triton 3.6 / torch 2.11 on NVIDIA GPUs (validated on L40S, sm_89).

Importing this module without ``triton`` installed raises ImportError; CPU tensors raise
``kernelforge.UnsupportedError`` (never a silent fallback).
"""

try:
    import triton  # noqa: F401
except ImportError as e:  # ModuleNotFoundError is a subclass
    raise ImportError(
        "kernelforge.ops.triton requires the 'triton' package (pip install 'triton>=3.0'; tested with triton "
        "3.6.0 + torch 2.11 cu128). Use backend='reference' or backend='cuda' instead."
    ) from e

from .attention import attention
from .matmul import matmul, matmul_configs
from .norm import add_layer_norm, add_rms_norm, layer_norm, rms_norm
from .softmax import softmax

_DT = ("float32", "float16", "bfloat16")
OPS_INFO = {
    "matmul": dict(
        dtypes=_DT, has_backward=True,
        tuning=["BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "num_warps", "num_stages"],
        notes="2D or batched 3D; grouped (GROUP_M) program ordering; <=8-config autotune keyed on bucketed M/N/K "
              "or explicit config= (bypasses autotune); fp32 uses input_precision='ieee' (not TF32); fp32 accumulate."),
    "softmax": dict(
        dtypes=_DT, has_backward=False, tuning=["BLOCK (next_pow2(N)) / num_warps; looped block above 16384"],
        notes="one program per row; online-softmax loop for N > 16384; non-finite semantics match the reference."),
    "layer_norm": dict(
        dtypes=_DT, has_backward=False, tuning=["BLOCK / num_warps; looped block above 8192"],
        notes="corrected two-pass fp32 statistics; optional weight/bias (constexpr flags)."),
    "rms_norm": dict(
        dtypes=_DT, has_backward=True, tuning=["BLOCK / num_warps; looped block above 8192 (forward only)"],
        notes="backward: dx per row from saved fp32 rstd, dw from per-program fp32 partials (N <= 8192)."),
    "add_layer_norm": dict(
        dtypes=_DT, has_backward=False, tuning=["BLOCK / num_warps"],
        notes="h = x + residual rounded to the input dtype, stored and normalized; returns (y, h)."),
    "add_rms_norm": dict(
        dtypes=_DT, has_backward=False, tuning=["BLOCK / num_warps"],
        notes="h = x + residual rounded to the input dtype, stored and normalized; returns (y, h)."),
    "attention": dict(
        dtypes=_DT, has_backward=False, tuning=["BLOCK_M", "BLOCK_N", "num_warps", "num_stages"],
        notes="forward only; online-softmax tiling (Dao et al. 2022); causal tile skipping; D in {32,64,128}; "
              "autotuned (7 configs) keyed on bucketed N, D, causal; fp32 uses ieee dot."),
}

__all__ = ["OPS_INFO", "matmul", "matmul_configs", "softmax", "layer_norm", "rms_norm", "add_layer_norm",
           "add_rms_norm", "attention"]
