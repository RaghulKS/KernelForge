"""FLOP and logical-byte formulas used for TFLOPS / GB/s / arithmetic intensity.

Conventions (documented in docs/benchmark-methodology.md):
  * GEMM FLOPs = 2*M*N*K (one multiply + one add per MAC). Bytes = compulsory traffic: A, B read once, C written once.
  * Attention FLOPs = 4*B*H*N^2*D (QK^T and PV, 2*B*H*N^2*D each); causal counts half (0.5x). Softmax FLOPs are
    ignored. Bytes = flash-style logical IO: read q,k,v + write o (the NxN matrix is NOT counted).
  * Normalization bytes = logical read + write of the activation tensors (plus weight/bias vectors).
Logical bytes are what the algorithm must move at minimum; actual DRAM traffic may be higher (re-reads, cache
misses) or lower (L2 hits) -- ncu's dram__bytes gives the measured value.
"""

from __future__ import annotations

DTYPE_BYTES = {"fp32": 4, "float32": 4, "fp16": 2, "float16": 2, "bf16": 2, "bfloat16": 2, "tf32": 4}
NORM_OPS = ("softmax", "layer_norm", "rms_norm", "add_rms_norm", "add_layer_norm")


def dtype_bytes(dtype) -> int:
    return DTYPE_BYTES[str(dtype).replace("torch.", "")]


def gemm_flops(m: int, n: int, k: int, batch: int = 1) -> float:
    return 2.0 * m * n * k * batch


def gemm_bytes(m: int, n: int, k: int, dtype, batch: int = 1) -> float:
    return float((m * k + k * n + m * n) * dtype_bytes(dtype) * batch)


def attention_flops(b: int, h: int, n: int, d: int, causal: bool = False) -> float:
    return 4.0 * b * h * n * n * d * (0.5 if causal else 1.0)


def attention_bytes(b: int, h: int, n: int, d: int, dtype) -> float:
    return 4.0 * b * h * n * d * dtype_bytes(dtype)


def norm_bytes(op: str, rows: int, hidden: int, dtype, weight: bool = True, bias: bool = True) -> float:
    """Logical bytes: softmax/layer_norm/rms_norm read x + write y; add_* read x, residual, write y and h=x+residual."""
    s, n = dtype_bytes(dtype), rows * hidden
    if op == "softmax":
        return 2.0 * n * s
    vec = hidden * s * ((1 if weight else 0) + (1 if bias and op.endswith("layer_norm") else 0))
    if op in ("layer_norm", "rms_norm"):
        return 2.0 * n * s + vec
    if op in ("add_layer_norm", "add_rms_norm"):
        return 4.0 * n * s + vec
    raise ValueError(f"unknown norm op {op}")


# Approximate scalar ops per element, used only to place norms on the roofline (they are bandwidth bound).
_NORM_FLOPS_PER_ELEM = {"softmax": 5, "layer_norm": 8, "rms_norm": 5, "add_layer_norm": 9, "add_rms_norm": 6}


def norm_flops(op: str, rows: int, hidden: int) -> float:
    return float(_NORM_FLOPS_PER_ELEM[op] * rows * hidden)


def unfused_intermediates(op: str, weight: bool = True, bias: bool = True) -> int:
    """Number of full-size (rows x hidden) temporaries materialized by ``ops.reference.<op>`` (the unfused
    textbook implementation), excluding the final output(s). Counted from the reference source:
      softmax: x-m, exp                                  -> 2
      layer_norm: x-mean, sq, x-mean (again), y, [y*w]   -> 3 + weight + bias  (last op is the output)
      rms_norm: x*x, x*rs                                -> 1 + weight
      add_*: h = x+residual is a returned output, so only the norm's temporaries count."""
    return {"softmax": 2, "layer_norm": 3 + int(weight) + int(bias), "rms_norm": 1 + int(weight),
            "add_layer_norm": 3 + int(weight) + int(bias), "add_rms_norm": 1 + int(weight)}[op]


def intermediate_bytes_avoided(op: str, rows: int, hidden: int, dtype, weight: bool = True, bias: bool = True) -> float:
    """Lower bound on HBM traffic a fused one-pass kernel avoids vs the unfused reference: each temporary is
    written once and read back at least once => 2 * temporaries * rows*hidden*itemsize."""
    return 2.0 * unfused_intermediates(op, weight, bias) * rows * hidden * dtype_bytes(dtype)


def arithmetic_intensity(flops: float, nbytes: float) -> float:
    return flops / nbytes if nbytes else float("nan")
