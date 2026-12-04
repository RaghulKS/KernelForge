"""Native CUDA C++ backend: JIT-builds csrc/ into a PyTorch extension and wraps each op with
Python-side validation (device, dtype, contiguity, capability) before calling the kernel."""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path

import torch

from .._validate import (
    check,
    check_capability,
    check_contiguous,
    check_dtype,
    check_gpu,
    check_no_grad,
    check_same,
)

CSRC = Path(__file__).resolve().parents[3] / "csrc"
EXCLUDE_DIRS = {"microbench"}  # standalone executables built by CMake, not part of the extension


def sources() -> list[str]:
    files = [CSRC / "bindings.cpp"] + sorted(CSRC.rglob("*.cu"))
    return [str(f) for f in files if not EXCLUDE_DIRS.intersection(f.relative_to(CSRC).parts)]


@functools.cache
def ext(verbose: bool = False):
    """Build (or load the cached build of) the extension. Arch list follows TORCH_CUDA_ARCH_LIST,
    defaulting to the current device's compute capability."""
    from torch.utils.cpp_extension import load

    check(torch.cuda.is_available(), "CUDA backend requires an NVIDIA GPU (torch.cuda.is_available() is False)")
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    cuda_flags = ["-O3", "-lineinfo", "-std=c++17", "--expt-relaxed-constexpr"]
    if os.environ.get("KF_PTXAS_VERBOSE"):
        cuda_flags.append("-Xptxas=-v")  # register / smem / spill report per kernel
    return load(
        name="kernelforge_C",
        sources=sources(),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=cuda_flags,
        extra_include_paths=[str(CSRC)],
        verbose=verbose or bool(os.environ.get("KF_PTXAS_VERBOSE")),
    )


def _common(op: str, *ts, dtypes=None, grad: bool = False):
    """Shared validation: CUDA device, contiguity, dtype, identical dtype/device across tensors.
    ``grad=True`` is for ops with a custom backward; every other op refuses tensors that require grad."""
    named = {f"arg{i}": t for i, t in enumerate(ts) if t is not None}
    for name, t in named.items():
        check_gpu(t, name, "cuda")
        check_contiguous(t, name, "cuda")
        check_dtype(t, name, dtypes) if dtypes else check_dtype(t, name)
    check_same(named)
    if not grad:
        check_no_grad("cuda", op, *ts)


def _check_rows(op: str, x, **affine):
    """x is (..., N) with N >= 1; optional weight/bias must have shape (N,)."""
    check(x.dim() >= 1 and x.numel() > 0, f"{op}: expected a non-empty tensor with >= 1 dim, got {tuple(x.shape)}")
    for name, t in affine.items():
        if t is not None:
            check(tuple(t.shape) == (x.shape[-1],),
                  f"{op}: {name} must have shape ({x.shape[-1]},) (the last dim of x), got {tuple(t.shape)}")


def _wants_grad(*ts) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in ts)


# ---------------------------------------------------------------- matmul
MATMUL_VARIANTS = ("naive", "tiled", "tiled16", "regblock", "wmma", "wmma_pipe", "mma_pipe")


def _matmul_call(a, b, variant: str):
    e = ext()
    if variant == "tiled":
        return e.matmul_tiled(a, b, 32)
    if variant == "tiled16":
        return e.matmul_tiled(a, b, 16)
    return getattr(e, f"matmul_{variant}")(a, b)


class _MatmulFn(torch.autograd.Function):
    """C = A @ B whose backward uses the *same* hand-written kernel: dA = dC @ B^T, dB = A^T @ dC."""

    @staticmethod
    def forward(ctx, a, b, variant):
        ctx.save_for_backward(a, b)
        ctx.variant = variant
        return _matmul_call(a, b, variant)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        dc = dc.contiguous()
        da = db = None
        if ctx.needs_input_grad[0]:
            da = _matmul_call(dc, b.transpose(-1, -2).contiguous(), ctx.variant)
        if ctx.needs_input_grad[1]:
            db = _matmul_call(a.transpose(-1, -2).contiguous(), dc, ctx.variant)
        return da, db, None


def matmul(a, b, variant: str = "naive"):
    """(M,K)@(K,N) or batched (B,M,K)@(B,K,N). Differentiable (same variant used in backward)."""
    check(variant in MATMUL_VARIANTS, f"cuda matmul variant '{variant}' unknown; choose from {MATMUL_VARIANTS}")
    _common("matmul", a, b, grad=True)
    check(a.dim() in (2, 3) and b.dim() == a.dim(),
          f"matmul expects 2D or 3D (batched) inputs, got {a.dim()}D/{b.dim()}D")
    check(a.shape[-1] == b.shape[-2], f"matmul inner dims differ: {tuple(a.shape)} @ {tuple(b.shape)}")
    check(a.dim() == 2 or a.shape[0] == b.shape[0], f"matmul batch dims differ: {a.shape[0]} vs {b.shape[0]}")
    if variant in ("wmma", "wmma_pipe", "mma_pipe"):
        check(a.dtype in (torch.float16, torch.bfloat16),
              f"cuda matmul variant '{variant}' supports fp16/bf16 only (Tensor Core path), got {a.dtype}")
        if variant in ("wmma_pipe", "mma_pipe"):
            check_capability(a, 8, 0, f"{variant} matmul (cp.async)")
        else:
            check_capability(a, 7, 0, "wmma matmul")
            if a.dtype == torch.bfloat16:
                check_capability(a, 8, 0, "bf16 wmma matmul")
    if _wants_grad(a, b):
        return _MatmulFn.apply(a, b, variant)
    return _matmul_call(a, b, variant)


# ---------------------------------------------------------------- softmax / normalization
def softmax(x):
    """Last-dim softmax; one warp per row for N <= 1024, one block per row above (128-bit loads when aligned)."""
    _common("softmax", x)
    _check_rows("softmax", x)
    return ext().softmax(x)


def layer_norm(x, weight=None, bias=None, eps: float = 1e-5):
    _common("layer_norm", x, weight, bias)
    _check_rows("layer_norm", x, weight=weight, bias=bias)
    return ext().layer_norm(x, weight, bias, float(eps))


def add_layer_norm(x, residual, weight=None, bias=None, eps: float = 1e-5):
    """Returns (layer_norm(x + residual), x + residual); h is stored in the input dtype."""
    _common("add_layer_norm", x, residual, weight, bias)
    check(x.shape == residual.shape,
          f"add_layer_norm: residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
    _check_rows("add_layer_norm", x, weight=weight, bias=bias)
    return ext().add_layer_norm(x, residual, weight, bias, float(eps))


class _RMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        y, rstd = ext().rms_norm(x, weight, eps)
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        dx, dw = ext().rms_norm_backward(dy.contiguous(), x, weight, rstd)
        return dx, dw, None


def rms_norm(x, weight=None, eps: float = 1e-6):
    """RMSNorm over the last dim. Differentiable w.r.t. x and weight (custom CUDA backward)."""
    _common("rms_norm", x, weight, grad=True)
    _check_rows("rms_norm", x, weight=weight)
    if _wants_grad(x, weight):
        return _RMSNormFn.apply(x, weight, float(eps))
    return ext().rms_norm(x, weight, float(eps))[0]


def add_rms_norm(x, residual, weight=None, eps: float = 1e-6):
    """Returns (rms_norm(x + residual), x + residual); h is stored in the input dtype."""
    _common("add_rms_norm", x, residual, weight)
    check(x.shape == residual.shape,
          f"add_rms_norm: residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
    _check_rows("add_rms_norm", x, weight=weight)
    return ext().add_rms_norm(x, residual, weight, float(eps))


# ---------------------------------------------------------------- attention
ATTENTION_VARIANTS = ("tiled", "wmma")
ATTENTION_HEAD_DIMS = (32, 64, 128)


def attention(q, k, v, causal: bool = False, scale: float | None = None, variant: str = "tiled"):
    """Scaled dot-product attention on (B, H, N, D) q/k/v; tiled online-softmax forward (CUDA cores)."""
    check(variant in ATTENTION_VARIANTS,
          f"cuda attention variant '{variant}' unknown; choose from {ATTENTION_VARIANTS}")
    _common("attention", q, k, v)
    check(q.dim() == 4 and k.shape == q.shape and v.shape == q.shape,
          f"attention expects equal (B,H,N,D) q/k/v, got {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    check(q.shape[-1] in ATTENTION_HEAD_DIMS,
          f"attention: head dim {q.shape[-1]} unsupported (supported: {ATTENTION_HEAD_DIMS})")
    check(q.numel() > 0, "attention: empty tensors are not supported")
    check(q.shape[0] * q.shape[1] <= 65535, f"attention: B*H = {q.shape[0] * q.shape[1]} exceeds 65535")
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else float(scale)
    if variant == "wmma":
        check(q.dtype in (torch.float16, torch.bfloat16),
              f"cuda attention variant 'wmma' supports fp16/bf16 only (Tensor Core path), got {q.dtype}")
        check_capability(q, 7, 0, "wmma attention")
        if q.dtype == torch.bfloat16:
            check_capability(q, 8, 0, "bf16 wmma attention")
        return ext().attention_wmma(q, k, v, bool(causal), scale)
    return ext().attention(q, k, v, bool(causal), scale)


# ---------------------------------------------------------------- capability table
_FP = ("float32", "float16", "bfloat16")
OPS_INFO = {
    "matmul": {
        "variants": MATMUL_VARIANTS,
        "dtypes": _FP,
        "min_cc": (7, 0),
        "has_backward": True,
        "notes": "2D or batched 3D; fp32 accumulate in every variant. wmma: fp16/bf16 only (bf16 needs sm_80+, "
                 "fp32 rejected). wmma_pipe: same Tensor Core math with a 3-stage cp.async pipeline, fp16/bf16 only, "
                 "sm_80+. mma_pipe: ldmatrix + mma.sync PTX, swizzled smem, 2 blocks/SM, fp16/bf16, sm_80+. "
                 "Backward reuses the forward variant (dA = dC B^T, dB = A^T dC). tiled=32x32 tiles, "
                 "tiled16=16x16; regblock=128x128x8 block / 8x8 thread tile, float4 loads for aligned fp32.",
    },
    "softmax": {
        "variants": ("warp", "block"),
        "dtypes": _FP,
        "min_cc": (7, 0),
        "has_backward": False,
        "notes": "last dim; warp-per-row N<=1024 (auto), block-per-row above; 128-bit loads with the row held in "
                 "registers when N % (16/itemsize) == 0 and pointers are 16 B aligned, scalar kernels otherwise; "
                 "all -inf row -> NaN, +inf -> NaN (identical to ops.reference.softmax).",
    },
    "layer_norm": {
        "variants": ("default",),
        "dtypes": _FP,
        "min_cc": (7, 0),
        "has_backward": False,
        "notes": "corrected two-pass fp32 statistics; optional weight/bias of shape (N,). Vectorized (128-bit, row in "
                 "registers) when N % (16/itemsize) == 0 and all pointers are 16 B aligned, scalar kernel otherwise.",
    },
    "add_layer_norm": {
        "variants": ("default",),
        "dtypes": _FP,
        "min_cc": (7, 0),
        "has_backward": False,
        "notes": "returns (y, h=x+residual); h stored in the input dtype and normalized after rounding.",
    },
    "rms_norm": {
        "variants": ("default",),
        "dtypes": _FP,
        "min_cc": (7, 0),
        "has_backward": True,
        "notes": "grads for x and weight; dw reduced in fp32 via per-block partials + second kernel (no atomics).",
    },
    "add_rms_norm": {
        "variants": ("default",),
        "dtypes": _FP,
        "min_cc": (7, 0),
        "has_backward": False,
        "notes": "returns (y, h=x+residual); h stored in the input dtype and normalized after rounding.",
    },
    "attention": {
        "variants": ATTENTION_VARIANTS,
        "dtypes": _FP,
        "min_cc": (7, 0),
        "has_backward": False,
        "notes": "(B,H,N,D) with D in {32,64,128}, causal/non-causal, any N; forward only. 'tiled': online-softmax "
                 "on CUDA cores (narrow-scope version of the Dao et al. 2022 tiling), fp32 accumulators. 'wmma': "
                 "QK^T and PV on Tensor Cores, fp16/bf16 only (bf16 needs sm_80+, fp32 rejected). "
                 "Validated on sm_89 only.",
    },
}
