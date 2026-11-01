"""KernelForge: CUDA C++ and Triton GPU kernels with a unified, validated operator API.

Every public op takes ``backend=`` in {"reference", "cuda", "triton", "auto"}. The backend that
actually executed is observable via :func:`last_backend` -- there is no silent fallback: if the
requested backend cannot run the input, :class:`UnsupportedError` is raised.
"""

from __future__ import annotations

import importlib
import threading

from ._validate import UnsupportedError, check

__version__ = "0.1.0"
BACKENDS = ("reference", "cuda", "triton")
_tls = threading.local()


def last_backend() -> str | None:
    """Backend (and variant) used by the most recent op call on this thread, e.g. 'cuda:wmma'."""
    return getattr(_tls, "last", None)


def _module(backend: str):
    check(backend in BACKENDS, f"unknown backend '{backend}', expected one of {BACKENDS + ('auto',)}")
    name = {"reference": ".ops.reference", "cuda": ".ops.cuda", "triton": ".ops.triton"}[backend]
    return importlib.import_module(name, __name__)


def _auto(x) -> str:
    # Policy: CPU tensors -> reference; CUDA tensors -> triton if importable, else the native CUDA kernels.
    # Chosen from the measured results in docs/engineering-report.md (Triton is the stronger default
    # across matmul/attention; the CUDA backend is the hand-written study path).
    if not x.is_cuda:
        return "reference"
    try:
        import triton  # noqa: F401

        return "triton"
    except ImportError:
        return "cuda"


def _run(op: str, backend: str, first, *args, **kw):
    backend = _auto(first) if backend == "auto" else backend
    fn = getattr(_module(backend), op, None)
    check(fn is not None, f"op '{op}' is not implemented for backend '{backend}'")
    out = fn(first, *args, **kw)
    variant = kw.get("variant")
    _tls.last = f"{backend}:{variant}" if variant else backend
    return out


def _check_matmul(a, b):
    check(a.dim() in (2, 3) and b.dim() == a.dim(),
          f"matmul expects 2D or 3D (batched) inputs, got {a.dim()}D/{b.dim()}D")
    check(a.shape[-1] == b.shape[-2], f"matmul inner dims differ: {tuple(a.shape)} @ {tuple(b.shape)}")
    if a.dim() == 3:
        check(a.shape[0] == b.shape[0], f"matmul batch dims differ: {a.shape[0]} vs {b.shape[0]}")


def matmul(a, b, backend="auto", **kw):
    """C = A @ B for (M,K)@(K,N) or batched (B,M,K)@(B,K,N). CUDA backend: variant in
    {'naive','tiled','regblock','wmma'}; FP32 accumulation in every variant."""
    _check_matmul(a, b)
    return _run("matmul", backend, a, b, **kw)


def softmax(x, backend="auto", **kw):
    """Numerically stable softmax over the last dimension."""
    return _run("softmax", backend, x, **kw)


def layer_norm(x, weight=None, bias=None, eps=1e-5, backend="auto", **kw):
    """LayerNorm over the last dimension with optional affine weight/bias."""
    return _run("layer_norm", backend, x, weight, bias, eps, **kw)


def rms_norm(x, weight=None, eps=1e-6, backend="auto", **kw):
    """RMSNorm over the last dimension with optional weight. Has custom backward (cuda/triton)."""
    return _run("rms_norm", backend, x, weight, eps, **kw)


def add_layer_norm(x, residual, weight=None, bias=None, eps=1e-5, backend="auto", **kw):
    """Fused (x + residual) -> LayerNorm. Returns (normed, x + residual)."""
    check(x.shape == residual.shape, f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
    return _run("add_layer_norm", backend, x, residual, weight, bias, eps, **kw)


def add_rms_norm(x, residual, weight=None, eps=1e-6, backend="auto", **kw):
    """Fused (x + residual) -> RMSNorm. Returns (normed, x + residual)."""
    check(x.shape == residual.shape, f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")
    return _run("add_rms_norm", backend, x, residual, weight, eps, **kw)


def attention(q, k, v, causal=False, scale=None, backend="auto", **kw):
    """Scaled dot-product attention, q/k/v shaped (B, H, N, D). Forward-only for cuda/triton."""
    check(q.dim() == 4 and k.shape == q.shape and v.shape == q.shape,
          f"attention expects equal (B,H,N,D) q/k/v, got {tuple(q.shape)} {tuple(k.shape)} {tuple(v.shape)}")
    return _run("attention", backend, q, k, v, causal, scale, **kw)


__all__ = [
    "BACKENDS", "UnsupportedError", "last_backend", "matmul", "softmax", "layer_norm", "rms_norm",
    "add_layer_norm", "add_rms_norm", "attention",
]
