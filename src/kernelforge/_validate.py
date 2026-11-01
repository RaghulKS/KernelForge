"""Input validation shared by every backend.

Kernels in KernelForge make explicit layout assumptions (row-major contiguous, specific dtypes,
compute capability). Everything those kernels assume is checked here *before* launch so that
unsupported inputs fail with a clear error instead of producing garbage or silently falling back.
"""

from __future__ import annotations

import torch


class UnsupportedError(ValueError):
    """Raised when a backend cannot execute the requested configuration."""


FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise UnsupportedError(msg)


def check_dtype(t: torch.Tensor, name: str, dtypes=FLOAT_DTYPES) -> None:
    check(t.dtype in dtypes, f"{name}: dtype {t.dtype} not supported (supported: {list(dtypes)})")


def check_same(ts: dict[str, torch.Tensor | None]) -> None:
    ts = {k: v for k, v in ts.items() if v is not None}
    devs = {v.device for v in ts.values()}
    dts = {v.dtype for v in ts.values()}
    check(len(devs) == 1, f"tensors on different devices: { {k: str(v.device) for k, v in ts.items()} }")
    check(len(dts) == 1, f"tensors have different dtypes: { {k: str(v.dtype) for k, v in ts.items()} }")


def check_gpu(t: torch.Tensor, name: str, backend: str) -> None:
    check(t.is_cuda, f"{name}: backend '{backend}' requires a CUDA tensor, got device {t.device}")


def check_contiguous(t: torch.Tensor, name: str, backend: str) -> None:
    # Kernels index with row-major arithmetic; non-contiguous inputs are rejected, never silently copied.
    check(t.is_contiguous(), f"{name}: backend '{backend}' requires a contiguous tensor (call .contiguous())")


def check_capability(t: torch.Tensor, major: int, minor: int, what: str) -> None:
    cc = torch.cuda.get_device_capability(t.device)
    check(cc >= (major, minor), f"{what} requires compute capability >= {major}.{minor}, device is {cc}")


def check_no_grad(backend: str, op: str, *ts: torch.Tensor | None) -> None:
    """Forward-only kernels refuse to run on tensors that require grad (no silent wrong gradients)."""
    if torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in ts):
        raise UnsupportedError(
            f"{op}[{backend}] is forward-only (no custom backward). Use torch.no_grad() or the reference backend."
        )
