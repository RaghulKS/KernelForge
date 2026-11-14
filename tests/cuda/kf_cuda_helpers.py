"""Shared helpers for the native CUDA tests."""

from __future__ import annotations

import torch

DTYPES = [torch.float32, torch.float16, torch.bfloat16]
DTYPE_IDS = ["fp32", "fp16", "bf16"]


def cpu_ref(fn, *args, **kw):
    """ops.reference.<op>(..., upcast=True) evaluated on the CPU in float64 (more accurate than a GPU fp32
    reference). Tensor args are moved to the CPU; non-tensors pass through."""
    moved = [a.detach().cpu() if torch.is_tensor(a) else a for a in args]
    return fn(*moved, upcast=True, **kw)


def rand(*shape, dtype=torch.float32, scale=1.0, offset=0.0):
    return (torch.randn(*shape, device="cuda") * scale + offset).to(dtype)
