"""Validation shared by every wrapper in the Triton backend (the kernels themselves assume all of this)."""

import torch

from ..._validate import check, check_contiguous, check_dtype, check_gpu, check_no_grad, check_same

BACKEND = "triton"


def validate(op: str, forward_only: bool = False, **tensors) -> None:
    """GPU tensor, contiguous, supported dtype, same device and dtype across all non-None args."""
    ts = {k: v for k, v in tensors.items() if v is not None}
    for name, t in ts.items():
        check(isinstance(t, torch.Tensor), f"{name}: expected a torch.Tensor, got {type(t).__name__}")
        check_gpu(t, name, BACKEND)
        check_contiguous(t, name, BACKEND)
        check_dtype(t, name)
    check_same(ts)
    if forward_only:
        check_no_grad(BACKEND, op, *ts.values())


def check_affine(x: torch.Tensor, weight, bias=None) -> None:
    """weight/bias are 1-D tensors whose length equals the normalized (last) dimension."""
    check(x.dim() >= 1, "input must have at least 1 dimension")
    for name, t in (("weight", weight), ("bias", bias)):
        if t is not None:
            check(t.shape == (x.shape[-1],), f"{name} shape {tuple(t.shape)} != (last dim,) = ({x.shape[-1]},)")
