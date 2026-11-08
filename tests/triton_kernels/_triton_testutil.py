"""Helpers shared by the Triton tests (imported by file name: tests/triton_kernels has no __init__.py)."""

import pytest
import torch

from kernelforge.ops import reference as R

DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def rand(*shape, dtype=torch.float32, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


def ref(op, *args, **kw):
    """Reference on CPU in float64 (validation.py's 'upcast' contract), from the same low-precision inputs."""
    cpu = [a.detach().cpu() if isinstance(a, torch.Tensor) else a for a in args]
    return getattr(R, op)(*cpu, upcast=True, **kw)


def call_or_skip_resources(fn, *args, **kw):
    """A fixed config can legitimately not fit in shared memory for fp32; report that as a skip."""
    from kernelforge import UnsupportedError

    try:
        return fn(*args, **kw)
    except UnsupportedError as e:
        if "shared memory" in str(e):
            pytest.skip(str(e)[:120])
        raise
