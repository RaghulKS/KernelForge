"""Native CUDA C++ backend: JIT-builds csrc/ into a PyTorch extension and wraps each op with
Python-side validation (device, dtype, contiguity, capability) before calling the kernel."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import torch

from .._validate import check, check_contiguous, check_dtype, check_gpu, check_no_grad, check_same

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


def _common(op: str, *ts, dtypes=None):
    named = {f"arg{i}": t for i, t in enumerate(ts) if t is not None}
    for name, t in named.items():
        check_gpu(t, name, "cuda")
        check_contiguous(t, name, "cuda")
        if dtypes:
            check_dtype(t, name, dtypes)
        else:
            check_dtype(t, name)
    check_same(named)
    check_no_grad("cuda", op, *ts)


# ---------------------------------------------------------------- matmul
MATMUL_VARIANTS = ("naive",)


def matmul(a, b, variant: str = "naive"):
    check(variant in MATMUL_VARIANTS, f"cuda matmul variant '{variant}' unknown; choose from {MATMUL_VARIANTS}")
    _common("matmul", a, b)
    return getattr(ext(), f"matmul_{variant}")(a, b)
