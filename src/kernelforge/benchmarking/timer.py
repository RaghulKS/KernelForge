"""CUDA-event timing with warmup, preallocated inputs, optional L2 flush, and robust statistics.

Usage: build all inputs first, wrap the op in a zero-arg closure, then ``time_fn(closure)``. The first call
(JIT compile / Triton autotune / lazy init) is timed separately with :func:`time_first_call` and never mixed
into the steady-state statistics.

Caveat: events bracket only the closure; for kernels shorter than ~20 us the number is dominated by launch
overhead and event resolution (~0.5 us), see the launch-overhead microbenchmark.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence

import numpy as np


def summarize(times_ms: Sequence[float]) -> dict:
    """median/mean/min/max/p95/std/cv over per-rep times (ms). std is the sample std (ddof=1)."""
    a = np.asarray(times_ms, dtype=np.float64)
    if a.size == 0:
        raise ValueError("no samples")
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return {"median_ms": float(np.median(a)), "mean_ms": mean, "min_ms": float(a.min()), "max_ms": float(a.max()),
            "p95_ms": float(np.percentile(a, 95)), "std_ms": std, "cv": std / mean if mean else math.nan,
            "reps": int(a.size)}


def _cuda_ok() -> bool:
    import torch

    return torch.cuda.is_available()


class L2Flusher:
    """Touches a buffer >= 2x the L2 size so each timed rep starts with a cold L2 (inputs come from DRAM)."""

    def __init__(self, l2_bytes: int | None = None, device=None):
        import torch

        from ..hardware import l2_bytes as _l2

        self.bytes = 2 * (l2_bytes or _l2())
        self.buf = torch.empty(self.bytes // 4, dtype=torch.float32, device=device or "cuda")

    def flush(self) -> None:
        self.buf.zero_()


def time_first_call(fn: Callable, cuda: bool | None = None):
    """(wall ms, result) of the very first invocation, synchronized -- includes compile/autotune/lazy init."""
    import torch

    cuda = _cuda_ok() if cuda is None else cuda
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3, out


def time_fn(fn: Callable, *, warmup: int = 5, reps: int | None = 20, flush: L2Flusher | None = None,
            cuda: bool | None = None, target_ms: float = 300.0, min_reps: int = 5, max_reps: int = 200) -> dict:
    """Steady-state timing. ``reps=None`` picks reps from one probe so the whole measurement takes ~target_ms
    (clamped to [min_reps, max_reps]). Returns summarize() stats plus warmup/flush metadata."""
    import torch

    cuda = _cuda_ok() if cuda is None else cuda
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()

    def one() -> float:
        if cuda:
            if flush is not None:
                flush.flush()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            return s.elapsed_time(e)
        t0 = time.perf_counter()
        fn()
        return (time.perf_counter() - t0) * 1e3

    if reps is None:
        probe = one()
        reps = int(min(max_reps, max(min_reps, target_ms / probe if probe > 0 else max_reps)))
    # Per-rep event pairs with a sync after each rep: keeps the flush kernel outside the timed window and
    # avoids queue build-up; costs ~10 us of host time per rep, not counted in the GPU interval.
    times = [one() for _ in range(reps)]
    out = summarize(times)
    out.update(warmup=warmup, flush_l2=flush is not None, flush_bytes=flush.bytes if flush is not None else 0)
    return out
