"""Run one KernelForge operator a few times: the target process for Nsight Compute / Nsight Systems / torch profiler.

    python -m kernelforge.profiling.op_target --op matmul --backend cuda --variant naive --shape 1024 --dtype fp32
Inputs are built before an optional cudaProfilerStart range; the op is called through the public API only.
"""

from __future__ import annotations

import argparse

DEFAULT_SHAPE = {"matmul": "1024", "attention": "1x8x1024x64"}


def make_call(op: str, backend: str, shape: str, dtype: str, variant: str | None = None):
    """Returns a zero-arg closure over preallocated inputs. shape: N (matmul NxNxN) | MxNxK | RxH (norms) | BxHxNxD."""
    import torch

    import kernelforge as kf

    dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
    dims = [int(v) for v in (shape or DEFAULT_SHAPE.get(op, "4096x4096")).lower().split("x")]
    rnd = lambda *s: torch.randn(*s, device="cuda", dtype=torch.float32).to(dt)  # noqa: E731
    kw = {"variant": variant} if variant else {}
    if op == "matmul":
        m, n, k = dims * 3 if len(dims) == 1 else dims
        a, b = rnd(m, k), rnd(k, n)
        return lambda: kf.matmul(a, b, backend=backend, **kw)
    if op == "attention":
        q, k_, v = (rnd(*dims) for _ in range(3))
        return lambda: kf.attention(q, k_, v, True, None, backend=backend, **kw)
    x = rnd(*dims)
    w = rnd(dims[-1])
    if op == "softmax":
        return lambda: kf.softmax(x, backend=backend, **kw)
    if op == "rms_norm":
        return lambda: kf.rms_norm(x, w, 1e-6, backend=backend, **kw)
    if op == "layer_norm":
        return lambda: kf.layer_norm(x, w, rnd(dims[-1]), 1e-5, backend=backend, **kw)
    r = rnd(*dims)
    if op == "add_rms_norm":
        return lambda: kf.add_rms_norm(x, r, w, 1e-6, backend=backend, **kw)
    if op == "add_layer_norm":
        return lambda: kf.add_layer_norm(x, r, w, rnd(dims[-1]), 1e-5, backend=backend, **kw)
    raise SystemExit(f"unknown operator {op}")


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--op", required=True)
    ap.add_argument("--backend", default="cuda")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--shape", default=None)
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args(argv)
    fn = make_call(a.op, a.backend, a.shape, a.dtype, a.variant)
    with torch.no_grad():
        for _ in range(a.warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(f"{a.op}:{a.backend}")
        for _ in range(a.iters):
            fn()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
