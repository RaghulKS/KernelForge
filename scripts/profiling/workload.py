#!/usr/bin/env python
"""Transformer-block-like PyTorch workload with NVTX ranges, meant to run under Nsight Systems:

    nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true -o raw \
        python scripts/profiling/workload.py --backend torch

Backends: reference | torch (native PyTorch) | cuda | triton | auto. A backend that cannot run an op fails loudly;
nothing is substituted. This is a profiling target, not a latency benchmark.
"""
import argparse
import sys

import torch

from kernelforge.profiling.workload import Block


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        print("workload.py: no CUDA device", file=sys.stderr)
        return 2
    blk = Block(a.d_model, a.heads, int(a.d_model * 2.75) // 64 * 64, a.dtype)
    x = blk.inputs(a.batch, a.seq)
    with torch.no_grad():
        for _ in range(a.warmup):
            blk.forward(x, a.backend)
        torch.cuda.synchronize()
        for i in range(a.iters):
            torch.cuda.nvtx.range_push(f"iter{i}")
            blk.forward(x, a.backend)
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
