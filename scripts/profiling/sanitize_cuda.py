"""Exercise every native CUDA kernel once (small shapes, including odd / non-tile-divisible sizes) so that
`compute-sanitizer` can check them. Results are NOT validated here (tests/cuda does that); this script only
has to run to completion with no sanitizer errors.

    export PYTORCH_NO_CUDA_MEMORY_CACHING=1   # every tensor gets its own cudaMalloc -> OOB writes are caught
    for t in memcheck racecheck synccheck; do
      compute-sanitizer --tool $t --error-exitcode 1 python scripts/profiling/sanitize_cuda.py
    done
"""

from __future__ import annotations

import torch

import kernelforge as kf
from kernelforge.ops import cuda as C

DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def r(*shape, dtype=torch.float32):
    return torch.randn(*shape, device="cuda").to(dtype)


def matmuls():
    for variant in C.MATMUL_VARIANTS:
        for dtype in DTYPES:
            if "mma" in variant and dtype == torch.float32:  # Tensor Core variants are fp16/bf16 only
                continue
            # odd shapes hit the masked/scalar paths; 256x256x128 hits the aligned cp.async / float4 fast paths
            for b, m, n, k in [(None, 1, 1, 1), (None, 17, 33, 9), (None, 130, 131, 70), (2, 40, 64, 64),
                               (None, 256, 256, 128)]:
                lead = () if b is None else (b,)
                kf.matmul(r(*lead, m, k, dtype=dtype), r(*lead, k, n, dtype=dtype), backend="cuda", variant=variant)
    # backward path (same kernels, transposed operands)
    a, b = r(33, 17).requires_grad_(), r(17, 20).requires_grad_()
    kf.matmul(a, b, backend="cuda", variant="regblock").sum().backward()


def softmaxes():
    for dtype in DTYPES:
        for rows, n in [(1, 1), (5, 31), (3, 33), (4, 1000), (2, 1025), (2, 2049), (8, 1024), (2, 4096)]:  # last two: 128-bit path
            kf.softmax(r(rows, n, dtype=dtype), backend="cuda")
    x = r(3, 40)
    x[1] = float("-inf")
    kf.softmax(x, backend="cuda")


def norms():
    for dtype in DTYPES:
        for rows, n in [(1, 1), (3, 33), (4, 1025), (2, 3000), (8, 1024), (2, 4096)]:  # last two: 128-bit path
            x, res = r(rows, n, dtype=dtype), r(rows, n, dtype=dtype)
            w, b = r(n, dtype=dtype), r(n, dtype=dtype)
            kf.layer_norm(x, w, b, 1e-5, backend="cuda")
            kf.layer_norm(x, None, None, 1e-5, backend="cuda")
            kf.add_layer_norm(x, res, w, b, 1e-5, backend="cuda")
            kf.rms_norm(x, w, 1e-6, backend="cuda")
            kf.add_rms_norm(x, res, None, 1e-6, backend="cuda")
        # rms_norm backward: more rows than the capped grid on a tiny N forces multi-row blocks
        x = r(600, 33, dtype=dtype).requires_grad_()
        w = r(33, dtype=dtype).requires_grad_()
        kf.rms_norm(x, w, 1e-6, backend="cuda").backward(r(600, 33, dtype=dtype))
        x2 = r(7, 129, dtype=dtype).requires_grad_()
        kf.rms_norm(x2, None, 1e-6, backend="cuda").backward(r(7, 129, dtype=dtype))


def attentions():
    for variant in C.ATTENTION_VARIANTS:
        for dtype in DTYPES:
            if variant == "wmma" and dtype == torch.float32:
                continue
            for d in (32, 64, 128):
                for n in (1, 17, 130):
                    for causal in (False, True):
                        qkv = (r(1, 2, n, d, dtype=dtype) for _ in range(3))
                        kf.attention(*qkv, causal=causal, backend="cuda", variant=variant)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        softmaxes()
        attentions()
    matmuls()
    norms()
    torch.cuda.synchronize()
    print("sanitize_cuda: all kernels executed")


if __name__ == "__main__":
    main()
