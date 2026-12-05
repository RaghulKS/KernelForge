"""Pre-norm Transformer block built from KernelForge ops vs. the same block in stock PyTorch.

    h   = x + W_o · attn(split_heads(RMSNorm(x) · W_qkv))
    out = h + W_2 · gelu(RMSNorm(h) · W_1)

Inference: every op runs through KernelForge (matmul, fused add+RMSNorm, attention).
Training: only ops with validated custom backward are used (matmul, rms_norm) -> an MLP sub-block;
attention is forward-only, so it is not part of the training demo.

    python examples/transformer_block.py --backend triton --dtype bf16 --tokens 4096
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

import kernelforge as kf


def make_params(d, ff, dtype, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = lambda *s: (torch.randn(*s, generator=g) / s[0] ** 0.5).to(device, dtype)
    return dict(wqkv=w(d, 3 * d), wo=w(d, d), w1=w(d, ff), w2=w(ff, d),
                n1=torch.ones(d, device=device, dtype=dtype), n2=torch.ones(d, device=device, dtype=dtype))


def block_torch(x, p, heads):
    b, n, d = x.shape
    qkv = F.rms_norm(x, (d,), p["n1"]) @ p["wqkv"]
    q, k, v = qkv.view(b, n, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, n, d)
    h = x + a @ p["wo"]
    return h + F.gelu(F.rms_norm(h, (d,), p["n2"]) @ p["w1"]) @ p["w2"]


def block_kf(x, p, heads, backend, mm_kw=None, attn_kw=None):
    mm = lambda a, w: kf.matmul(a.reshape(-1, a.shape[-1]).contiguous(), w, backend=backend, **(mm_kw or {}))
    b, n, d = x.shape
    qkv = mm(kf.rms_norm(x, p["n1"], backend=backend), p["wqkv"]).view(b, n, 3, heads, d // heads)
    q, k, v = (t.contiguous() for t in qkv.permute(2, 0, 3, 1, 4))
    a = kf.attention(q, k, v, causal=True, backend=backend, **(attn_kw or {})).transpose(1, 2).reshape(b, n, d)
    # fused: h = x + attn_out ; y = RMSNorm(h)  (one kernel instead of add + norm)
    y, h = kf.add_rms_norm(mm(a, p["wo"]).view(b, n, d), x, p["n2"], backend=backend)
    return h + mm(F.gelu(mm(y, p["w1"])), p["w2"]).view(b, n, d)


def mlp_train_step(x, p, backend):
    """Forward + backward through custom matmul and rms_norm kernels; returns grads."""
    d = x.shape[-1]
    w1, w2, n2 = (p[k].detach().requires_grad_() for k in ("w1", "w2", "n2"))
    x2 = x.reshape(-1, d)
    if backend == "torch":
        out = F.gelu(F.rms_norm(x2, (d,), n2) @ w1) @ w2
    else:
        out = kf.matmul(F.gelu(kf.matmul(kf.rms_norm(x2, n2, backend=backend), w1, backend=backend)), w2,
                        backend=backend)
    out.float().square().mean().backward()
    return w1.grad, w2.grad, n2.grad


def bench(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="triton", choices=["cuda", "triton"])
    ap.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--d", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    args = ap.parse_args()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    torch.backends.cuda.matmul.allow_tf32 = False
    p = make_params(args.d, 4 * args.d, dtype, "cuda")
    x = torch.randn(1, args.tokens, args.d, device="cuda", dtype=dtype)
    # cuda backend: best measured variant per dtype -- mma_pipe (cp.async + mma.sync, sm_80+) for fp16/bf16,
    # regblock (register-blocked FFMA) for fp32
    tc = "mma_pipe" if torch.cuda.get_device_capability() >= (8, 0) else "wmma"
    mm_kw = ({"variant": tc if dtype != torch.float32 else "regblock"} if args.backend == "cuda" else {})
    attn_kw = {"variant": "wmma"} if args.backend == "cuda" and dtype != torch.float32 else {}
    with torch.no_grad():
        ref, out = block_torch(x, p, args.heads), block_kf(x, p, args.heads, args.backend, mm_kw, attn_kw)
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        t_ref = bench(lambda: block_torch(x, p, args.heads))
        t_kf = bench(lambda: block_kf(x, p, args.heads, args.backend, mm_kw, attn_kw))
    g_ref, g_kf = mlp_train_step(x, p, "torch"), mlp_train_step(x, p, args.backend)
    gerr = max(((a.float() - b.float()).norm() / b.float().norm()).item() for a, b in zip(g_kf, g_ref, strict=True))
    print(f"inference block  torch {t_ref:.3f} ms | kernelforge[{args.backend}] {t_kf:.3f} ms | rel-L2 err {err:.2e}")
    print(f"MLP train grads  max rel-L2 err vs torch autograd: {gerr:.2e}")


if __name__ == "__main__":
    main()
