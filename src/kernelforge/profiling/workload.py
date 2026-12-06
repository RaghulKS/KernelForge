"""A transformer-block-like workload built from KernelForge ops, with NVTX + record_function regions.

pre-norm block:  rms_norm -> QKV matmul -> causal attention -> out-proj matmul -> add_rms_norm
                 -> MLP up matmul -> GELU (plain torch) -> MLP down matmul -> residual add.
Backends: "reference" (unfused PyTorch reference ops), "torch" (native F.rms_norm / SDPA / cuBLAS),
"cuda", "triton", "auto" (public kernelforge API). A backend that cannot run an op raises; callers record the
failure -- nothing is substituted. Profiling runs are not latency benchmarks.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass


def _torch():
    import torch

    return torch


@contextlib.contextmanager
def region(name: str):
    """NVTX range (visible in Nsight Systems) + torch.profiler record_function (visible in the chrome trace)."""
    torch = _torch()
    from torch.profiler import record_function

    torch.cuda.nvtx.range_push(name)
    try:
        with record_function(name):
            yield
    finally:
        torch.cuda.nvtx.range_pop()


@dataclass
class Block:
    d_model: int = 1024
    n_heads: int = 16
    d_ff: int = 2816
    dtype: str = "fp16"
    device: str = "cuda"

    def __post_init__(self):
        torch = _torch()
        dt = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[self.dtype]
        g = torch.Generator(device="cpu").manual_seed(0)

        def w(*shape, scale=0.02):
            return (torch.randn(*shape, generator=g) * scale).to(device=self.device, dtype=dt)

        d = self.d_model
        self.dt = dt
        self.wqkv, self.wo, self.w1, self.w2 = w(d, 3 * d), w(d, d), w(d, self.d_ff), w(self.d_ff, d)
        self.g1 = torch.ones(d, device=self.device, dtype=dt)
        self.g2 = torch.ones(d, device=self.device, dtype=dt)

    def inputs(self, batch: int, seq: int):
        torch = _torch()
        g = torch.Generator(device="cpu").manual_seed(1)
        return torch.randn(batch, seq, self.d_model, generator=g).to(device=self.device, dtype=self.dt)

    def forward(self, x, backend: str):
        """Returns the block output; raises on the first op the backend cannot run (message names the op)."""
        import torch
        import torch.nn.functional as Fn

        import kernelforge as kf

        b, n, d = x.shape
        h, dh = self.n_heads, d // self.n_heads
        native = backend == "torch"
        be = "reference" if backend == "reference" else backend

        # cuda: profile the fastest measured variants (as in examples/transformer_block.py), not the naive defaults
        mm_kw, at_kw = {}, {}
        if be == "cuda":
            low = x.dtype != torch.float32
            tc = "mma_pipe" if torch.cuda.get_device_capability(x.device) >= (8, 0) else "wmma"
            mm_kw = {"variant": tc if low else "regblock"}
            at_kw = {"variant": "wmma"} if low else {}

        def mm(a, w, tag):
            with region(f"kf:matmul[{tag}]"):
                return a @ w if native else kf.matmul(a, w, backend=be, **mm_kw)

        x2 = x.reshape(b * n, d)
        with region("kf:rms_norm"):
            n1 = Fn.rms_norm(x2, (d,), self.g1, 1e-6) if native else kf.rms_norm(x2, self.g1, 1e-6, backend=be)
        qkv = mm(n1, self.wqkv, "qkv")
        q, k, v = (t.reshape(b, n, h, dh).transpose(1, 2).contiguous() for t in qkv.chunk(3, dim=-1))
        with region("kf:attention"):
            o = (Fn.scaled_dot_product_attention(q, k, v, is_causal=True) if native
                 else kf.attention(q, k, v, True, None, backend=be, **at_kw))
        o = o.transpose(1, 2).reshape(b * n, d)
        attn = mm(o, self.wo, "out_proj")
        with region("kf:add_rms_norm"):
            if native:
                res = attn + x2
                n2 = Fn.rms_norm(res, (d,), self.g2, 1e-6)
            else:
                n2, res = kf.add_rms_norm(attn, x2, self.g2, 1e-6, backend=be)
        up = mm(n2, self.w1, "mlp_up")
        with region("torch:gelu"):
            act = Fn.gelu(up)
        down = mm(act, self.w2, "mlp_down")
        with region("torch:residual_add"):
            out = res + down
        return out.reshape(b, n, d)
