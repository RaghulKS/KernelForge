"""Mathematically explicit PyTorch reference implementations.

These are the ground truth for validation. They are written as the textbook math (not via fused
PyTorch kernels) and run in the input dtype unless `upcast=True`, in which case they compute in
float64 (CPU) / float32 (GPU) and cast back. Validation uses the upcast versions.
"""

from __future__ import annotations

import math

import torch


def _up(t: torch.Tensor | None, upcast: bool):
    if t is None or not upcast:
        return t
    return t.double() if t.device.type == "cpu" else t.float()


def matmul(a, b, upcast=False):
    out_dtype = a.dtype
    return torch.matmul(_up(a, upcast), _up(b, upcast)).to(out_dtype)


def softmax(x, upcast=False):
    dt = x.dtype
    x = _up(x, upcast)
    m = x.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))  # all -inf row -> avoid inf-inf
    e = torch.exp(x - m)
    return (e / e.sum(dim=-1, keepdim=True)).to(dt)


def layer_norm(x, weight=None, bias=None, eps=1e-5, upcast=False):
    dt = x.dtype
    x, weight, bias = _up(x, upcast), _up(weight, upcast), _up(bias, upcast)
    mean = x.mean(dim=-1, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)  # biased variance (matches nn.LayerNorm)
    y = (x - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight
    if bias is not None:
        y = y + bias
    return y.to(dt)


def rms_norm(x, weight=None, eps=1e-6, upcast=False):
    dt = x.dtype
    x, weight = _up(x, upcast), _up(weight, upcast)
    y = x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight
    return y.to(dt)


def add_layer_norm(x, residual, weight=None, bias=None, eps=1e-5, upcast=False):
    """Returns (layer_norm(x + residual), x + residual) -- the pre-norm Transformer pattern."""
    h = x + residual  # summed in input dtype, as an unfused model would store it
    return layer_norm(h, weight, bias, eps, upcast), h


def add_rms_norm(x, residual, weight=None, eps=1e-6, upcast=False):
    h = x + residual
    return rms_norm(h, weight, eps, upcast), h


def attention(q, k, v, causal=False, scale=None, upcast=False):
    """q, k, v: (B, H, N, D). Explicit QK^T -> scale -> mask -> stable softmax -> PV."""
    dt = q.dtype
    q, k, v = _up(q, upcast), _up(k, upcast), _up(v, upcast)
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    s = torch.matmul(q, k.transpose(-1, -2)) * scale
    if causal:
        n_q, n_k = s.shape[-2], s.shape[-1]
        # bottom-right aligned causal mask (query i attends keys <= i + n_k - n_q); equal lengths -> lower-tri
        mask = torch.ones(n_q, n_k, dtype=torch.bool, device=s.device).tril(diagonal=n_k - n_q)
        s = s.masked_fill(~mask, float("-inf"))
    p = softmax(s)
    return torch.matmul(p, v).to(dt)


def attention_chunked(q, k, v, causal=False, scale=None, upcast=False, chunk=1024):
    """Same math as `attention`, evaluated one query block at a time so the N x N score matrix is never
    materialized (exact per-row softmax; used to validate long sequences). Requires equal q/k lengths."""
    dt = q.dtype
    q, k, v = _up(q, upcast), _up(k, upcast), _up(v, upcast)
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    n = q.shape[-2]
    out = torch.empty_like(q)
    for i0 in range(0, n, chunk):
        s = torch.matmul(q[..., i0:i0 + chunk, :], k.transpose(-1, -2)) * scale
        if causal:
            mask = torch.ones(s.shape[-2], n, dtype=torch.bool, device=s.device).tril(diagonal=i0)
            s = s.masked_fill(~mask, float("-inf"))
        out[..., i0:i0 + chunk, :] = torch.matmul(softmax(s), v)
    return out.to(dt)
