"""Triton softmax over the last dimension (fp32 math, input dtype out).

Rows with N <= SINGLE_BLOCK_MAX are handled by one program with BLOCK = next_power_of_2(N) held in registers
(max, exp, sum, divide: one HBM read, one write). Wider rows use a looped online softmax (running max and
rescaled running sum, then a second pass that writes), so register use stays bounded.

Non-finite semantics match ``ops.reference.softmax`` exactly: a non-finite row max is replaced by 0, so an
all -inf row gives 0/0 = NaN, and a +inf element gives NaN at that element and 0 for the finite ones.
"""

import torch
import triton.language as tl

import triton

from ..._validate import check
from ._common import validate

SINGLE_BLOCK_MAX = 16384
LOOP_BLOCK = 4096
INF = tl.constexpr(float("inf"))  # jit code may only read constexpr globals


@triton.jit
def _softmax_single(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=-INF).to(tl.float32)
    m = tl.max(x, axis=0)
    m = tl.where(tl.abs(m) < INF, m, 0.0)  # reference: non-finite row max -> 0
    e = tl.exp(x - m)
    y = e / tl.sum(e, axis=0)
    tl.store(y_ptr + row * N + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_looped(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = row * N
    offs = tl.arange(0, BLOCK)
    m = -INF
    s = 0.0
    for start in range(0, N, BLOCK):  # pass 1: online max / sum
        o = start + offs
        x = tl.load(x_ptr + base + o, mask=o < N, other=-INF).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        m_safe = tl.where(tl.abs(m_new) < INF, m_new, 0.0)
        s = s * tl.exp(m - m_safe) + tl.sum(tl.exp(x - m_safe), axis=0)  # exp(-inf - finite) = 0, never NaN
        m = m_new
    m_use = tl.where(tl.abs(m) < INF, m, 0.0)
    s_use = tl.where(m == INF, INF, s)  # +inf in the row: the reference sum is inf (s is garbage here)
    for start in range(0, N, BLOCK):  # pass 2: normalize and write
        o = start + offs
        mask = o < N
        x = tl.load(x_ptr + base + o, mask=mask, other=-INF).to(tl.float32)
        y = tl.exp(x - m_use) / s_use
        tl.store(y_ptr + base + o, y.to(y_ptr.dtype.element_ty), mask=mask)


def softmax(x: torch.Tensor, *, single_block_max: int = SINGLE_BLOCK_MAX) -> torch.Tensor:
    validate("softmax", forward_only=True, x=x)
    check(x.dim() >= 1, "softmax needs at least 1 dimension")
    n = x.shape[-1]
    y = torch.empty_like(x)
    if x.numel() == 0:
        return y
    rows = x.numel() // n
    block = max(triton.next_power_of_2(n), 16)
    with torch.cuda.device(x.device):
        if n <= single_block_max:
            _softmax_single[(rows,)](x, y, n, BLOCK=block, num_warps=min(max(block // 256, 1), 8))
        else:
            _softmax_looped[(rows,)](x, y, n, BLOCK=LOOP_BLOCK, num_warps=8)
    return y
