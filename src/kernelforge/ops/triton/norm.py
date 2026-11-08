"""Triton LayerNorm / RMSNorm (+ fused residual add) over the last dimension.

One program per row. ``_norm_single`` keeps the whole row (BLOCK = next_power_of_2(N) <= SINGLE_BLOCK_MAX)
in registers; ``_norm_looped`` handles wider rows with chunked passes (sum -> centered sums -> normalize).
LayerNorm uses a corrected two-pass algorithm in fp32: mean = E[x]; d = x - mean; xhat = (d - E[d]) * rstd;
var = (E[d^2] - E[d]^2) -- the correction term makes constant rows exact (var = 0, output = bias) instead of
amplifying the mean's rounding error by 1/sqrt(eps).

Fused add variants compute h = x + residual rounded to the *input dtype* (stored, returned) and normalize the
rounded h, exactly like ``ops.reference.add_*``. weight/bias == None are compile-time flags (no loads).
Only rms_norm has a backward (autograd.Function): dx per row from the saved fp32 rstd, dw from per-program fp32
partial sums reduced afterwards (deterministic, no atomics).
"""

import torch
import triton.language as tl

import triton

from ..._validate import check
from ._common import check_affine, validate

SINGLE_BLOCK_MAX = 8192  # rows up to this many elements live in registers (forward and backward)
LOOP_BLOCK = 2048


@triton.jit
def _load_h(x_ptr, r_ptr, base, o, mask, HAS_RES: tl.constexpr):
    """Row chunk in the input dtype; with a residual it is h = x + r rounded to that dtype."""
    x = tl.load(x_ptr + base + o, mask=mask, other=0.0)
    if HAS_RES:
        r = tl.load(r_ptr + base + o, mask=mask, other=0.0)
        x = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
    return x


@triton.jit
def _affine(y, w_ptr, b_ptr, o, mask, HAS_W: tl.constexpr, HAS_B: tl.constexpr):
    if HAS_W:
        y = y * tl.load(w_ptr + o, mask=mask, other=0.0).to(tl.float32)
    if HAS_B:
        y = y + tl.load(b_ptr + o, mask=mask, other=0.0).to(tl.float32)
    return y


@triton.jit
def _norm_single(x_ptr, r_ptr, w_ptr, b_ptr, y_ptr, h_ptr, rstd_ptr, N, eps, BLOCK: tl.constexpr,
                 IS_RMS: tl.constexpr, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, HAS_B: tl.constexpr,
                 SAVE_RSTD: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * N
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    h = _load_h(x_ptr, r_ptr, base, offs, mask, HAS_RES)
    if HAS_RES:
        tl.store(h_ptr + base + offs, h, mask=mask)
    x = h.to(tl.float32)
    if IS_RMS:
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        xhat = x * rstd
    else:
        mean = tl.sum(x, axis=0) / N
        d = tl.where(mask, x - mean, 0.0)
        s1 = tl.sum(d, axis=0)
        s2 = tl.sum(d * d, axis=0)
        rstd = tl.rsqrt(tl.maximum((s2 - s1 * s1 / N) / N, 0.0) + eps)
        xhat = (d - s1 / N) * rstd
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    y = _affine(xhat, w_ptr, b_ptr, offs, mask, HAS_W, HAS_B)
    tl.store(y_ptr + base + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _norm_looped(x_ptr, r_ptr, w_ptr, b_ptr, y_ptr, h_ptr, rstd_ptr, N, eps, BLOCK: tl.constexpr,
                 IS_RMS: tl.constexpr, HAS_RES: tl.constexpr, HAS_W: tl.constexpr, HAS_B: tl.constexpr,
                 SAVE_RSTD: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * N
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, N, BLOCK):  # pass 1: sum (or sum of squares), write h
        o = start + offs
        mask = o < N
        h = _load_h(x_ptr, r_ptr, base, o, mask, HAS_RES)
        if HAS_RES:
            tl.store(h_ptr + base + o, h, mask=mask)
        x = h.to(tl.float32)
        if IS_RMS:
            acc += x * x
        else:
            acc += x
    total = tl.sum(acc, axis=0)
    if IS_RMS:
        mean = 0.0
        corr = 0.0
        rstd = tl.rsqrt(total / N + eps)
    else:
        mean = total / N
        a1 = tl.zeros([BLOCK], dtype=tl.float32)
        a2 = tl.zeros([BLOCK], dtype=tl.float32)
        for start in range(0, N, BLOCK):  # pass 2: centered sums (h is recomputed, not re-read: no store->load hazard)
            o = start + offs
            mask = o < N
            x = _load_h(x_ptr, r_ptr, base, o, mask, HAS_RES).to(tl.float32)
            d = tl.where(mask, x - mean, 0.0)
            a1 += d
            a2 += d * d
        s1 = tl.sum(a1, axis=0)
        s2 = tl.sum(a2, axis=0)
        rstd = tl.rsqrt(tl.maximum((s2 - s1 * s1 / N) / N, 0.0) + eps)
        corr = s1 / N  # kept separate from `mean`: mean + corr would be rounded to the fp32 grid of |mean|
    if SAVE_RSTD:
        tl.store(rstd_ptr + row, rstd)
    for start in range(0, N, BLOCK):  # pass 3: normalize
        o = start + offs
        mask = o < N
        x = _load_h(x_ptr, r_ptr, base, o, mask, HAS_RES).to(tl.float32)
        y = _affine(((x - mean) - corr) * rstd, w_ptr, b_ptr, o, mask, HAS_W, HAS_B)
        tl.store(y_ptr + base + o, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rms_bwd(x_ptr, w_ptr, dy_ptr, rstd_ptr, dx_ptr, dwp_ptr, rows, N, BLOCK: tl.constexpr, HAS_W: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    if HAS_W:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros([BLOCK], dtype=tl.float32)
    for row in range(pid, rows, tl.num_programs(0)):  # persistent: each program owns a strided set of rows
        base = row.to(tl.int64) * N
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        xhat = x * rstd
        wdy = dy
        if HAS_W:
            wdy = dy * w
        c = tl.sum(xhat * wdy, axis=0) / N
        tl.store(dx_ptr + base + offs, ((wdy - xhat * c) * rstd).to(dx_ptr.dtype.element_ty), mask=mask)
        if HAS_W:
            dw += dy * xhat
    if HAS_W:
        tl.store(dwp_ptr + pid.to(tl.int64) * N + offs, dw, mask=mask)


# ---------------------------------------------------------------- host side
def _forward(x, residual, weight, bias, eps, *, is_rms, save_rstd=False):
    n = x.shape[-1]
    y = torch.empty_like(x)
    h = torch.empty_like(x) if residual is not None else None
    rows = x.numel() // n if n else 0
    rstd = torch.empty(rows, device=x.device, dtype=torch.float32) if save_rstd else None
    if x.numel() > 0:
        single = n <= SINGLE_BLOCK_MAX
        block = max(triton.next_power_of_2(n), 16) if single else LOOP_BLOCK
        kern = _norm_single if single else _norm_looped
        with torch.cuda.device(x.device):
            kern[(rows,)](x, residual, weight, bias, y, h, rstd, n, float(eps), BLOCK=block, IS_RMS=is_rms,
                          HAS_RES=residual is not None, HAS_W=weight is not None, HAS_B=bias is not None,
                          SAVE_RSTD=save_rstd, num_warps=min(max(block // 256, 1), 8))
    return y, h, rstd


def _prep(op, x, residual, weight, bias, forward_only=True):
    validate(op, forward_only=forward_only, x=x, residual=residual, weight=weight, bias=bias)
    check_affine(x, weight, bias)
    if residual is not None:
        check(residual.shape == x.shape, f"residual shape {tuple(residual.shape)} != x shape {tuple(x.shape)}")


def layer_norm(x, weight=None, bias=None, eps=1e-5):
    _prep("layer_norm", x, None, weight, bias)
    return _forward(x, None, weight, bias, eps, is_rms=False)[0]


def add_layer_norm(x, residual, weight=None, bias=None, eps=1e-5):
    _prep("add_layer_norm", x, residual, weight, bias)
    y, h, _ = _forward(x, residual, weight, bias, eps, is_rms=False)
    return y, h


def add_rms_norm(x, residual, weight=None, eps=1e-6):
    _prep("add_rms_norm", x, residual, weight, None)
    y, h, _ = _forward(x, residual, weight, None, eps, is_rms=True)
    return y, h


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        y, _, rstd = _forward(x, None, weight, None, eps, is_rms=True, save_rstd=True)
        ctx.save_for_backward(x, weight, rstd)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rstd = ctx.saved_tensors
        dy = dy.contiguous()
        n = x.shape[-1]
        rows = x.numel() // n
        dx = torch.empty_like(x)
        dev = x.device
        grid = min(rows, 4 * torch.cuda.get_device_properties(dev).multi_processor_count)
        dwp = torch.empty((grid, n), device=dev, dtype=torch.float32) if weight is not None else None
        block = max(triton.next_power_of_2(n), 16)
        with torch.cuda.device(dev):
            _rms_bwd[(grid,)](x, weight, dy, rstd, dx, dwp, rows, n, BLOCK=block, HAS_W=weight is not None,
                              num_warps=min(max(block // 256, 1), 8))
        dw = dwp.sum(0).to(weight.dtype) if weight is not None else None  # fp32 partials -> one reduction
        return dx if ctx.needs_input_grad[0] else None, dw if ctx.needs_input_grad[1] else None, None


def rms_norm(x, weight=None, eps=1e-6):
    _prep("rms_norm", x, None, weight, None, forward_only=False)
    wants_grad = torch.is_grad_enabled() and (x.requires_grad or (weight is not None and weight.requires_grad))
    if not wants_grad:
        return _forward(x, None, weight, None, eps, is_rms=True)[0]
    check(x.shape[-1] <= SINGLE_BLOCK_MAX and x.numel() > 0,
          f"rms_norm backward supports 0 < N <= {SINGLE_BLOCK_MAX} (single-block kernel), got N={x.shape[-1]}")
    return _RMSNorm.apply(x, weight, eps)

