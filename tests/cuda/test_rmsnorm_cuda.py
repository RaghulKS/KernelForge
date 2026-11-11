import pytest
import torch
from kf_cuda_helpers import DTYPE_IDS, DTYPES, cpu_ref, rand

import kernelforge as kf
from kernelforge.ops import cuda as C
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda

# (rows, N): single element, odd, non-multiple-of-4, non-multiple-of-32, 1024-boundary, large reductions.
ROWS_N = [(1, 1), (1, 2), (3, 7), (4, 33), (5, 127), (5, 1000), (3, 1025), (2, 4096), (2, 8192), (2, 16384),
          (3, 12345), (67, 96)]


# ---------------------------------------------------------------- rms_norm / add_rms_norm
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("rn", ROWS_N)
@pytest.mark.parametrize("has_w", [True, False])
def test_rms_norm(dtype, rn, has_w):
    rows, n = rn
    x = rand(rows, n, dtype=dtype, scale=2.0, offset=0.3)
    w = rand(n, dtype=dtype, scale=0.5, offset=1.0) if has_w else None
    out = kf.rms_norm(x, w, 1e-6, backend="cuda")
    assert kf.last_backend() == "cuda" and out.dtype == dtype and out.shape == x.shape
    assert_close(out, cpu_ref(R.rms_norm, x, w, 1e-6), "rms_norm", "cuda")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [1, 5, 4096])
def test_rms_norm_zero_and_constant_rows(dtype, n):
    x = torch.zeros(3, n, device="cuda").to(dtype)
    x[1] = 100.0
    x[2] = rand(n, dtype=dtype)
    w = rand(n, dtype=dtype, offset=1.0)
    assert_close(kf.rms_norm(x, w, 1e-6, backend="cuda"), cpu_ref(R.rms_norm, x, w, 1e-6), "rms_norm", "cuda")


def test_rms_norm_rstd_output():
    x = rand(6, 333, scale=2.0)
    _, rstd = C.ext().rms_norm(x, None, 1e-6)
    ref = torch.rsqrt((x.double().cpu() ** 2).mean(-1) + 1e-6)
    assert rstd.dtype == torch.float32 and rstd.shape == (6,)
    assert_close(rstd, ref.float(), "rms_norm", "cuda:rstd")
    _, rstd3 = C.ext().rms_norm(rand(2, 3, 17), None, 1e-6)
    assert rstd3.shape == (2, 3)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("rn", [(1, 1), (3, 7), (4, 129), (5, 1000), (2, 4096), (2, 16384), (3, 12345)])
@pytest.mark.parametrize("has_w", [True, False])
def test_add_rms_norm(dtype, rn, has_w):
    rows, n = rn
    x, res = rand(rows, n, dtype=dtype, scale=2.0), rand(rows, n, dtype=dtype, scale=1.5, offset=0.3)
    w = rand(n, dtype=dtype, scale=0.5, offset=1.0) if has_w else None
    y, h = kf.add_rms_norm(x, res, w, 1e-6, backend="cuda")
    assert kf.last_backend() == "cuda" and y.dtype == dtype and h.dtype == dtype
    assert torch.equal(h, x + res)
    ry, rh = R.add_rms_norm(x.cpu(), res.cpu(), None if w is None else w.cpu(), 1e-6, upcast=True)
    assert torch.equal(h.cpu(), rh)
    assert_close(y, ry, "add_rms_norm", "cuda")


# ---------------------------------------------------------------- rms_norm backward
def _ref_grads(x, w, dy, eps):
    x64 = x.detach().cpu().double().requires_grad_()
    w64 = None if w is None else w.detach().cpu().double().requires_grad_()
    R.rms_norm(x64, w64, eps).backward(dy.detach().cpu().double())
    return x64.grad, None if w is None else w64.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("rn", [(1, 1), (3, 7), (8, 33), (16, 1000), (40, 4096), (6, 12345), (700, 64), (700, 4096),
                                (300, 3000)])
@pytest.mark.parametrize("has_w", [True, False])
def test_rms_norm_backward(dtype, rn, has_w):
    rows, n = rn
    x = rand(rows, n, dtype=dtype, scale=1.5, offset=0.2).requires_grad_()
    w = rand(n, dtype=dtype, scale=0.5, offset=1.0).requires_grad_() if has_w else None
    y = kf.rms_norm(x, w, 1e-6, backend="cuda")
    assert y.requires_grad
    dy = rand(rows, n, dtype=dtype)
    y.backward(dy)
    rdx, rdw = _ref_grads(x, w, dy, 1e-6)
    assert x.grad.dtype == dtype
    assert_close(x.grad, rdx, "rms_norm", "cuda:dx")
    if has_w:
        assert w.grad.dtype == dtype and w.grad.shape == w.shape
        assert_close(w.grad, rdw, "rms_norm", "cuda:dw")


def test_rms_norm_backward_dw_is_fp32_accumulated_over_many_rows():
    """Many rows with a same-sign dy*x*r: fp32 accumulation + single final rounding must stay accurate in bf16."""
    rows, n = 4000, 48
    x = (rand(rows, n, dtype=torch.bfloat16).abs() + 0.5).requires_grad_()
    w = rand(n, dtype=torch.bfloat16, offset=1.0).requires_grad_()
    dy = torch.ones(rows, n, device="cuda", dtype=torch.bfloat16)
    kf.rms_norm(x, w, 1e-6, backend="cuda").backward(dy)
    _, rdw = _ref_grads(x, w, dy, 1e-6)
    assert_close(w.grad, rdw, "rms_norm", "cuda:dw")


def test_rms_norm_backward_weight_only_and_x_only():
    x, w = rand(5, 21), rand(21, offset=1.0)
    dy = rand(5, 21)
    xr = x.clone().requires_grad_()
    kf.rms_norm(xr, w, 1e-6, backend="cuda").backward(dy)  # weight does not require grad
    assert xr.grad is not None
    wr = w.clone().requires_grad_()
    kf.rms_norm(x, wr, 1e-6, backend="cuda").backward(dy)  # x does not require grad
    rdx, rdw = _ref_grads(x, w, dy, 1e-6)
    assert_close(xr.grad, rdx, "rms_norm")
    assert_close(wr.grad, rdw, "rms_norm")


@pytest.mark.parametrize("has_w", [True, False])
def test_rms_norm_backward_finite_difference_fp32(has_w):
    """fp32 central differences (the kernels have no fp64 so torch.autograd.gradcheck is not possible)."""
    torch.manual_seed(3)
    rows, n, h, eps = 3, 9, 1e-2, 1e-6
    x = rand(rows, n)
    w = rand(n, scale=0.4, offset=1.0) if has_w else None
    g = rand(rows, n)

    def f(xx, ww):
        return (kf.rms_norm(xx, ww, eps, backend="cuda").double() * g.double()).sum().item()

    xr = x.clone().requires_grad_()
    wr = None if w is None else w.clone().requires_grad_()
    (kf.rms_norm(xr, wr, eps, backend="cuda").double() * g.double()).sum().backward()

    num_dx = torch.zeros(rows, n, dtype=torch.float64)
    for i in range(rows):
        for j in range(n):
            xp, xm = x.clone(), x.clone()
            xp[i, j] += h
            xm[i, j] -= h
            num_dx[i, j] = (f(xp, w) - f(xm, w)) / float((xp[i, j] - xm[i, j]).item())
    assert torch.allclose(xr.grad.double().cpu(), num_dx, atol=2e-3, rtol=2e-2), (xr.grad.cpu(), num_dx)
    if has_w:
        num_dw = torch.zeros(n, dtype=torch.float64)
        for j in range(n):
            wp, wm = w.clone(), w.clone()
            wp[j] += h
            wm[j] -= h
            num_dw[j] = (f(x, wp) - f(x, wm)) / float((wp[j] - wm[j]).item())
        assert torch.allclose(wr.grad.double().cpu(), num_dw, atol=2e-3, rtol=2e-2), (wr.grad.cpu(), num_dw)


# ---------------------------------------------------------------- validation / rejections
def test_rms_norm_rejections():
    x = rand(4, 16)
    with pytest.raises(kf.UnsupportedError, match="shape"):
        kf.rms_norm(x, rand(2, 16), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        kf.rms_norm(rand(16, 4).t(), None, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="forward-only"):
        kf.add_rms_norm(x.clone().requires_grad_(), x, None, backend="cuda")
