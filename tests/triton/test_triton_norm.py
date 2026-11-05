import pytest
import torch
from _triton_testutil import DTYPES, rand, ref

import kernelforge as kf
from kernelforge.ops import reference as R
from kernelforge.ops import triton as T
from kernelforge.ops.triton import norm as norm_mod
from kernelforge.validation import assert_close

pytestmark = pytest.mark.triton
SINGLE = norm_mod.SINGLE_BLOCK_MAX
SHAPES = [(1, 1), (3, 7), (4, 128), (5, 1000), (2, 4096), (3, SINGLE), (2, 9000), (2, 16384), (1, 33001)]
AFFINE = [(True, True), (True, False), (False, True), (False, False)]
RMS_W = [True, False]
EPS_LN, EPS_RMS = 1e-5, 1e-6


def _affine(n, dtype, use_w, use_b):
    w = (rand(n, dtype=dtype) * 0.5 + 1.0) if use_w else None
    b = rand(n, dtype=dtype) if use_b else None
    return w, b


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("use_w,use_b", AFFINE)
def test_layer_norm(dtype, shape, use_w, use_b):
    x = rand(*shape, dtype=dtype, scale=2.0) + 1.0
    w, b = _affine(shape[-1], dtype, use_w, use_b)
    out = T.layer_norm(x, w, b, EPS_LN)
    assert out.dtype == dtype and out.shape == x.shape
    assert_close(out, ref("layer_norm", x, w, b, EPS_LN), "layer_norm", "triton")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("use_w", RMS_W)
def test_rms_norm(dtype, shape, use_w):
    x = rand(*shape, dtype=dtype, scale=2.0)
    w, _ = _affine(shape[-1], dtype, use_w, False)
    assert_close(T.rms_norm(x, w, EPS_RMS), ref("rms_norm", x, w, EPS_RMS), "rms_norm", "triton")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("use_w,use_b", [(True, True), (False, False)])
def test_add_layer_norm(dtype, shape, use_w, use_b):
    x, r = rand(*shape, dtype=dtype), rand(*shape, dtype=dtype)
    w, b = _affine(shape[-1], dtype, use_w, use_b)
    y, h = T.add_layer_norm(x, r, w, b, EPS_LN)
    ry, rh = ref("add_layer_norm", x, r, w, b, EPS_LN)
    assert h.dtype == dtype and torch.equal(h.cpu(), rh)  # h is exactly the input-dtype sum
    assert_close(y, ry, "add_layer_norm", "triton")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("use_w", RMS_W)
def test_add_rms_norm(dtype, shape, use_w):
    x, r = rand(*shape, dtype=dtype), rand(*shape, dtype=dtype)
    w, _ = _affine(shape[-1], dtype, use_w, False)
    y, h = T.add_rms_norm(x, r, w, EPS_RMS)
    ry, rh = ref("add_rms_norm", x, r, w, EPS_RMS)
    assert torch.equal(h.cpu(), rh)
    assert_close(y, ry, "add_rms_norm", "triton")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [7, 777, 1024, 20000])
@pytest.mark.parametrize("c", [0.0, 3.7, -1234.5])
def test_layer_norm_constant_rows(dtype, n, c):
    x = torch.full((3, n), c, device="cuda").to(dtype)
    w, b = _affine(n, dtype, True, True)
    assert_close(T.layer_norm(x, w, b, EPS_LN), ref("layer_norm", x, w, b, EPS_LN), "layer_norm", "triton")
    y, _ = T.add_layer_norm(x, torch.zeros_like(x), None, None, EPS_LN)
    assert_close(y, ref("layer_norm", x, None, None, EPS_LN), "layer_norm", "triton")  # exactly zero variance


@pytest.mark.parametrize("n", [1000, 20000])
def test_layer_norm_large_mean_offset_fp32(n):
    x = rand(4, n) + 1000.0  # catastrophic cancellation for naive E[x^2]-E[x]^2
    assert_close(T.layer_norm(x, None, None, EPS_LN), ref("layer_norm", x, None, None, EPS_LN), "layer_norm", "triton")


def test_norm_leading_dims_and_public_api():
    x = rand(2, 3, 50, dtype=torch.float16)
    w, b = rand(50, dtype=torch.float16), rand(50, dtype=torch.float16)
    assert_close(kf.layer_norm(x, w, b, backend="triton"), ref("layer_norm", x, w, b, EPS_LN), "layer_norm")
    assert kf.last_backend() == "triton"
    y, h = kf.add_rms_norm(x, x, w, backend="triton")
    ry, rh = ref("add_rms_norm", x, x, w, EPS_RMS)
    assert_close(y, ry, "add_rms_norm")
    assert torch.equal(h.cpu(), rh)


# ------------------------------------------------------------------ rms_norm backward
def _ref_grads(x, w, dy, eps):
    xd = x.detach().cpu().double().requires_grad_()
    wd = None if w is None else w.detach().cpu().double().requires_grad_()
    R.rms_norm(xd, wd, eps, upcast=True).backward(dy.cpu().double())
    return xd.grad, None if wd is None else wd.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 1), (4, 128), (3, 1000), (2, SINGLE), (1500, 256), (2, 3, 70)])
@pytest.mark.parametrize("use_w", RMS_W)
def test_rms_norm_backward_vs_reference_autograd(dtype, shape, use_w):
    x = rand(*shape, dtype=dtype).requires_grad_()
    w = (rand(shape[-1], dtype=dtype) * 0.5 + 1.0).requires_grad_() if use_w else None
    dy = rand(*shape, dtype=dtype)
    y = T.rms_norm(x, w, EPS_RMS)
    y.backward(dy)
    dx_ref, dw_ref = _ref_grads(x, w, dy, EPS_RMS)
    assert_close(x.grad, dx_ref, "rms_norm", "triton:dx")
    assert x.grad.dtype == dtype
    if use_w:
        assert_close(w.grad, dw_ref, "rms_norm", "triton:dw")
        assert w.grad.dtype == dtype
    else:
        assert w is None


def test_rms_norm_backward_only_weight_requires_grad():
    x = rand(4, 64)
    w = rand(64).requires_grad_()
    T.rms_norm(x, w).sum().backward()
    assert w.grad is not None and x.grad is None


def test_rms_norm_backward_finite_difference_fp32():
    x = torch.randn(3, 24, device="cuda", requires_grad=True)
    w = (torch.randn(24, device="cuda") * 0.3 + 1).requires_grad_()
    g = torch.randn(3, 24, device="cuda")

    def loss(xx, ww):
        return (T.rms_norm(xx, ww, EPS_RMS).double() * g.double()).sum()

    loss(x, w).backward()
    h = 1e-2
    for tensor, idx in [(x, (0, 0)), (x, (1, 13)), (x, (2, 23)), (w, (0,)), (w, (11,)), (w, (23,))]:
        p, m = tensor.detach().clone(), tensor.detach().clone()
        p[idx] += h
        m[idx] -= h
        with torch.no_grad():
            args_p = (p, w.detach()) if tensor is x else (x.detach(), p)
            args_m = (m, w.detach()) if tensor is x else (x.detach(), m)
            fd = ((loss(*args_p) - loss(*args_m)) / (2 * h)).item()
        assert abs(fd - tensor.grad[idx].item()) < 3e-3, (idx, fd, tensor.grad[idx].item())


def test_rms_norm_backward_rejects_wide_rows():
    x = rand(2, SINGLE + 1).requires_grad_()
    with pytest.raises(kf.UnsupportedError, match="backward"):
        T.rms_norm(x)
    T.rms_norm(x.detach())  # forward-only is fine at any width


def test_norm_forward_only_ops_refuse_grad_and_bad_inputs():
    x = rand(4, 16)
    w = rand(16)
    g = x.clone().requires_grad_()
    for fn in (lambda: T.layer_norm(g, w), lambda: T.add_layer_norm(g, x, w), lambda: T.add_rms_norm(g, x, w)):
        with pytest.raises(kf.UnsupportedError, match="forward-only"):
            fn()
    with pytest.raises(kf.UnsupportedError, match="weight shape"):
        T.layer_norm(x, rand(15))
    with pytest.raises(kf.UnsupportedError, match="bias shape"):
        T.layer_norm(x, w, rand(17))
    with pytest.raises(kf.UnsupportedError, match="weight shape"):
        T.rms_norm(x, rand(2, 16))
    with pytest.raises(kf.UnsupportedError, match="residual shape"):
        T.add_rms_norm(x, rand(4, 15), w)
    with pytest.raises(kf.UnsupportedError, match="different dtypes"):
        T.layer_norm(x, w.half())
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        T.rms_norm(x.t())
    with pytest.raises(kf.UnsupportedError, match="CUDA"):
        T.rms_norm(x.cpu())
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        T.layer_norm(x.double())
