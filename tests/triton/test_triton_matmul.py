import pytest
import torch
from _triton_testutil import DTYPES, call_or_skip_resources, rand, ref

import kernelforge as kf
from kernelforge.ops import triton as T
from kernelforge.validation import assert_close

pytestmark = pytest.mark.triton
SHAPES = [(1, 1, 1), (17, 33, 9), (127, 255, 129), (256, 512, 384), (1000, 1, 300), (64, 96, 4096), (130, 70, 4096)]
CONFIGS = T.matmul_configs()
CFG_FMT = "{BLOCK_M}x{BLOCK_N}x{BLOCK_K}w{num_warps}s{num_stages}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mnk", SHAPES)
def test_matmul_autotuned(dtype, mnk):
    m, n, k = mnk
    a, b = rand(m, k, dtype=dtype), rand(k, n, dtype=dtype)
    out = T.matmul(a, b)
    assert out.dtype == dtype and out.shape == (m, n)
    assert_close(out, ref("matmul", a, b), "matmul", "triton", k=k)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: CFG_FMT.format(**c))
def test_matmul_explicit_config_boundary_masking(dtype, cfg):
    m, n, k = 127, 255, 129  # not a multiple of any block size
    a, b = rand(m, k, dtype=dtype), rand(k, n, dtype=dtype)
    out = call_or_skip_resources(T.matmul, a, b, config=cfg)
    assert_close(out, ref("matmul", a, b), "matmul", "triton", k=k)


@pytest.mark.parametrize("dtype", DTYPES)
def test_matmul_batched(dtype):
    a, b = rand(3, 70, 50, dtype=dtype), rand(3, 50, 90, dtype=dtype)
    assert_close(T.matmul(a, b), ref("matmul", a, b), "matmul", "triton", k=50)
    assert_close(call_or_skip_resources(T.matmul, a, b, config=CONFIGS[5]), ref("matmul", a, b), "matmul", k=50)


def test_matmul_fp32_is_ieee_not_tf32():
    # TF32 keeps 10 mantissa bits (~1e-3 relative error per product); true fp32 stays ~1e-6 over K=512.
    a, b = rand(64, 512), rand(512, 64)
    err = (T.matmul(a, b).double().cpu() - a.double().cpu() @ b.double().cpu()).abs().max().item()
    assert err < 1e-4, err


def test_matmul_autotune_deterministic():
    a, b = rand(300, 200, dtype=torch.float16), rand(200, 100, dtype=torch.float16)
    o1, o2 = T.matmul(a, b), T.matmul(a, b)
    assert torch.equal(o1, o2)


def test_matmul_zero_size_and_k0():
    assert T.matmul(rand(0, 8), rand(8, 4)).shape == (0, 4)
    assert torch.equal(T.matmul(rand(5, 0), rand(0, 4)), torch.zeros(5, 4, device="cuda"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [((37, 50), (50, 29)), ((3, 33, 20), (3, 20, 41))])
def test_matmul_backward_vs_reference_autograd(dtype, shape):
    a = rand(*shape[0], dtype=dtype).requires_grad_()
    b = rand(*shape[1], dtype=dtype).requires_grad_()
    dc = rand(*shape[0][:-1], shape[1][-1], dtype=dtype)
    out = T.matmul(a, b)
    out.backward(dc)
    ad, bd = a.detach().cpu().double().requires_grad_(), b.detach().cpu().double().requires_grad_()
    (ad @ bd).backward(dc.cpu().double())
    assert_close(a.grad, ad.grad, "matmul", "triton:dA", k=shape[1][-1])
    assert_close(b.grad, bd.grad, "matmul", "triton:dB", k=shape[0][-2])
    assert a.grad.dtype == dtype and b.grad.shape == b.shape


def test_matmul_backward_finite_difference_fp32():
    a = torch.randn(5, 7, device="cuda", requires_grad=True)
    b = torch.randn(7, 4, device="cuda", requires_grad=True)
    g = torch.randn(5, 4, device="cuda")
    (T.matmul(a, b) * g).sum().backward()
    h = 1e-2
    for i, j in [(0, 0), (2, 5), (4, 6)]:
        ap, am = a.detach().clone(), a.detach().clone()
        ap[i, j] += h
        am[i, j] -= h
        fd = (((T.matmul(ap, b.detach()) * g).sum() - (T.matmul(am, b.detach()) * g).sum()) / (2 * h)).item()
        assert abs(fd - a.grad[i, j].item()) < 2e-3, (i, j, fd, a.grad[i, j].item())


def test_matmul_explicit_config_backward():
    a, b = rand(40, 30).requires_grad_(), rand(30, 20).requires_grad_()
    T.matmul(a, b, config=CONFIGS[5]).sum().backward()
    assert_close(a.grad, b.detach().sum(1).expand(40, 30), "matmul", "triton:dA", k=20)


def test_matmul_via_public_api():
    a, b = rand(33, 21, dtype=torch.float16), rand(21, 17, dtype=torch.float16)
    out = kf.matmul(a, b, backend="triton")
    assert kf.last_backend() == "triton"
    assert_close(out, ref("matmul", a, b), "matmul", "triton", k=21)
    kf.matmul(a, b, backend="triton", config=CONFIGS[5])


def test_matmul_rejections():
    a, b = rand(8, 8), rand(8, 8)
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        T.matmul(a.t(), b)
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        T.matmul(a.double(), b.double())
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        T.matmul(a.half(), b)
    with pytest.raises(kf.UnsupportedError, match="CUDA"):
        T.matmul(a.cpu(), b.cpu())
    with pytest.raises(kf.UnsupportedError, match="inner dims"):
        T.matmul(a, rand(7, 8))
    with pytest.raises(kf.UnsupportedError, match="config"):
        T.matmul(a, b, config=dict(BLOCK_M=64))
    with pytest.raises(kf.UnsupportedError, match="power of two"):
        T.matmul(a, b, config={**CONFIGS[0], "BLOCK_M": 48})
