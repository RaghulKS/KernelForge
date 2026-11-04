import importlib

import pytest
import torch
from _triton_testutil import DTYPES, rand, ref

import kernelforge as kf
from kernelforge.ops import triton as T
from kernelforge.validation import assert_close

pytestmark = pytest.mark.triton
# `softmax` is also the function name in the package namespace, hence import_module
THRESH = importlib.import_module("kernelforge.ops.triton.softmax").SINGLE_BLOCK_MAX
SHAPES = [(1, 1), (1, 7), (3, 5), (4, 1000), (2, 3, 129), (8, 4096), (3, THRESH), (2, THRESH + 1), (2, 50000)]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_softmax_matches_reference(dtype, shape):
    x = rand(*shape, dtype=dtype, scale=3.0)
    out = T.softmax(x)
    assert out.dtype == dtype and out.shape == x.shape
    assert_close(out, ref("softmax", x), "softmax", "triton")


def _adversarial(n, dtype):
    x = rand(6, n, dtype=dtype, scale=30.0)  # wide dynamic range
    x[0, :] = -float("inf")  # all -inf row -> NaN row (reference: 0/0)
    x[1, : n // 2] = 1e4  # +-1e4: exp(x - max) must not overflow/underflow into NaN
    x[1, n // 2:] = -1e4
    x[2] = 1e4  # constant huge row -> uniform
    x[3] = x[3].clamp(-50, 50)  # keep exp(x) finite in fp32: the reference has 0 there (finite/inf)
    x[3, n // 3] = float("inf")  # +inf element: NaN there, 0 for the finite entries
    x[4, 0] = -float("inf")  # partially -inf row
    return x


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 17, 1000, 4096, THRESH, 20000])
def test_softmax_adversarial_nonfinite(dtype, n):
    if n > 1:
        x = _adversarial(n, dtype)
    else:
        x = torch.tensor([[-float("inf")], [1e4], [float("inf")]], device="cuda").to(dtype)
    assert_close(T.softmax(x), ref("softmax", x), "softmax", "triton")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [1, 17, 1000, 10000])
def test_softmax_looped_variant_forced_on_short_rows(dtype, n):
    x = _adversarial(n, dtype) if n > 1 else rand(3, 1, dtype=dtype)
    out = T.softmax(x, single_block_max=0)  # force the online-softmax loop (4096-wide chunks)
    assert_close(out, ref("softmax", x), "softmax", "triton:looped")


def test_softmax_rows_sum_to_one_and_batch_dims():
    x = rand(2, 3, 5, 77, scale=2.0)
    out = T.softmax(x)
    assert torch.allclose(out.sum(-1), torch.ones(2, 3, 5, device="cuda"), atol=1e-5)


def test_softmax_empty_and_public_api():
    assert T.softmax(torch.empty(0, 5, device="cuda")).shape == (0, 5)
    x = rand(4, 33, dtype=torch.bfloat16)
    out = kf.softmax(x, backend="triton")
    assert kf.last_backend() == "triton"
    assert_close(out, ref("softmax", x), "softmax", "triton")


def test_softmax_rejections():
    x = rand(4, 8)
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        T.softmax(x.t())
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        T.softmax(x.double())
    with pytest.raises(kf.UnsupportedError, match="CUDA"):
        T.softmax(x.cpu())
    with pytest.raises(kf.UnsupportedError, match="forward-only"):
        T.softmax(x.clone().requires_grad_())
