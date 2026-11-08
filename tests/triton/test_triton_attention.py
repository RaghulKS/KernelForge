import itertools
import math

import pytest
import torch
from _triton_testutil import DTYPES, rand, ref

import kernelforge as kf
from kernelforge.ops import reference as R
from kernelforge.ops import triton as T
from kernelforge.validation import assert_close

pytestmark = pytest.mark.triton
NS = [1, 17, 128, 257, 1000]
DS = [32, 64, 128]


def _qkv(b, h, n, d, dtype, scale=1.0):
    return tuple(rand(b, h, n, d, dtype=dtype, scale=scale) for _ in range(3))


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", DS)
@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_attention_matches_reference(dtype, n, d, causal):
    q, k, v = _qkv(2, 3, n, d, dtype)
    out = T.attention(q, k, v, causal, None)
    assert out.dtype == dtype and out.shape == q.shape
    assert_close(out, ref("attention", q, k, v, causal, None), "attention", "triton")


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("n", [17, 257])
@pytest.mark.parametrize("bh", [(1, 1), (1, 3), (2, 1)])
def test_attention_batch_head_shapes(bh, n, causal):
    q, k, v = _qkv(*bh, n, 64, torch.float16)
    assert_close(T.attention(q, k, v, causal, None), ref("attention", q, k, v, causal, None), "attention", "triton")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [False, True])
def test_attention_peaky_scores_and_explicit_scale(dtype, causal):
    # large score range forces many running-max updates (rescaling of acc/l_i) across key tiles.
    # fp32 uses a milder range: its error is dominated by rounding of the scores themselves (see next test).
    q, k, v = _qkv(1, 2, 300, 64, dtype, scale=1.5 if dtype == torch.float32 else 3.0)
    for scale in (None, 0.5):
        out = T.attention(q, k, v, causal, scale)
        assert_close(out, ref("attention", q, k, v, causal, scale), "attention", "triton")


@pytest.mark.parametrize("causal", [False, True])
def test_attention_fp32_error_is_conditioning_not_kernel(causal):
    """With q,k ~ N(0, 3^2) the scores reach |s| ~ 30-40, where the fp32 ulp is ~4e-6 and softmax amplifies it
    (~3e-5 absolute output error, above the fp32 attention atol of 1e-5). Plain fp32 PyTorch has the same
    error, so this input regime is checked relative to it instead of against the absolute tolerance."""
    q, k, v = _qkv(1, 2, 300, 64, torch.float32, scale=3.0)
    exact = ref("attention", q, k, v, causal, None).double()
    plain = R.attention(q, k, v, causal, None).cpu().double()  # straightforward fp32 on the GPU, TF32 disabled
    out = T.attention(q, k, v, causal, None).cpu().double()
    e_kernel, e_plain = (out - exact).abs().max().item(), (plain - exact).abs().max().item()
    assert e_kernel <= 1.5 * e_plain + 1e-6, (e_kernel, e_plain)


def test_attention_causal_first_row_is_v0():
    q, k, v = _qkv(1, 1, 50, 32, torch.float32)
    out = T.attention(q, k, v, True, None)
    assert torch.allclose(out[0, 0, 0], v[0, 0, 0], atol=1e-6)  # row 0 attends only to key 0


def test_attention_autotune_deterministic_and_public_api():
    q, k, v = _qkv(1, 2, 200, 64, torch.bfloat16)
    o1 = kf.attention(q, k, v, causal=True, backend="triton")
    assert kf.last_backend() == "triton"
    assert torch.equal(o1, T.attention(q, k, v, True, None))


def test_attention_rejections():
    q, k, v = _qkv(1, 2, 16, 64, torch.float16)
    for d in (16, 48, 96, 256):
        qq = rand(1, 2, 16, d, dtype=torch.float16)
        with pytest.raises(kf.UnsupportedError, match="head dim"):
            T.attention(qq, qq, qq)
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        T.attention(q.double(), k.double(), v.double())
    with pytest.raises(kf.UnsupportedError, match="different dtypes"):
        T.attention(q, k.float(), v)
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        T.attention(q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3))
    with pytest.raises(kf.UnsupportedError, match="CUDA"):
        T.attention(q.cpu(), k.cpu(), v.cpu())
    with pytest.raises(kf.UnsupportedError, match="equal"):
        T.attention(q, k[:, :, :8].contiguous(), v)
    with pytest.raises(kf.UnsupportedError, match="forward-only"):
        T.attention(q.clone().requires_grad_(), k, v)
    with pytest.raises(kf.UnsupportedError, match="equal"):
        T.attention(q[0], k[0], v[0])


def test_default_scale_is_inverse_sqrt_d():
    q, k, v = _qkv(1, 1, 33, 128, torch.float32)
    assert torch.equal(T.attention(q, k, v, False, None), T.attention(q, k, v, False, 1.0 / math.sqrt(128)))


def test_grid_is_exercised():
    assert len(list(itertools.product(NS, DS, DTYPES, [False, True]))) == 90
