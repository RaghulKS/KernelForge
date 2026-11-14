import math

import pytest
import torch
from kf_cuda_helpers import DTYPE_IDS, DTYPES, cpu_ref, rand

import kernelforge as kf
from kernelforge.ops import cuda as C
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda


def _qkv(b, h, n, d, dtype, scale=1.0):
    return tuple(rand(b, h, n, d, dtype=dtype, scale=scale) for _ in range(3))


def _check(q, k, v, causal, scale=None, variant="tiled"):
    out = kf.attention(q, k, v, causal=causal, scale=scale, backend="cuda", variant=variant)
    assert kf.last_backend() == f"cuda:{variant}" and out.dtype == q.dtype and out.shape == q.shape
    assert_close(out, cpu_ref(R.attention, q, k, v, causal=causal, scale=scale), "attention", f"cuda:{variant}")
    return out


def _skip_unsupported(variant, dtype):
    if variant == "wmma" and dtype == torch.float32:
        pytest.skip("wmma attention is fp16/bf16 only (rejection tested separately)")


@pytest.mark.parametrize("variant", C.ATTENTION_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [32, 64, 128])
@pytest.mark.parametrize("n", [1, 17, 128, 257, 1000])
@pytest.mark.parametrize("bh", [(1, 1), (2, 3), (1, 3), (2, 1)], ids=lambda t: f"B{t[0]}H{t[1]}")
def test_attention(variant, dtype, causal, d, n, bh):
    _skip_unsupported(variant, dtype)
    b, h = bh
    q, k, v = _qkv(b, h, n, d, dtype)
    _check(q, k, v, causal, variant=variant)


@pytest.mark.parametrize("variant", C.ATTENTION_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [32, 64, 128])
def test_attention_large_logits_and_custom_scale(variant, dtype, causal, d):
    _skip_unsupported(variant, dtype)
    # Logits with std ~10 (max over keys ~ +-35): exercises the running-max rescale (the max changes across
    # KV tiles). The input amplitude is chosen so that std(scale * q.k) ~ 10 for every D.
    amp = (10.0 / (math.sqrt(d) * 0.9)) ** 0.5
    q, k, v = _qkv(1, 2, 300, d, dtype, scale=amp)
    _check(q, k, v, causal, scale=0.9, variant=variant)
    _check(q, k, v, causal, scale=1.0 / math.sqrt(d) * 0.37, variant=variant)


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("d", [32, 64, 128])
def test_attention_fp32_huge_logits_accuracy_parity(causal, d):
    """Logits with std ~50-90 (max ~ +-300): the exponent of every probability carries an absolute error of
    about |logit| * 2^-24 from the fp32 QK^T dot product, so *any* fp32 attention is only accurate to ~1e-4
    here -- beyond validation.py's unit-scale fp32 tolerance. The kernel must nevertheless be as accurate as
    PyTorch's own fp32 math: compare both against the float64 reference."""
    q, k, v = _qkv(1, 2, 300, d, torch.float32, scale=3.0)
    ref64 = cpu_ref(R.attention, q, k, v, causal=causal, scale=0.9).double()
    ours = kf.attention(q, k, v, causal=causal, scale=0.9, backend="cuda").double().cpu()
    torch_fp32 = R.attention(q, k, v, causal=causal, scale=0.9, upcast=True).double().cpu()  # fp32 on GPU
    err_ours, err_torch = (ours - ref64).abs().max().item(), (torch_fp32 - ref64).abs().max().item()
    assert err_ours <= 4 * err_torch + 1e-6, (err_ours, err_torch)


@pytest.mark.parametrize("variant", C.ATTENTION_VARIANTS)
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_attention_running_max_increases_late(variant, causal):
    # keys later in the sequence dominate: the accumulator written under an earlier max must be rescaled
    q = rand(1, 1, 200, 64)
    k = rand(1, 1, 200, 64) * torch.linspace(0.1, 6.0, 200, device="cuda")[None, None, :, None]
    v = rand(1, 1, 200, 64)
    if variant == "wmma":
        q, k, v = q.half(), k.half(), v.half()
    _check(q, k, v, causal, variant=variant)


@pytest.mark.parametrize("variant", C.ATTENTION_VARIANTS)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_attention_seeds(variant, seed):
    torch.manual_seed(seed)
    q, k, v = _qkv(2, 2, 193, 64, torch.float16)
    _check(q, k, v, True, variant=variant)


def test_attention_causal_first_row_is_v0():
    q, k, v = _qkv(1, 1, 70, 32, torch.float32)
    out = kf.attention(q, k, v, causal=True, backend="cuda")
    assert torch.allclose(out[0, 0, 0], v[0, 0, 0], atol=1e-6)  # row 0 attends only to key 0


def test_attention_wmma_rejects_fp32():
    q, k, v = _qkv(1, 1, 16, 32, torch.float32)
    with pytest.raises(kf.UnsupportedError, match="fp16/bf16"):
        kf.attention(q, k, v, backend="cuda", variant="wmma")


def test_attention_rejections():
    q, k, v = _qkv(1, 1, 16, 32, torch.float32)
    with pytest.raises(kf.UnsupportedError, match="head dim"):
        kf.attention(*_qkv(1, 1, 16, 48, torch.float32), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="head dim"):
        kf.attention(*_qkv(1, 1, 16, 256, torch.float32), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        kf.attention(q.double(), k.double(), v.double(), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="dtypes"):
        kf.attention(q, k.half(), v, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        kf.attention(rand(1, 16, 2, 32).transpose(1, 2), *_qkv(1, 2, 16, 32, torch.float32)[1:], backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="forward-only"):
        kf.attention(q.clone().requires_grad_(), k, v, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="variant"):
        kf.attention(q, k, v, backend="cuda", variant="nope")
    with pytest.raises(kf.UnsupportedError, match="CUDA"):
        kf.attention(q.cpu(), k.cpu(), v.cpu(), backend="cuda")


def test_attention_ops_info_dims():
    assert C.ATTENTION_HEAD_DIMS == (32, 64, 128)
