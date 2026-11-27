"""CPU checks: explicit reference ops agree with PyTorch built-ins in float64."""
import torch
import torch.nn.functional as F

from kernelforge.ops import reference as R


def t(*s):
    return torch.randn(*s, dtype=torch.float64)


def test_softmax_matches_torch_and_is_stable():
    x = t(7, 33) * 50
    torch.testing.assert_close(R.softmax(x), F.softmax(x, -1))
    big = torch.tensor([[1e4, 1e4 - 1, -1e4]], dtype=torch.float64)
    assert torch.isfinite(R.softmax(big)).all()
    allneg = torch.full((1, 4), float("-inf"), dtype=torch.float64)
    assert torch.isnan(R.softmax(allneg)).all()  # documented semantics: fully masked row -> NaN (0/0)


def test_layer_norm_and_rms_norm():
    x, w, b = t(5, 129), t(129), t(129)
    torch.testing.assert_close(R.layer_norm(x, w, b, 1e-5), F.layer_norm(x, (129,), w, b, 1e-5))
    torch.testing.assert_close(R.rms_norm(x, w, 1e-6), F.rms_norm(x, (129,), w, 1e-6))
    y, h = R.add_rms_norm(x, x, w)
    torch.testing.assert_close(h, 2 * x)
    torch.testing.assert_close(y, F.rms_norm(2 * x, (129,), w, 1e-6))


def test_attention_matches_sdpa():
    q, k, v = t(2, 3, 17, 32), t(2, 3, 17, 32), t(2, 3, 17, 32)
    for causal in (False, True):
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        torch.testing.assert_close(R.attention(q, k, v, causal), ref)


def test_upcast_returns_input_dtype():
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    assert R.softmax(x, upcast=True).dtype == torch.bfloat16


def test_chunked_attention_matches_full():
    q, k, v = t(1, 2, 37, 16), t(1, 2, 37, 16), t(1, 2, 37, 16)
    for causal in (False, True):
        torch.testing.assert_close(R.attention_chunked(q, k, v, causal, chunk=8), R.attention(q, k, v, causal))
