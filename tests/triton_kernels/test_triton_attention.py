import importlib
import itertools
import math
import warnings

import pytest
import torch
import triton
from _triton_testutil import DTYPES, rand, ref
from triton.runtime.errors import OutOfResources

import kernelforge as kf
from kernelforge.ops import reference as R
from kernelforge.ops import triton as T
from kernelforge.validation import assert_close

pytestmark = pytest.mark.triton
A = importlib.import_module("kernelforge.ops.triton.attention")  # the package re-exports the function under this name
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


def _launch_fixed(q, k, v, causal, cfg):
    """Run one explicit (BLOCK_M, BLOCK_N, num_warps, num_stages) config, bypassing the autotuner."""
    B, H, N, D = q.shape
    bm, bn, w, s = cfg
    o = torch.empty_like(q)
    kern = A._attn_fwd.fn[(triton.cdiv(N, bm), B * H)](
        q, k, v, o, N, 256, (1.0 / math.sqrt(D)) * A.LOG2E, D=D, CAUSAL=causal, BLOCK_M=bm, BLOCK_N=bn,
        num_warps=w, num_stages=s)
    return o, kern


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", DS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])  # bf16 shares the fp16 (Tensor Core) space
def test_attention_every_config_matches_reference(dtype, d, causal):
    """Every config of the dtype's search space (incl. BLOCK_M < BLOCK_N and BLOCK_N=16 tiles) is correct on a
    length that is a multiple of none of the tile sizes; fp32 configs must also be spill-free (the regression
    this space exists for: n_spills = local-memory words/thread of the compiled kernel)."""
    q, k, v = _qkv(1, 2, 257, d, dtype)
    expected = ref("attention", q, k, v, causal, None)
    for cfg in A.attention_configs(dtype, d):
        try:
            out, kern = _launch_fixed(q, k, v, causal, cfg)
        except OutOfResources as e:
            pytest.skip(f"{cfg} does not fit on this GPU: {str(e)[:100]}")
        assert_close(out, expected, "attention", "triton")
        if dtype == torch.float32:
            if torch.cuda.get_device_capability() == (8, 9):
                # The fp32 space was selected spill-free on L40S (sm_89). Other archs compile differently
                # (A100: one config spills 2 words, job 64926801) -- recorded, not asserted.
                assert kern.n_spills == 0, f"fp32 D={d} config {cfg} spills: n_spills={kern.n_spills}"
            elif kern.n_spills:
                warnings.warn(f"fp32 D={d} config {cfg} spills {kern.n_spills} words on this GPU", stacklevel=1)


@pytest.mark.parametrize("dtype", DTYPES)
def test_attention_autotune_space_follows_dtype(dtype):
    q, k, v = _qkv(1, 2, 300, 128, dtype)
    T.attention(q, k, v, False, None)
    b = A._attn_fwd.best_config
    assert (b.kwargs["BLOCK_M"], b.kwargs["BLOCK_N"], b.num_warps, b.num_stages) in A.attention_configs(dtype, 128)
