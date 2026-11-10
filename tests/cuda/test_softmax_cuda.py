import pytest
import torch
from kf_cuda_helpers import DTYPE_IDS, DTYPES, cpu_ref, rand

import kernelforge as kf
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda

# Row lengths cover every warp-kernel register width (<=32, 64, 128, 256, 512, 1024), the 1024/1025 boundary
# between the warp-per-row and block-per-row kernels, odd lengths, and long rows.
ROWS_N = [(1, 1), (3, 7), (5, 31), (4, 32), (4, 33), (6, 100), (2, 255), (3, 513), (2, 1000), (2, 1024),
          (2, 1025), (3, 4096), (2, 8192), (2, 16384), (3, 12345), (131, 77)]


def _check(x, name="softmax"):
    out = kf.softmax(x, backend="cuda")
    assert kf.last_backend() == "cuda" and out.dtype == x.dtype and out.shape == x.shape
    assert_close(out, cpu_ref(R.softmax, x), "softmax", name)
    return out


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("rn", ROWS_N)
@pytest.mark.parametrize("seed", [0, 1])
def test_softmax_random(dtype, rn, seed):
    torch.manual_seed(seed)
    _check(rand(*rn, dtype=dtype, scale=3.0))


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_softmax_nd(dtype):
    out = _check(rand(2, 3, 257, dtype=dtype))
    assert torch.allclose(out.float().sum(-1), torch.ones(2, 3, device="cuda"), atol=2e-2)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [33, 1000, 4097])
def test_softmax_extreme_magnitudes(dtype, n):
    # +-1e4 logits: exp(x - max) underflows to exactly 0 for everything except the maxima
    x = torch.where(torch.rand(5, n, device="cuda") < 0.5, 1e4, -1e4).to(dtype)
    _check(x)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [31, 129, 2049])
def test_softmax_wide_dynamic_range(dtype, n):
    x = rand(4, n, dtype=torch.float32, scale=1.0) * torch.logspace(-3, 1.5, n, device="cuda") * 5
    _check(x.to(dtype))
    big = rand(3, n, dtype=dtype, scale=1.0)
    big[:, n // 2] = 80.0  # one dominant element
    _check(big)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [1, 5, 64, 1030])
def test_softmax_constant_rows(dtype, n):
    x = torch.stack([torch.full((n,), c, device="cuda") for c in (0.0, 1.0, -37.5, 1e4)]).to(dtype)
    out = _check(x)
    assert torch.allclose(out.float(), torch.full_like(out.float(), 1.0 / n), rtol=2e-2)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [1, 7, 33, 1024, 1500])
def test_softmax_all_neg_inf_rows_are_nan(dtype, n):
    x = rand(4, n, dtype=dtype)
    x[1] = float("-inf")
    x[3] = float("-inf")
    out = _check(x)
    assert torch.isnan(out[1]).all() and torch.isnan(out[3]).all()
    assert torch.isfinite(out[0]).all() and torch.isfinite(out[2]).all()


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [9, 70, 2000])
def test_softmax_partial_neg_inf_masks(dtype, n):
    x = rand(3, n, dtype=dtype)
    x[0, : n - 1] = float("-inf")  # a single survivor -> probability 1
    x[1, ::2] = float("-inf")  # masked odd/even pattern
    out = _check(x)
    assert out[0, n - 1] == 1 and (out[0, : n - 1] == 0).all()


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [9, 70, 2000])
def test_softmax_pos_inf_matches_reference(dtype, n):
    # reference semantics: row max not finite -> m := 0, exp(+inf) = inf, inf/inf = NaN at the +inf
    # element, 0 elsewhere. Exact positions of NaN / zeros are compared by assert_close.
    x = rand(3, n, dtype=dtype)
    x[0, n // 2] = float("inf")
    x[2, 0] = float("inf")
    x[2, n - 1] = float("inf")
    out = _check(x)
    assert torch.isnan(out[0, n // 2]) and torch.isnan(out[2, 0]) and torch.isnan(out[2, n - 1])


def test_softmax_rejects():
    x = rand(4, 8)
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        kf.softmax(x.t(), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        kf.softmax(x.double(), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="CUDA"):
        kf.softmax(x.cpu(), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="non-empty"):
        kf.softmax(torch.empty(0, 8, device="cuda"), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="forward-only"):
        kf.softmax(x.requires_grad_(), backend="cuda")
