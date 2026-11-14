import pytest
import torch
from kf_cuda_helpers import DTYPE_IDS, DTYPES, cpu_ref, rand

import kernelforge as kf
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda

# (rows, N): single element, odd, non-multiple-of-4, non-multiple-of-32, 1024-boundary, large reductions.
ROWS_N = [(1, 1), (1, 2), (3, 7), (4, 33), (5, 127), (5, 1000), (3, 1025), (2, 4096), (2, 8192), (2, 16384),
          (3, 12345), (67, 96)]
AFFINE = ["wb", "w", "b", "none"]  # which of weight / bias are passed


def _params(n, dtype, affine):
    w = rand(n, dtype=dtype, scale=0.5, offset=1.0) if "w" in affine else None
    b = rand(n, dtype=dtype, scale=0.5) if "b" in affine else None
    return w, b


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("rn", ROWS_N)
@pytest.mark.parametrize("affine", AFFINE)
def test_layer_norm(dtype, rn, affine):
    rows, n = rn
    x = rand(rows, n, dtype=dtype, scale=2.0, offset=0.7)
    w, b = _params(n, dtype, affine)
    out = kf.layer_norm(x, w, b, 1e-5, backend="cuda")
    assert kf.last_backend() == "cuda" and out.dtype == dtype and out.shape == x.shape
    assert_close(out, cpu_ref(R.layer_norm, x, w, b, 1e-5), "layer_norm", "cuda")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [1, 5, 33, 1000, 8192])
@pytest.mark.parametrize("const", [0.0, 1.0, 100.3, -7.7, 3000.0])
def test_layer_norm_constant_rows(dtype, n, const):
    """Zero variance: output must be exactly bias (or 0) -- no cancellation noise amplified by rsqrt(eps)."""
    x = torch.full((3, n), const, device="cuda").to(dtype)
    x[2] = rand(n, dtype=dtype)  # one non-constant row in the same launch
    w, b = _params(n, dtype, "wb")
    for ww, bb in ((w, b), (None, None)):
        out = kf.layer_norm(x, ww, bb, 1e-5, backend="cuda")
        assert_close(out, cpu_ref(R.layer_norm, x, ww, bb, 1e-5), "layer_norm", "cuda")
    out = kf.layer_norm(x[:2].contiguous(), None, b, 1e-5, backend="cuda")
    assert torch.equal(out, b.expand(2, n)), "constant row -> exactly bias"


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("eps", [1e-5, 1e-3, 1e-12])
def test_layer_norm_large_offset_and_eps(dtype, eps):
    x = rand(4, 513, dtype=dtype, scale=0.05, offset=50.0)  # tiny variance on a large mean
    w, b = _params(513, dtype, "wb")
    assert_close(kf.layer_norm(x, w, b, eps, backend="cuda"), cpu_ref(R.layer_norm, x, w, b, eps), "layer_norm", "cuda")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_layer_norm_seeds(seed):
    torch.manual_seed(seed)
    x = rand(9, 777, scale=3.0, offset=-1.0)
    w, b = _params(777, torch.float32, "wb")
    assert_close(kf.layer_norm(x, w, b, 1e-6, backend="cuda"), cpu_ref(R.layer_norm, x, w, b, 1e-6), "layer_norm")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("rn", [(1, 1), (3, 7), (4, 129), (5, 1000), (2, 4096), (2, 16384), (3, 12345)])
@pytest.mark.parametrize("affine", ["wb", "none"])
def test_add_layer_norm(dtype, rn, affine):
    rows, n = rn
    x, res = rand(rows, n, dtype=dtype, scale=2.0), rand(rows, n, dtype=dtype, scale=1.5, offset=0.3)
    w, b = _params(n, dtype, affine)
    y, h = kf.add_layer_norm(x, res, w, b, 1e-5, backend="cuda")
    assert kf.last_backend() == "cuda" and y.dtype == dtype and h.dtype == dtype
    assert torch.equal(h, x + res), "h must be the input-dtype sum (bit exact)"
    ry, rh = R.add_layer_norm(x.cpu(), res.cpu(), None if w is None else w.cpu(), None if b is None else b.cpu(),
                              1e-5, upcast=True)
    assert torch.equal(h.cpu(), rh)
    assert_close(y, ry, "add_layer_norm", "cuda")


def test_add_layer_norm_normalizes_the_rounded_sum():
    """Values chosen so fp16 rounding of x + residual matters: the kernel must normalize rounded h."""
    x = torch.full((2, 64), 2048.0, device="cuda", dtype=torch.float16)
    res = torch.full((2, 64), 0.3, device="cuda", dtype=torch.float16)  # 2048.3 rounds to 2048 in fp16
    res[:, ::2] = 1.7  # 2049.7 -> 2050
    y, h = kf.add_layer_norm(x, res, None, None, 1e-5, backend="cuda")
    assert torch.equal(h, x + res)
    ry, _ = R.add_layer_norm(x.cpu(), res.cpu(), None, None, 1e-5, upcast=True)
    assert_close(y, ry, "add_layer_norm", "cuda")


# ---------------------------------------------------------------- validation / rejections
def test_layer_norm_rejections():
    x = rand(4, 16)
    with pytest.raises(kf.UnsupportedError, match="shape"):
        kf.layer_norm(x, rand(15), None, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="shape"):
        kf.layer_norm(x, None, rand(17), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="dtypes"):
        kf.layer_norm(x, rand(16, dtype=torch.float16), None, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        kf.layer_norm(x.double(), None, None, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="non-empty"):
        kf.layer_norm(torch.empty(0, 4, device="cuda"), None, None, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="forward-only"):
        kf.layer_norm(x.clone().requires_grad_(), None, None, backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="dtypes"):
        kf.add_layer_norm(x, x.half(), None, None, backend="cuda")
