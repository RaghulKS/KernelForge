"""Vectorized (128-bit, row-in-registers) softmax / LayerNorm / RMSNorm paths and their scalar fallbacks.

The vector kernels are used when hidden % (16 / itemsize) == 0 (8 for fp16/bf16, 4 for fp32), every pointer is
16-byte aligned and the row fits in registers (<= 512 threads x 8 vectors). Everything else must silently (by design,
this is an internal kernel choice, not a backend fallback) take the unchanged scalar kernels and give the same answer.
"""

import pytest
import torch
from kf_cuda_helpers import DTYPE_IDS, DTYPES, cpu_ref, rand

import kernelforge as kf
from kernelforge.ops import cuda as C
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda

# fp16/bf16 vector width 8, fp32 width 4. Mix of: vector warp kernel (<= 1024), vector block kernel, hidden % 8 == 4
# (vector for fp32 only), odd (scalar for all), the register-capacity edge (32768 half / 16384 fp32 fit; one vector
# more does not) and a row that is too wide for the vector plan.
HIDDEN = [8, 24, 100, 256, 1000, 1001, 1004, 1024, 1032, 2056, 4096, 5000, 8192, 12345, 16384, 16388, 32768, 32776]


@pytest.fixture(autouse=True)
def _restore_vec_knob():
    yield
    C.ext().set_norm_vec(1)


def _params(n, dtype, w=True, b=True):
    return (rand(n, dtype=dtype, scale=0.5, offset=1.0) if w else None, rand(n, dtype=dtype, scale=0.5) if b else None)


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", HIDDEN)
def test_softmax_vector_paths(dtype, n):
    x = rand(5, n, dtype=dtype, scale=3.0)
    out = kf.softmax(x, backend="cuda")
    assert_close(out, cpu_ref(R.softmax, x), "softmax", "cuda")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", HIDDEN)
def test_layer_norm_vector_paths(dtype, n):
    x = rand(5, n, dtype=dtype, scale=2.0, offset=0.7)
    w, b = _params(n, dtype)
    assert_close(kf.layer_norm(x, w, b, 1e-5, backend="cuda"), cpu_ref(R.layer_norm, x, w, b, 1e-5), "layer_norm", "cuda")
    assert_close(kf.layer_norm(x, None, None, 1e-5, backend="cuda"), cpu_ref(R.layer_norm, x, None, None, 1e-5),
                 "layer_norm", "cuda")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", HIDDEN)
def test_rms_norm_vector_paths(dtype, n):
    x = rand(5, n, dtype=dtype, scale=2.0, offset=0.3)
    w, _ = _params(n, dtype, b=False)
    assert_close(kf.rms_norm(x, w, 1e-6, backend="cuda"), cpu_ref(R.rms_norm, x, w, 1e-6), "rms_norm", "cuda")
    assert_close(kf.rms_norm(x, None, 1e-6, backend="cuda"), cpu_ref(R.rms_norm, x, None, 1e-6), "rms_norm", "cuda")
    _, rstd = C.ext().rms_norm(x, w, 1e-6)
    ref = torch.rsqrt((x.double().cpu() ** 2).mean(-1) + 1e-6)
    assert_close(rstd, ref.float(), "rms_norm", "cuda:rstd")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [8, 1000, 1001, 4096, 5000, 16388, 32768])
def test_add_norms_vector_paths(dtype, n):
    x, res = rand(4, n, dtype=dtype, scale=2.0), rand(4, n, dtype=dtype, scale=1.5, offset=0.3)
    w, b = _params(n, dtype)
    y, h = kf.add_layer_norm(x, res, w, b, 1e-5, backend="cuda")
    assert torch.equal(h, x + res), "h must be the input-dtype sum (bit exact)"
    ry, _ = R.add_layer_norm(x.cpu(), res.cpu(), w.cpu(), b.cpu(), 1e-5, upcast=True)
    assert_close(y, ry, "add_layer_norm", "cuda")
    y, h = kf.add_rms_norm(x, res, w, 1e-6, backend="cuda")
    assert torch.equal(h, x + res)
    ry, _ = R.add_rms_norm(x.cpu(), res.cpu(), w.cpu(), 1e-6, upcast=True)
    assert_close(y, ry, "add_rms_norm", "cuda")


# ---------------------------------------------------------------- alignment: contiguous slices of a larger buffer
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("off", [0, 1, 2, 8])  # elements: 0 / 8 keep 16 B alignment (vector path), 1 / 2 break it
@pytest.mark.parametrize("n", [64, 1000, 4096])
def test_unaligned_storage_all_ops(dtype, off, n):
    rows = 3

    def view(t_rows):  # contiguous (rows, n) view starting `off` elements into a bigger allocation
        return rand(off + t_rows * n, dtype=dtype, scale=2.0)[off:].view(t_rows, n)

    x, res = view(rows), view(rows)
    assert (x.data_ptr() % 16 == 0) == (off in (0, 8))
    w = rand(off + n, dtype=dtype, scale=0.5, offset=1.0)[off:]
    b = rand(off + n, dtype=dtype, scale=0.5)[off:]
    assert_close(kf.softmax(x, backend="cuda"), cpu_ref(R.softmax, x), "softmax", "cuda")
    assert_close(kf.layer_norm(x, w, b, 1e-5, backend="cuda"), cpu_ref(R.layer_norm, x, w, b, 1e-5), "layer_norm", "cuda")
    assert_close(kf.rms_norm(x, w, 1e-6, backend="cuda"), cpu_ref(R.rms_norm, x, w, 1e-6), "rms_norm", "cuda")
    y, h = kf.add_layer_norm(x, res, w, b, 1e-5, backend="cuda")
    assert torch.equal(h, x + res)
    ry, _ = R.add_layer_norm(x.cpu(), res.cpu(), w.cpu(), b.cpu(), 1e-5, upcast=True)
    assert_close(y, ry, "add_layer_norm", "cuda")
    y, h = kf.add_rms_norm(x, res, w, 1e-6, backend="cuda")
    assert torch.equal(h, x + res)
    ry, _ = R.add_rms_norm(x.cpu(), res.cpu(), w.cpu(), 1e-6, upcast=True)
    assert_close(y, ry, "add_rms_norm", "cuda")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
def test_aligned_input_misaligned_weight_only(dtype):
    """x / y aligned but the affine vectors are not: the whole op must still be correct (scalar fallback)."""
    n = 2048
    x = rand(4, n, dtype=dtype, scale=2.0)
    w = rand(1 + n, dtype=dtype, scale=0.5, offset=1.0)[1:]
    b = rand(1 + n, dtype=dtype, scale=0.5)[1:]
    assert_close(kf.layer_norm(x, w, b, 1e-5, backend="cuda"), cpu_ref(R.layer_norm, x, w, b, 1e-5), "layer_norm", "cuda")
    assert_close(kf.rms_norm(x, w, 1e-6, backend="cuda"), cpu_ref(R.rms_norm, x, w, 1e-6), "rms_norm", "cuda")


# ---------------------------------------------------------------- scalar baseline vs vector path, plan knob
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("min_items", [0, 1, 2, 4, 8, 16])
@pytest.mark.parametrize("n", [1000, 4096, 16384])
def test_plan_knob_changes_launch_shape_not_results(dtype, min_items, n):
    """0 = scalar kernels only; 1/2/4/8 = at least that many 16 B vectors per thread; 16 = no plan -> scalar."""
    C.ext().set_norm_vec(min_items)
    assert C.ext().get_norm_vec() == min_items
    x = rand(6, n, dtype=dtype, scale=2.0, offset=0.5)
    w, b = _params(n, dtype)
    assert_close(kf.softmax(x, backend="cuda"), cpu_ref(R.softmax, x), "softmax", "cuda")
    assert_close(kf.layer_norm(x, w, b, 1e-5, backend="cuda"), cpu_ref(R.layer_norm, x, w, b, 1e-5), "layer_norm", "cuda")
    assert_close(kf.rms_norm(x, w, 1e-6, backend="cuda"), cpu_ref(R.rms_norm, x, w, 1e-6), "rms_norm", "cuda")


@pytest.mark.parametrize("n", [1000, 8192])
def test_vector_equals_scalar_fp32_tightly(n):
    """Only the (arbitrary) fp32 summation order may differ between the two kernels: results agree to ~1e-5."""
    x = rand(8, n, scale=2.0, offset=0.5)
    w, b = _params(n, torch.float32)
    res = {}
    for knob in (0, 1):
        C.ext().set_norm_vec(knob)
        res[knob] = (kf.softmax(x, backend="cuda"), kf.layer_norm(x, w, b, 1e-5, backend="cuda"),
                     kf.rms_norm(x, w, 1e-6, backend="cuda"))
    for scalar, vec in zip(res[0], res[1], strict=True):
        assert torch.allclose(scalar, vec, rtol=1e-4, atol=1e-5), float((scalar - vec).abs().max())


# ---------------------------------------------------------------- special values through the vector kernels
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [256, 1024, 2056, 8192])
def test_softmax_vector_special_values(dtype, n):
    x = rand(6, n, dtype=dtype)
    x[1] = float("-inf")  # all -inf row -> NaN
    x[2, : n - 1] = float("-inf")  # single survivor -> probability 1
    x[3, 5] = float("inf")  # +inf element -> NaN there, 0 elsewhere (row max not finite -> shift 0)
    x[4] = torch.where(torch.rand(n, device="cuda") < 0.5, 1e4, -1e4).to(dtype)
    out = kf.softmax(x, backend="cuda")
    assert torch.isnan(out[1]).all()
    assert out[2, n - 1].item() == 1.0 and not out[2, : n - 1].float().abs().any()
    assert torch.isnan(out[3, 5]).item()
    ref = cpu_ref(R.softmax, x)
    assert_close(out, ref, "softmax", "cuda")


@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("n", [1000, 4096, 8192])
@pytest.mark.parametrize("const", [0.0, 100.3, -7.7, 3000.0])
def test_layer_norm_vector_constant_rows_exact_bias(dtype, n, const):
    x = torch.full((2, n), const, device="cuda").to(dtype)
    b = rand(n, dtype=dtype, scale=0.5)
    out = kf.layer_norm(x, None, b, 1e-5, backend="cuda")
    assert torch.equal(out, b.expand(2, n)), "constant row -> exactly bias (corrected two-pass survives the vector path)"
