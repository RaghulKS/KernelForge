import pytest
import torch
from kf_cuda_helpers import DTYPE_IDS, DTYPES, cpu_ref, rand

import kernelforge as kf
from kernelforge.ops import cuda as C
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda

# (M, N, K): degenerate, odd / non-tile-divisible, non-multiple-of-4/8, tall/skinny, long reduction.
SHAPES = [
    (1, 1, 1), (3, 5, 4), (17, 33, 9), (64, 64, 64), (127, 255, 129), (130, 131, 7), (5, 3, 130),
    (256, 512, 384), (1000, 1, 300), (33, 17, 4096), (128, 136, 4096), (129, 129, 33),
]


def _run(variant, a, b):
    out = kf.matmul(a, b, backend="cuda", variant=variant)
    assert kf.last_backend() == f"cuda:{variant}"
    return out


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("mnk", SHAPES)
def test_matmul_variants(variant, dtype, mnk):
    m, n, k = mnk
    if variant == "wmma" and dtype == torch.float32:
        pytest.skip("wmma variant is fp16/bf16 only (rejection tested separately)")
    a, b = rand(m, k, dtype=dtype), rand(k, n, dtype=dtype)
    out = _run(variant, a, b)
    assert out.dtype == dtype and out.shape == (m, n)
    assert_close(out, cpu_ref(R.matmul, a, b), "matmul", f"cuda:{variant}", k=k)


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
def test_matmul_seeds_fp16(variant, seed):
    torch.manual_seed(seed)
    a, b = rand(77, 91, dtype=torch.float16), rand(91, 45, dtype=torch.float16)
    assert_close(_run(variant, a, b), cpu_ref(R.matmul, a, b), "matmul", k=91)


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("bmnk", [(3, 70, 90, 50), (1, 16, 16, 16), (2, 129, 7, 65), (5, 32, 32, 8)])
def test_matmul_batched(variant, dtype, bmnk):
    if variant == "wmma" and dtype == torch.float32:
        pytest.skip("wmma is fp16/bf16 only")
    bsz, m, n, k = bmnk
    a, b = rand(bsz, m, k, dtype=dtype), rand(bsz, k, n, dtype=dtype)
    out = _run(variant, a, b)
    assert out.shape == (bsz, m, n)
    assert_close(out, cpu_ref(R.matmul, a, b), "matmul", k=k)


@pytest.mark.parametrize("variant", ["regblock", "wmma"])
def test_matmul_misaligned_views(variant):
    """Contiguous views whose data pointer is not 16B-aligned must take the scalar (non-vector) path."""
    m, n, k = 40, 64, 64  # K%8 == 0 and N%8 == 0, so only the pointer alignment forces the fallback
    dtype = torch.float16 if variant == "wmma" else torch.float32
    base_a, base_b = rand(1 + m * k, dtype=dtype), rand(3 + k * n, dtype=dtype)
    a, b = base_a[1:].view(m, k), base_b[3:].view(k, n)
    assert a.data_ptr() % 16 != 0 and b.data_ptr() % 16 != 0
    assert_close(_run(variant, a, b), cpu_ref(R.matmul, a, b), "matmul", k=k)


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
def test_matmul_empty_reduction(variant):
    dtype = torch.float16
    out = _run(variant, torch.empty(4, 0, device="cuda", dtype=dtype), torch.empty(0, 5, device="cuda", dtype=dtype))
    assert out.shape == (4, 5) and not out.float().abs().any()


def test_matmul_wmma_rejects_fp32():
    a, b = rand(32, 32), rand(32, 32)
    with pytest.raises(kf.UnsupportedError, match="fp16/bf16"):
        kf.matmul(a, b, backend="cuda", variant="wmma")


def test_matmul_wmma_bf16_needs_sm80():
    a, b = rand(32, 32, dtype=torch.bfloat16), rand(32, 32, dtype=torch.bfloat16)
    if torch.cuda.get_device_capability() >= (8, 0):
        assert kf.matmul(a, b, backend="cuda", variant="wmma").dtype == torch.bfloat16
    else:
        with pytest.raises(kf.UnsupportedError, match="compute capability"):
            kf.matmul(a, b, backend="cuda", variant="wmma")


def test_matmul_rejects_noncontiguous():
    a = torch.randn(64, 32, device="cuda").t()
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        kf.matmul(a, torch.randn(64, 8, device="cuda"), backend="cuda")


def test_matmul_rejects_bad_inputs():
    a = torch.randn(8, 8, device="cuda")
    with pytest.raises(kf.UnsupportedError, match="unknown"):
        kf.matmul(a, a, backend="cuda", variant="nope")
    with pytest.raises(kf.UnsupportedError, match="dtype"):
        kf.matmul(a.double(), a.double(), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="dtypes"):
        kf.matmul(a, a.half(), backend="cuda")
    with pytest.raises(kf.UnsupportedError, match="CUDA"):
        kf.matmul(a.cpu(), a.cpu(), backend="cuda")


# ---------------------------------------------------------------- autograd
GRAD_SHAPES = [(1, 1, 1), (17, 33, 9), (64, 48, 80), (130, 31, 65)]


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("mnk", GRAD_SHAPES)
@pytest.mark.parametrize("batch", [None, 2])
def test_matmul_grad(variant, dtype, mnk, batch):
    if variant == "wmma" and dtype == torch.float32:
        pytest.skip("wmma is fp16/bf16 only")
    m, n, k = mnk
    lead = () if batch is None else (batch,)
    a = rand(*lead, m, k, dtype=dtype).requires_grad_()
    b = rand(*lead, k, n, dtype=dtype).requires_grad_()
    out = kf.matmul(a, b, backend="cuda", variant=variant)
    assert out.requires_grad and out.grad_fn is not None
    dc = rand(*lead, m, n, dtype=dtype)
    out.backward(dc)
    a64 = a.detach().cpu().double().requires_grad_()
    b64 = b.detach().cpu().double().requires_grad_()
    (a64 @ b64).backward(dc.cpu().double())
    assert a.grad.dtype == dtype and b.grad.dtype == dtype
    assert_close(a.grad, a64.grad, "matmul", f"cuda:{variant}:dA", k=n)  # dA = dC @ B^T contracts over N
    assert_close(b.grad, b64.grad, "matmul", f"cuda:{variant}:dB", k=m)  # dB = A^T @ dC contracts over M


def test_matmul_grad_only_one_input_and_noncontiguous_grad():
    a = rand(20, 30).requires_grad_()
    b = rand(30, 10)
    out = kf.matmul(a, b, backend="cuda", variant="regblock")
    out.sum().backward()  # grad arrives as an expanded (stride-0) tensor -> backward must make it contiguous
    a64 = a.detach().cpu().double().requires_grad_()
    (a64 @ b.cpu().double()).sum().backward()
    assert_close(a.grad, a64.grad, "matmul", k=10)


def test_matmul_no_grad_mode_does_not_record():
    a, b = rand(8, 8).requires_grad_(), rand(8, 8)
    with torch.no_grad():
        assert not kf.matmul(a, b, backend="cuda", variant="tiled").requires_grad
