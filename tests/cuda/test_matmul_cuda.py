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
PIPES = ("wmma_pipe", "mma_pipe")  # cp.async pipelined Tensor Core variants (sm_80+)
TENSOR_CORE = ("wmma",) + PIPES  # fp16 / bf16 only


def _run(variant, a, b):
    out = kf.matmul(a, b, backend="cuda", variant=variant)
    assert kf.last_backend() == f"cuda:{variant}"
    return out


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES, ids=DTYPE_IDS)
@pytest.mark.parametrize("mnk", SHAPES)
def test_matmul_variants(variant, dtype, mnk):
    m, n, k = mnk
    if variant in TENSOR_CORE and dtype == torch.float32:
        pytest.skip("wmma variants are fp16/bf16 only (rejection tested separately)")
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
    if variant in TENSOR_CORE and dtype == torch.float32:
        pytest.skip("wmma variants are fp16/bf16 only")
    bsz, m, n, k = bmnk
    a, b = rand(bsz, m, k, dtype=dtype), rand(bsz, k, n, dtype=dtype)
    out = _run(variant, a, b)
    assert out.shape == (bsz, m, n)
    assert_close(out, cpu_ref(R.matmul, a, b), "matmul", k=k)


@pytest.mark.parametrize("variant", ["regblock", "wmma"] + list(PIPES))
def test_matmul_misaligned_views(variant):
    """Contiguous views whose data pointer is not 16B-aligned must take the scalar (non-vector) path."""
    m, n, k = 40, 64, 64  # K%8 == 0 and N%8 == 0, so only the pointer alignment forces the fallback
    dtype = torch.float32 if variant == "regblock" else torch.float16
    base_a, base_b = rand(1 + m * k, dtype=dtype), rand(3 + k * n, dtype=dtype)
    a, b = base_a[1:].view(m, k), base_b[3:].view(k, n)
    assert a.data_ptr() % 16 != 0 and b.data_ptr() % 16 != 0
    assert_close(_run(variant, a, b), cpu_ref(R.matmul, a, b), "matmul", k=k)


@pytest.mark.parametrize("variant", PIPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("which", ["a", "b", "both", "none"])
@pytest.mark.parametrize("mnk", [(40, 64, 64), (200, 136, 72), (130, 264, 40)])
def test_pipe_alignment_paths(variant, dtype, which, mnk):
    """K % 8 == 0 and N % 8 == 0 everywhere, so each operand independently takes cp.async (aligned) or the scalar
    path (storage offset by one element inside a larger buffer): all four (VA, VB) kernel instances."""
    m, n, k = mnk
    a, b = rand(m, k, dtype=dtype), rand(k, n, dtype=dtype)
    if which in ("a", "both"):
        a = rand(1 + m * k, dtype=dtype)[1:].view(m, k)
        assert a.data_ptr() % 16 != 0
    if which in ("b", "both"):
        b = rand(1 + k * n, dtype=dtype)[1:].view(k, n)
        assert b.data_ptr() % 16 != 0
    assert_close(_run(variant, a, b), cpu_ref(R.matmul, a, b), "matmul", f"cuda:{variant}", k=k)


# Odd and tile-boundary shapes for the pipelined kernel: K % 32 != 0 with K % 8 == 0 (cp.async zero-fill of a partial
# K tile), M / N not multiples of 128, N % 8 != 0 (scalar epilogue), K < one stage, K = 0 handled elsewhere.
PIPE_SHAPES = [(130, 130, 40), (257, 263, 100), (129, 1, 8), (1, 129, 8), (300, 520, 24), (100, 96, 33), (255, 257, 1),
               (128, 128, 32), (128, 128, 96), (384, 392, 520), (17, 4104, 72), (2051, 129, 17)]


@pytest.mark.parametrize("variant", PIPES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("mnk", PIPE_SHAPES)
def test_pipe_odd_shapes(variant, dtype, mnk):
    m, n, k = mnk
    a, b = rand(m, k, dtype=dtype), rand(k, n, dtype=dtype)
    assert_close(_run(variant, a, b), cpu_ref(R.matmul, a, b), "matmul", f"cuda:{variant}", k=k)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("variant", TENSOR_CORE)
def test_tensor_core_large_aligned(variant, dtype):
    m, n, k = 1024, 1536, 2048
    a, b = rand(m, k, dtype=dtype), rand(k, n, dtype=dtype)
    assert_close(_run(variant, a, b), cpu_ref(R.matmul, a, b), "matmul", f"cuda:{variant}", k=k)


@pytest.mark.parametrize("variant", PIPES)
@pytest.mark.parametrize("stages", [0, 2, 3, 4])
def test_pipe_stage_instances_agree(variant, stages):
    """The 2/3/4-stage tuning instances (aligned path only) compute the same product."""
    a, b = rand(300, 96, dtype=torch.float16), rand(96, 392, dtype=torch.float16)
    out = getattr(C.ext(), f"matmul_{variant}")(a, b, stages)
    assert_close(out, cpu_ref(R.matmul, a, b), "matmul", f"cuda:{variant}", k=96)


@pytest.mark.parametrize("variant", PIPES)
def test_pipe_stage_instances_reject_unaligned(variant):
    fn = getattr(C.ext(), f"matmul_{variant}")
    a, b = rand(32, 33, dtype=torch.float16), rand(33, 32, dtype=torch.float16)
    with pytest.raises(RuntimeError, match="stages"):
        fn(a, b, 2)
    with pytest.raises(RuntimeError, match="stages"):
        fn(rand(32, 32, dtype=torch.float16), rand(32, 32, dtype=torch.float16), 5)


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
def test_matmul_empty_reduction(variant):
    dtype = torch.float16
    out = _run(variant, torch.empty(4, 0, device="cuda", dtype=dtype), torch.empty(0, 5, device="cuda", dtype=dtype))
    assert out.shape == (4, 5) and not out.float().abs().any()


@pytest.mark.parametrize("variant", TENSOR_CORE)
def test_matmul_wmma_rejects_fp32(variant):
    a, b = rand(32, 32), rand(32, 32)
    with pytest.raises(kf.UnsupportedError, match="fp16/bf16"):
        kf.matmul(a, b, backend="cuda", variant=variant)


def test_matmul_wmma_bf16_needs_sm80():
    a, b = rand(32, 32, dtype=torch.bfloat16), rand(32, 32, dtype=torch.bfloat16)
    if torch.cuda.get_device_capability() >= (8, 0):
        assert kf.matmul(a, b, backend="cuda", variant="wmma").dtype == torch.bfloat16
    else:
        with pytest.raises(kf.UnsupportedError, match="compute capability"):
            kf.matmul(a, b, backend="cuda", variant="wmma")


@pytest.mark.parametrize("variant", PIPES)
def test_matmul_pipe_variants_need_sm80(variant):
    a, b = rand(32, 32, dtype=torch.float16), rand(32, 32, dtype=torch.float16)
    if torch.cuda.get_device_capability() >= (8, 0):
        assert kf.matmul(a, b, backend="cuda", variant=variant).dtype == torch.float16
    else:
        with pytest.raises(kf.UnsupportedError, match="compute capability"):
            kf.matmul(a, b, backend="cuda", variant=variant)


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
    if variant in TENSOR_CORE and dtype == torch.float32:
        pytest.skip("wmma variants are fp16/bf16 only")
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
