import pytest
import torch

import kernelforge as kf
from kernelforge.ops import cuda as C
from kernelforge.ops import reference as R
from kernelforge.validation import assert_close

pytestmark = pytest.mark.cuda
SHAPES = [(1, 1, 1), (17, 33, 9), (64, 64, 64), (127, 255, 129), (256, 512, 384), (1000, 1, 300)]


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mnk", SHAPES)
def test_matmul_variants(variant, dtype, mnk):
    m, n, k = mnk
    if variant == "wmma" and dtype == torch.float32:
        pytest.skip("wmma variant is fp16/bf16 only")
    a = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(k, n, device="cuda", dtype=dtype)
    out = kf.matmul(a, b, backend="cuda", variant=variant)
    assert kf.last_backend() == f"cuda:{variant}" and out.dtype == dtype and out.shape == (m, n)
    assert_close(out, R.matmul(a, b, upcast=True), "matmul", f"cuda:{variant}", k=k)


@pytest.mark.parametrize("variant", C.MATMUL_VARIANTS)
def test_matmul_batched(variant):
    a = torch.randn(3, 70, 50, device="cuda", dtype=torch.float16)
    b = torch.randn(3, 50, 90, device="cuda", dtype=torch.float16)
    assert_close(kf.matmul(a, b, backend="cuda", variant=variant), R.matmul(a, b, upcast=True), "matmul", k=50)


def test_matmul_rejects_noncontiguous():
    a = torch.randn(64, 32, device="cuda").t()
    with pytest.raises(kf.UnsupportedError, match="contiguous"):
        kf.matmul(a, torch.randn(64, 8, device="cuda"), backend="cuda")
