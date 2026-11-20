import pytest

from kernelforge.benchmarking import formulas as F


def test_gemm_flops_and_bytes():
    assert F.gemm_flops(4096, 4096, 4096) == 2 * 4096**3
    assert F.gemm_flops(2, 3, 4, batch=5) == 2 * 2 * 3 * 4 * 5
    assert F.gemm_bytes(10, 20, 30, "fp16") == (10 * 30 + 30 * 20 + 10 * 20) * 2
    assert F.gemm_bytes(10, 20, 30, "fp32") == (10 * 30 + 30 * 20 + 10 * 20) * 4


def test_attention_flops_causal_is_half():
    full = F.attention_flops(2, 8, 1024, 64, causal=False)
    assert full == 4 * 2 * 8 * 1024**2 * 64
    assert F.attention_flops(2, 8, 1024, 64, causal=True) == full / 2
    assert F.attention_bytes(2, 8, 1024, 64, "bf16") == 4 * 2 * 8 * 1024 * 64 * 2  # q,k,v read + o written


def test_norm_bytes_read_plus_write():
    n = 4096 * 1024
    assert F.norm_bytes("softmax", 4096, 1024, "fp16") == 2 * n * 2
    assert F.norm_bytes("rms_norm", 4096, 1024, "fp16") == 2 * n * 2 + 1024 * 2
    assert F.norm_bytes("layer_norm", 4096, 1024, "fp32") == 2 * n * 4 + 2 * 1024 * 4
    assert F.norm_bytes("add_rms_norm", 4096, 1024, "fp32", weight=False) == 4 * n * 4
    with pytest.raises(ValueError):
        F.norm_bytes("nope", 1, 1, "fp32")


def test_intermediates_counted_from_reference_source():
    assert F.unfused_intermediates("softmax") == 2
    assert F.unfused_intermediates("layer_norm", True, True) == 5
    assert F.unfused_intermediates("layer_norm", False, False) == 3
    assert F.unfused_intermediates("rms_norm", True) == 2 and F.unfused_intermediates("rms_norm", False) == 1
    got = F.intermediate_bytes_avoided("rms_norm", 100, 64, "fp16")
    assert got == 2 * 2 * 100 * 64 * 2  # 2 temporaries x (write + read) x elems x itemsize


def test_dtype_bytes_accepts_torch_names():
    assert F.dtype_bytes("torch.bfloat16") == 2 and F.dtype_bytes("float32") == 4
