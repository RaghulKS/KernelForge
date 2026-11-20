import pytest

from kernelforge.hardware import lookup_peaks
from kernelforge.reporting import roofline as R

L40S = lookup_peaks("NVIDIA L40S")


def test_ridge_and_attainable_math():
    # 91.6 TFLOPS / 864 GB/s = 106.0 FLOP/byte
    assert R.ridge_point(91.6, 864) == pytest.approx(106.02, rel=1e-3)
    assert R.attainable_tflops(1.0, 91.6, 864) == pytest.approx(0.864)  # memory bound: AI * BW
    assert R.attainable_tflops(1e6, 91.6, 864) == 91.6  # compute bound: capped at peak


def test_ceiling_matches_precision_and_kernel_type():
    assert R.ceiling(L40S, "matmul", "cuda:naive", "fp32") == (91.6, "FP32 CUDA-core peak")
    assert R.ceiling(L40S, "matmul", "cuda:wmma", "fp16")[0] == 362.05
    assert R.ceiling(L40S, "matmul", "torch:cublas", "fp16")[0] == 362.05
    assert R.ceiling(L40S, "matmul", "torch:cublas", "fp32")[0] == 91.6
    peak, label = R.ceiling(L40S, "matmul", "torch:cublas-tf32", "fp32")
    assert peak == 183 and "TF32" in label
    peak, label = R.ceiling(L40S, "softmax", "triton", "fp16")  # non-tensor kernel never gets the tensor peak
    assert peak == 91.6 and "FP32" in label


def test_v100_has_no_bf16_ceiling():
    v100 = lookup_peaks("Tesla V100-SXM2-32GB")
    assert R.ceiling(v100, "matmul", "cuda:wmma", "bf16")[0] is None


def row(**kw):
    base = {"status": "ok", "op": "matmul", "impl": "torch:cublas", "dtype": "fp16", "flops": 2 * 4096**3,
            "bytes": 3 * 4096**2 * 2, "tflops": 200.0}
    return {**base, **kw}


def test_roofline_point_and_measured_ai_label():
    p = R.roofline_point(row(), L40S)
    assert p["ai"] == pytest.approx(2 * 4096**3 / (3 * 4096**2 * 2))
    assert p["bound"] == "compute" and p["attainable_tflops"] == 362.05
    assert p["pct_of_attainable"] == pytest.approx(100 * 200 / 362.05)
    assert p["ai_source"] == "logical-estimate" and "measured_ai" not in p
    q = R.roofline_point(row(), L40S, dram_bytes=1e8)
    assert q["measured_ai"] == pytest.approx(2 * 4096**3 / 1e8) and "hardware-counter" in q["measured_ai_source"]


def test_roofline_point_rejects_unmeasured_or_unknown_gpu():
    assert R.roofline_point(row(status="error"), L40S) is None
    assert R.roofline_point(row(tflops=None), L40S) is None
    assert R.roofline_point(row(), None) is None
    assert R.roofline_point(row(op="softmax", impl="cuda", dtype="fp32", flops=5e6, bytes=2e6, tflops=0.5),
                            L40S)["bound"] == "memory"
