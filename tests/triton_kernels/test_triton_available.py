import pytest
import torch


def test_triton_backend_importable():
    pytest.importorskip("triton", reason="NO TRITON: Triton kernels not validated in this environment")
    if not torch.cuda.is_available():
        pytest.skip("NO GPU: Triton kernels not validated in this environment")
    import kernelforge.ops.triton as T

    assert {"matmul", "softmax", "layer_norm", "rms_norm", "attention"} <= set(dir(T))
