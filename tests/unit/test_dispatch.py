import pytest
import torch

import kernelforge as kf
from kernelforge import UnsupportedError


def test_reference_backend_runs_on_cpu_and_is_observable():
    a, b = torch.randn(4, 8), torch.randn(8, 3)
    torch.testing.assert_close(kf.matmul(a, b, backend="reference"), a @ b)
    assert kf.last_backend() == "reference"
    kf.softmax(torch.randn(2, 5))  # auto on CPU -> reference
    assert kf.last_backend() == "reference"


def test_shape_errors_are_clear():
    with pytest.raises(UnsupportedError, match="inner dims"):
        kf.matmul(torch.randn(4, 8), torch.randn(7, 3), backend="reference")
    with pytest.raises(UnsupportedError, match="unknown backend"):
        kf.softmax(torch.randn(2, 2), backend="cudnn")


@pytest.mark.parametrize("backend", ["cuda", "triton"])
def test_gpu_backends_reject_cpu_tensors(backend):
    # Never silently routes CPU tensors to PyTorch while claiming a custom kernel ran.
    with pytest.raises((UnsupportedError, ImportError)):
        kf.matmul(torch.randn(4, 8), torch.randn(8, 3), backend=backend)
