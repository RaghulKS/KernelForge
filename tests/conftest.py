import os

import pytest
import torch

HAS_CUDA = torch.cuda.is_available()
DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# Validation references must never use TF32.
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def pytest_collection_modifyitems(config, items):
    for item in items:
        if not HAS_CUDA and (item.get_closest_marker("cuda") or item.get_closest_marker("triton")):
            # Explicit skip reason so CPU CI never reports GPU kernels as validated.
            item.add_marker(pytest.mark.skip(reason="NO GPU: hardware validation not performed"))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(int(os.environ.get("KF_SEED", "0")))
