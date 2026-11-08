import importlib.util

import torch

# Without Triton + a GPU these modules cannot even be imported; test_triton_available.py reports the skip.
if importlib.util.find_spec("triton") is None or not torch.cuda.is_available():
    collect_ignore = [f"test_triton_{n}.py" for n in ("attention", "common", "matmul", "norm", "softmax")]
