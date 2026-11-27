"""Does cuBLAS's fp16/bf16 'reduced precision reduction' explain the torch.matmul tolerance failures at
1023x1025x1027 seen in the matmul suite? Compare error vs an fp64 reference with the flag on/off."""
import json

import torch

from kernelforge.ops import reference as R
from kernelforge.validation import compare, tolerance

torch.manual_seed(0)
out = []
for dt in (torch.float16, torch.bfloat16):
    for (m, n, k) in ((1023, 1025, 1027), (1024, 1024, 1024), (4096, 4096, 4096)):
        a, b = torch.randn(m, k, device="cuda", dtype=dt), torch.randn(k, n, device="cuda", dtype=dt)
        ref = R.matmul(a.cpu(), b.cpu(), upcast=True) if m * n * k <= 2**31 else R.matmul(a, b, upcast=True)
        for flag in (True, False):
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = flag
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = flag
            c = compare(a @ b, ref, "matmul", "torch", *tolerance("matmul", dt, k))
            out.append(dict(dtype=str(dt)[6:], shape=f"{m}x{n}x{k}", reduced_precision_reduction=flag,
                            max_abs=c.max_abs, worst_violation=round(c.worst_violation, 3), passed=c.passed))
            print(out[-1])
print(json.dumps(out))
