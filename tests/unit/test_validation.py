import math

import torch

from kernelforge.validation import compare, tolerance


def test_metrics_exact_and_known_error():
    r = torch.tensor([1.0, 2.0, 4.0])
    c = compare(r.clone(), r, "softmax", "x", 1e-6, 1e-6)
    assert c.passed and c.max_abs == 0 and math.isclose(c.cosine, 1.0)
    c = compare(r + torch.tensor([0, 0, 0.4]), r, "softmax", "x", 0.0, 0.05)
    assert not c.passed and math.isclose(c.max_abs, 0.4, rel_tol=1e-6)
    assert math.isclose(c.worst_violation, 2.0, rel_tol=1e-6)


def test_nonfinite_must_match():
    r = torch.tensor([float("nan"), 1.0])
    assert compare(r.clone(), r, "softmax", "x", 1e-6, 0).passed
    assert not compare(torch.tensor([0.0, 1.0]), r, "softmax", "x", 1e-6, 0).passed


def test_matmul_tolerance_scales_with_k():
    assert tolerance("matmul", torch.float16, 4096)[0] == 8 * tolerance("matmul", torch.float16, 64)[0]
