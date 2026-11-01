"""Numerical validation: error metrics, per-(op, dtype) tolerances, and a structured comparison record.

Tolerance policy (see docs/numerical-correctness.md):
  * The reference is computed in float64 on CPU (small shapes) or float32 on GPU (large shapes)
    via ``ops.reference(..., upcast=True)``, then compared in float64.
  * Each (op, dtype) pair has its own (atol, rtol). Low-precision outputs are bounded mostly by the
    final output rounding (fp16 eps = 2^-11 ~ 4.9e-4, bf16 eps = 2^-8 ~ 3.9e-3, relative).
  * Matmul tolerances scale with sqrt(K): with FP32 accumulation of K products of O(1) random
    values the result magnitude grows ~sqrt(K), and so does the absolute rounding error.
  * fp32 matmul in PyTorch may use TF32; our *reference* never does (validation disables TF32).
Tolerances are never tuned to make a failing kernel pass; changes must be justified in the doc.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

# (atol, rtol) for O(1)-magnitude outputs.
_TOL = {
    "matmul": {torch.float32: (1e-4, 1e-4), torch.float16: (2e-3, 2e-3), torch.bfloat16: (1.6e-2, 1.6e-2)},
    "softmax": {torch.float32: (1e-6, 1e-5), torch.float16: (1e-4, 2e-3), torch.bfloat16: (1e-3, 1.6e-2)},
    "layer_norm": {torch.float32: (1e-5, 1e-5), torch.float16: (4e-3, 4e-3), torch.bfloat16: (3.2e-2, 1.6e-2)},
    "rms_norm": {torch.float32: (1e-5, 1e-5), torch.float16: (4e-3, 4e-3), torch.bfloat16: (3.2e-2, 1.6e-2)},
    "attention": {torch.float32: (1e-5, 1e-4), torch.float16: (2e-3, 4e-3), torch.bfloat16: (1.6e-2, 1.6e-2)},
}
_TOL["add_layer_norm"] = _TOL["layer_norm"]
_TOL["add_rms_norm"] = _TOL["rms_norm"]


def tolerance(op: str, dtype: torch.dtype, k: int | None = None) -> tuple[float, float]:
    atol, rtol = _TOL[op][dtype]
    if op == "matmul" and k is not None:
        atol *= max(1.0, math.sqrt(k / 64))  # error grows with accumulation length; calibrated at K=64
    return atol, rtol


@dataclass
class Comparison:
    op: str
    backend: str
    dtype: str
    shape: str
    max_abs: float
    mean_abs: float
    max_rel: float
    rel_l2: float
    rmse: float
    cosine: float
    nan_out: int
    inf_out: int
    nan_ref: int
    inf_ref: int
    atol: float
    rtol: float
    worst_violation: float  # max over elements of |out-ref| / (atol + rtol*|ref|); passes iff <= 1
    passed: bool

    def to_dict(self):
        return asdict(self)


def compare(out: torch.Tensor, ref: torch.Tensor, op: str, backend: str, atol: float, rtol: float,
            shape: str = "") -> Comparison:
    """Compare in float64. Non-finite values must match position and value exactly (e.g. NaN rows)."""
    o, r = out.detach().double().cpu(), ref.detach().double().cpu()
    if o.shape != r.shape:
        raise AssertionError(f"shape mismatch {tuple(o.shape)} vs {tuple(r.shape)}")
    fin = torch.isfinite(o) & torch.isfinite(r)
    nonfinite_ok = bool(torch.equal(torch.isnan(o), torch.isnan(r)) and
                        torch.equal(torch.where(torch.isinf(o), o, 0.0), torch.where(torch.isinf(r), r, 0.0)))
    d = (o - r).abs()[fin]
    rf = r[fin]
    n = max(d.numel(), 1)
    max_abs = float(d.max()) if d.numel() else 0.0
    viol = float((d / (atol + rtol * rf.abs())).max()) if d.numel() else 0.0
    rel = d / rf.abs().clamp_min(1e-12)
    ofl, rfl = o[fin].flatten(), rf.flatten()
    denom = float(rfl.norm()) or 1.0
    cos = float(torch.nn.functional.cosine_similarity(ofl, rfl, dim=0)) if d.numel() and denom > 0 else 1.0
    return Comparison(
        op=op, backend=backend, dtype=str(out.dtype).replace("torch.", ""), shape=shape or str(tuple(out.shape)),
        max_abs=max_abs, mean_abs=float(d.sum()) / n, max_rel=float(rel.max()) if d.numel() else 0.0,
        rel_l2=float((ofl - rfl).norm()) / denom, rmse=math.sqrt(float((d * d).sum()) / n), cosine=cos,
        nan_out=int(torch.isnan(o).sum()), inf_out=int(torch.isinf(o).sum()),
        nan_ref=int(torch.isnan(r).sum()), inf_ref=int(torch.isinf(r).sum()),
        atol=atol, rtol=rtol, worst_violation=viol, passed=nonfinite_ok and viol <= 1.0,
    )


def assert_close(out, ref, op: str, backend: str = "?", k: int | None = None, atol=None, rtol=None) -> Comparison:
    a, r = tolerance(op, out.dtype, k)
    c = compare(out, ref, op, backend, a if atol is None else atol, r if rtol is None else rtol)
    if not c.passed:
        raise AssertionError(f"{op}[{backend}] {c.dtype}{c.shape} failed: max_abs={c.max_abs:.3e} "
                             f"violation={c.worst_violation:.2f} nan={c.nan_out}/{c.nan_ref} "
                             f"inf={c.inf_out}/{c.inf_ref}")
    return c
