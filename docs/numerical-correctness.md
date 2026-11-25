# Numerical correctness

**Rule:** no performance number is reported for a configuration that has not passed validation; tolerances live in
`src/kernelforge/validation.py` and were never loosened to make a kernel pass.

## Reference
`ops/reference.py` writes each op as explicit math (no fused PyTorch kernels). Validation calls it with `upcast=True`:
float64 on CPU (small/medium shapes) or float32 on GPU with TF32 disabled, then rounds to the output dtype.

## Metrics (`validation.compare`)
max/mean abs error, max relative error, relative L2, RMSE, cosine similarity, NaN/Inf counts for output and reference,
and `worst_violation = max |out-ref| / (atol + rtol·|ref|)` (pass ⇔ ≤ 1 and non-finite positions/values identical).

## Tolerances (atol, rtol) for O(1) outputs
| op | fp32 | fp16 | bf16 |
|---|---|---|---|
| matmul (atol × max(1, √(K/64))) | 1e-4, 1e-4 | 2e-3, 2e-3 | 1.6e-2, 1.6e-2 |
| softmax | 1e-6, 1e-5 | 1e-4, 2e-3 | 1e-3, 1.6e-2 |
| layer_norm / rms_norm (+fused) | 1e-5, 1e-5 | 4e-3, 4e-3 | 3.2e-2, 1.6e-2 |
| attention | 1e-5, 1e-4 | 2e-3, 4e-3 | 1.6e-2, 1.6e-2 |

Rationale: low-precision outputs are bounded by output rounding (fp16 ε=2⁻¹¹, bf16 ε=2⁻⁸, ×~4 ulp headroom);
matmul absolute error with fp32 accumulation of K O(1) products grows ~√K; reductions accumulate in fp32 everywhere.
TF32 is disabled for every fp32 comparison; the benchmark harness records cuBLAS with TF32 on separately (it fails the
fp32 tolerance — recorded as `passed=false`, not hidden).

## Coverage (tests/cuda, tests/triton_kernels)
fp32/fp16/bf16 × shapes 1×1×1, odd, non-power-of-two, non-multiple-of-4/tile, K=4096, rows to 16384+ (and beyond the
single-block path), batched matmul; multiple seeds; zeros/constant rows (variance 0); ±1e4 and wide-range softmax
inputs; fully −inf rows (→ NaN, matching the reference's 0/0 semantics); attention B∈{1,2}, H∈{1,3},
N∈{1,17,128,257,1000}, D∈{32,64,128}, causal/non-causal; non-contiguous / wrong dtype / unsupported head-dim rejection;
non-default CUDA stream; gradients of matmul and rms_norm vs autograd plus fp32 finite differences.

## Findings that were investigated, not papered over
- **fp32 attention with large logits** (|s|≳30): both custom kernels *and* plain fp32 PyTorch are off by ~3e-5…1e-4
  vs float64 — score rounding amplified by exp. That regime is tested as "kernel error ≤ 1.5× plain fp32 error";
  O(1)-score tests keep the standard tolerance.
- **LayerNorm with large mean** (|mean|≈1000, small spread): a looped Triton variant and the CUDA fp32 path lost
  precision recombining the mean; fixed (two-pass / Welford from registers) — regression tests added.
- **rms_norm dw** summed over many rows drifted in fp32; second-stage sum now compensated (Kahan) in CUDA, fp32 partials in Triton.
- **TF32**: cuBLAS fp32 with TF32 on fails the fp32 matmul tolerance at K=4096 — expected 10-bit mantissa behaviour.

Run: `kernelforge validate --operator all --backend cuda` (writes `benchmarks/results/correctness/*.jsonl`).
