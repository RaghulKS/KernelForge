# PyTorch integration

- **Build:** `torch.utils.cpp_extension.load` compiles `csrc/**/*.cu` + `bindings.cpp` (pybind11) with ninja on first
  use; `TORCH_CUDA_ARCH_LIST` defaults to the running GPU; `kernelforge build --ptxas` prints register/smem/spill reports.
- **Per op (native):** Python validation (`_validate.py`: device, dtype, contiguity, shapes, compute capability) →
  C++ host function with `c10::cuda::OptionalCUDAGuard` → output allocated with `at::empty(..., x.options())` →
  launch on `at::cuda::getCurrentCUDAStream()` (no device-wide sync) → `C10_CUDA_KERNEL_LAUNCH_CHECK()`.
  Errors propagate as Python exceptions (`UnsupportedError` before launch, `RuntimeError` from TORCH_CHECK).
- **Triton:** `@triton.jit` kernels launched from Python wrappers; Triton launches on the current torch stream.
- **Autograd:** `matmul` (cuda, triton) and `rms_norm` (cuda, triton) are `torch.autograd.Function`s whose backward
  passes are custom kernels (matmul backward reuses the same GEMM on transposed operands; rms_norm backward is a
  dedicated kernel with fp32 dw partial sums). All other custom ops are forward-only and **raise** if called on
  tensors requiring grad with grad mode on (no silently-wrong gradients).
- **Observability:** `kernelforge.last_backend()` returns e.g. `cuda:wmma`; there is no hidden fallback.
- **Demo:** `examples/transformer_block.py` builds a pre-norm Transformer block from KernelForge ops (matmul,
  fused add+RMSNorm, attention) and an MLP training step using only ops with validated backward. Results:
  `benchmarks/results/integration/`.

```mermaid
sequenceDiagram
  participant Py as Python (kf.rms_norm)
  participant AG as autograd.Function
  participant Ext as kernelforge_C
  participant GPU as current CUDA stream
  Py->>AG: apply(x, w, eps)
  AG->>Ext: rms_norm_fwd(x, w) [validated]
  Ext->>GPU: <<<rows, threads>>> (y, rstd)
  Py-->>AG: loss.backward()
  AG->>Ext: rms_norm_backward(dy, x, w, rstd)
  Ext->>GPU: dx kernel + dw partials + reduce
```
