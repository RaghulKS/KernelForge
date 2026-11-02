# Architecture

```
src/kernelforge/
  __init__.py        public ops + backend dispatch (last_backend())
  _validate.py       shape/dtype/device/contiguity/capability checks, UnsupportedError
  validation.py      error metrics, per-(op,dtype) tolerances
  ops/reference.py   explicit PyTorch math (ground truth, fp64/fp32 upcast)
  ops/cuda.py        JIT build of csrc/ + wrappers + autograd (matmul, rms_norm)
  ops/triton/        Triton kernels + autotune configs + autograd
  hardware.py        device discovery + datasheet peaks
  benchmarking/      CUDA-event timer, suites, transfer experiments
  profiling/         nsys / ncu / torch.profiler workflows
  reporting/         roofline, HTML/PNG/Markdown reports
  cli.py             `kernelforge doctor|build|validate|benchmark|profile|report`
csrc/                native kernels (matmul, normalization, attention), bindings, microbench/ (CMake)
scripts/slurm        Amarel batch jobs;  scripts/amarel/remote.sh  workstation -> cluster runner
benchmarks/          raw results (JSONL), traces (CSV/JSON summaries), generated reports
```

## Call path (PyTorch → CUDA)

```mermaid
flowchart LR
  U["kf.rms_norm(x, w, backend='cuda')"] --> D["dispatch (__init__._run)<br/>records last_backend"]
  D --> V["ops/cuda.py<br/>validate device/dtype/contiguity<br/>autograd.Function"]
  V --> E["kernelforge_C (pybind11)<br/>OptionalCUDAGuard"]
  E --> K["rmsnorm kernel<br/>&lt;&lt;&lt;grid, block, smem, getCurrentCUDAStream()&gt;&gt;&gt;"]
  K --> C["C10_CUDA_KERNEL_LAUNCH_CHECK"]
  D --> T["ops/triton/*.py<br/>validate → @triton.jit launch<br/>(same current stream)"]
  D --> R["ops/reference.py<br/>(CPU or GPU, explicit math)"]
```

No path silently substitutes another backend: unsupported inputs raise `UnsupportedError`.

## CUDA vs Triton execution mapping

```mermaid
flowchart TB
  subgraph CUDA["CUDA C++ (explicit)"]
    g1["grid of thread blocks"] --> b1["block = warps of 32 threads"]
    b1 --> t1["thread: index math, smem tiles,<br/>__syncthreads, registers, shuffles"]
  end
  subgraph Triton["Triton (block-level)"]
    g2["grid of programs (tl.program_id)"] --> p2["program = one tile op on tensors<br/>(tl.load masks, tl.dot)"]
    p2 --> c2["compiler: layouts, smem staging,<br/>pipelining (num_stages), num_warps"]
  end
```

## Validation / benchmark / profiling workflow

```mermaid
flowchart LR
  S[workload spec] --> R[reference fp64/fp32] --> K[kernel] --> V{assert_close<br/>per-op tolerance}
  V -- pass --> B[benchmark: CUDA events,<br/>warmup, stats → JSONL]
  B --> P[profile: nsys timeline,<br/>ncu counters, torch.profiler]
  P --> A[roofline + report] --> O[optimization decision] --> K
```

See `docs/decisions/` for recorded design decisions.
