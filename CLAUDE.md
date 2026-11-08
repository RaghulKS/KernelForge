# KernelForge — agent notes

CUDA C++ / Triton kernel library + performance lab. Package in `src/kernelforge`, native code in `csrc/`.

## Conventions (all backends)
- Public API: `kernelforge.<op>(..., backend="reference"|"cuda"|"triton"|"auto")`; `kernelforge.last_backend()` reports what ran (`cuda:<variant>`).
- No silent fallback. Unsupported input -> `kernelforge.UnsupportedError` (from `_validate.py`).
- Layouts: row-major contiguous; normalization ops reduce over the last dim; attention q/k/v are `(B,H,N,D)`, equal N.
- Dtypes fp32/fp16/bf16; accumulate in fp32; output dtype == input dtype.
- Forward-only ops call `check_no_grad`. Ops with backward: `rms_norm` (cuda, triton), `matmul` (cuda, triton).
- Validation: `kernelforge.validation.assert_close(out, ref, op, backend, k=K)`; reference = `ops.reference.<op>(..., upcast=True)`. Do NOT loosen tolerances in `validation.py` to pass.
- CUDA kernels: launch on `at::cuda::getCurrentCUDAStream()`, `OptionalCUDAGuard`, `KF_LAUNCH_CHECK()`. Declare host fns in `csrc/ops.h`, bind in `csrc/bindings.cpp`.
- Tests: `tests/unit` (CPU), `tests/cuda` (`pytestmark = pytest.mark.cuda`), `tests/triton_kernels` (`pytest.mark.triton`).

## Running on Amarel (from WSL Ubuntu, SSH ControlMaster socket ~/.ssh/cm-amarel)
- `scripts/amarel/remote.sh gpu "<cmd>" [sbatch args]` — rsync + run on 1 GPU via `sbatch --wait`, prints log tail.
- `scripts/amarel/remote.sh submit scripts/slurm/<x>.sbatch` — async job; then `remote.sh fetch results/`.
- Env: `/scratch/<netid>/kernelforge/.venv` (torch 2.11.0+cu128, triton 3.6.0), `module load cuda/12.8.1` (nvcc, nsys, ncu, compute-sanitizer). Default GPU: L40S sm_89.
- Never run GPU work on the login node.

## State
Progress/decisions: `docs/progress.md`, `docs/decisions/`. Local scratch state: `.kf/` (gitignored).
Commits: author RaghulKS only, no co-author trailers.
