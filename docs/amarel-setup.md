# Running on Rutgers Amarel

Everything GPU-related runs on compute nodes through Slurm (never on the login node). Hostnames, accounts and net IDs are
**not** committed: they live in `scripts/amarel/.env` (gitignored) or the environment.

## One-time
1. Authenticate an SSH ControlMaster socket from WSL (`~/.ssh/cm-amarel`); `remote.sh` only reuses it.
2. Create a venv with a CUDA 12.8 PyTorch build, `triton`, `ninja`, `pytest` (see `docs/progress.md` for the tested versions:
   torch 2.11.0+cu128, triton 3.6.0). `module load cuda/12.8.1` provides nvcc, nsys, ncu, compute-sanitizer; cmake needs `module load cmake`
   (the scripts do it).
3. `scripts/amarel/.env`: `KF_REMOTE_DIR=/scratch/<netid>/<checkout>`, `KF_VENV=/scratch/<netid>/<venv>`.

## Interactive-style run (rsync + `sbatch --wait`, log tail printed)
```
scripts/amarel/remote.sh gpu "bash scripts/slurm/bench_matmul.sbatch" -t 00:45:00
scripts/amarel/remote.sh fetch results/          # pull benchmarks/results back
```
Avoid `$` inside the quoted command when it passes through `wsl bash -lc` (it is expanded one shell too early); put logic in a script.

## Batch run
`remote.sh submit scripts/slurm/<name>.sbatch [sbatch args]` exports `KF_ENVSETUP` (cd, module load, venv, `PYTHONPATH`, cache dirs).
Every script starts with `eval "$KF_ENVSETUP"` and falls back to `scripts/slurm/env.sh` (needs `KF_VENV`, optional `KF_REMOTE_DIR`).
Defaults `-p gpu --gres=gpu:1 -c 8 --mem=32G`; override on the command line (`-t`, `--mem`, `--constraint=ampere`, ...).
`scripts/slurm/common.sh` detects the node's compute capability, rebuilds the extension for it
(`TORCH_CUDA_ARCH_LIST`, `CUDAARCHS`) and uses a per-architecture `TORCH_EXTENSIONS_DIR`.

| script | purpose |
|---|---|
| `env_discovery.sbatch` | `kernelforge doctor --json`, tool versions -> `benchmarks/results/env/` |
| `build_smoke.sbatch` | `kernelforge build --ptxas`, CUDA matmul validation + tiny benchmark |
| `validate.sbatch` | `pytest tests/` then `kernelforge validate --operator all` for cuda and triton |
| `bench_{matmul,normalization,attention,transfers}.sbatch` | one suite each (`KF_QUICK=1` for the small sweep) |
| `microbench.sbatch` | CMake build + all CUDA microbenchmarks |
| `nsys.sbatch`, `ncu.sbatch`, `sanitizer.sbatch` | Nsight Systems, Nsight Compute + torch profiler, compute-sanitizer |
| `cross_arch.sh <suite>` | submits the suite with `--constraint` ampere / volta / adalovelace |

The rsync'd copy has no `.git`; pass `--export=ALL,KF_GIT_SHA=$(git rev-parse --short HEAD)` (or `export KF_GIT_SHA=...` inside an
ad-hoc command) so rows carry the commit. `scripts/amarel/collect.sh [--all]` fetches results, traces and logs
(large binaries such as `.nsys-rep`, `.ncu-rep` and gzipped chrome traces are skipped unless `--all`).
Commit only small CSV/JSON/JSONL artifacts; `.gitignore` already excludes the binary traces.

## Caveats seen on Amarel
- `nvidia-smi` inside a `gres=gpu:1` job lists every GPU on the node; the harness selects the right one by UUID.
- First `kernelforge.ops.cuda.ext()` call JIT-compiles (~1 min); it is reported as `first_call_ms`, not steady state.
- Node-local ncu access to hardware counters depends on admin settings; a refusal is recorded as `permission_denied` (see `profiling.md`).
