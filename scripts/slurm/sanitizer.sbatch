#!/bin/bash
#SBATCH -J kf-sanitizer
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
# Override at submit time, e.g.: remote.sh submit scripts/slurm/sanitizer.sbatch -t 02:00:00 --mem=64G --constraint=ampere
# Optional env: KF_QUICK=1 (small sweep), KF_GIT_SHA=<sha> (rsync'd copy has no .git; pass --export=ALL,KF_GIT_SHA=...)
if [ -n "${KF_ENVSETUP:-}" ]; then eval "$KF_ENVSETUP"; else source "${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/env.sh"; fi
source scripts/slurm/common.sh
# Native CUDA ops: every kernel once on small/odd shapes (scripts/profiling/sanitize_cuda.py), plus the C++ pipeline binary.
python -c "import kernelforge.ops.cuda as c; c.ext()"   # build outside the sanitizer
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
BIN="$(ls build/microbench/pipeline 2>/dev/null || true)"
for tool in memcheck racecheck synccheck initcheck; do
  echo "== compute-sanitizer $tool (kernelforge ops)"
  compute-sanitizer --tool $tool --error-exitcode 99 python scripts/profiling/sanitize_cuda.py 2>&1 | grep -E "SUMMARY|^=+ (Invalid|Race|Barrier|Uninit)" | head -n 20
  if [ -n "$BIN" ]; then
    echo "== compute-sanitizer $tool (pipeline binary)"
    compute-sanitizer --tool $tool --error-exitcode 99 "$BIN" --quick --mode all 2>&1 | grep -E "SUMMARY" | head -n 5
  fi
done
