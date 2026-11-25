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
python -c "from kernelforge.benchmarking import microbench; print(microbench.build())"
for tool in memcheck racecheck synccheck; do
  echo "== compute-sanitizer $tool"
  compute-sanitizer --tool $tool --error-exitcode 99 build/microbench/pipeline --quick --mode all 2>&1 | tail -n 5
  compute-sanitizer --tool $tool --error-exitcode 99 python -m kernelforge.profiling.op_target --op matmul --backend cuda --variant naive --shape 256 2>&1 | tail -n 5
done
