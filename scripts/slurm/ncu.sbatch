#!/bin/bash
#SBATCH -J kf-ncu
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Override at submit time, e.g.: remote.sh submit scripts/slurm/ncu.sbatch -t 02:00:00 --mem=64G --constraint=ampere
# Optional env: KF_QUICK=1 (small sweep), KF_GIT_SHA=<sha> (rsync'd copy has no .git; pass --export=ALL,KF_GIT_SHA=...)
if [ -n "${KF_ENVSETUP:-}" ]; then eval "$KF_ENVSETUP"; else source "${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/env.sh"; fi
source scripts/slurm/common.sh
kf profile --operator matmul --backend cuda --variant naive --tool nsight-compute --shape 1024 --dtype fp32 --kernel-regex matmul --launch-skip 1 --launch-count 1
python scripts/profiling/torch_profile.py --backends reference,torch,cuda,triton
python - <<PY
from kernelforge.profiling import ncu
d = ncu.discover()
print("ncu", d["version"], "sections:", len(d["sections"]), d["sections"][:12], "metrics:", len(d["metrics"] or []))
PY
