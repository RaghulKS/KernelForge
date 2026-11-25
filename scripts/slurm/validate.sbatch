#!/bin/bash
#SBATCH -J kf-validate
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Override at submit time, e.g.: remote.sh submit scripts/slurm/validate.sbatch -t 02:00:00 --mem=64G --constraint=ampere
# Optional env: KF_QUICK=1 (small sweep), KF_GIT_SHA=<sha> (rsync'd copy has no .git; pass --export=ALL,KF_GIT_SHA=...)
if [ -n "${KF_ENVSETUP:-}" ]; then eval "$KF_ENVSETUP"; else source "${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/env.sh"; fi
source scripts/slurm/common.sh
python -m pytest tests/ -q -m "not slow" -p no:cacheprovider 2>&1 | tail -n 40
for be in cuda triton; do kf validate --operator all --backend $be $QUICK_FLAG; done
