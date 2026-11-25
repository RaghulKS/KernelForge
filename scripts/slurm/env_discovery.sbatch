#!/bin/bash
#SBATCH -J kf-env_discovery
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:10:00
#SBATCH -o logs/%x-%j.out
# Override at submit time, e.g.: remote.sh submit scripts/slurm/env_discovery.sbatch -t 02:00:00 --mem=64G --constraint=ampere
# Optional env: KF_QUICK=1 (small sweep), KF_GIT_SHA=<sha> (rsync'd copy has no .git; pass --export=ALL,KF_GIT_SHA=...)
if [ -n "${KF_ENVSETUP:-}" ]; then eval "$KF_ENVSETUP"; else source "${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/env.sh"; fi
source scripts/slurm/common.sh
python -m kernelforge.cli doctor
mkdir -p benchmarks/results/env
python -m kernelforge.cli doctor --json > "benchmarks/results/env/job${SLURM_JOB_ID:-local}.json"
nvidia-smi -q | sed -n "1,60p" >> "logs/env-${SLURM_JOB_ID:-local}.nvsmi.txt"
nvcc --version; nsys --version; ncu --version; compute-sanitizer --version; cmake --version | head -1
