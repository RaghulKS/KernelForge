#!/bin/bash
# Fallback environment for the sbatch scripts when remote.sh did not export KF_ENVSETUP.
# Needs KF_VENV (venv with torch+triton). KF_REMOTE_DIR defaults to the submit directory (the repo checkout).
KF_REMOTE_DIR="${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
KF_VENV="${KF_VENV:-${VIRTUAL_ENV:-}}"
: "${KF_VENV:?set KF_VENV to the virtualenv used for KernelForge (e.g. export KF_VENV=/scratch/<netid>/kernelforge/.venv)}"
cd "$KF_REMOTE_DIR" || exit 1
module load cuda/12.8.1 >/dev/null 2>&1
# shellcheck disable=SC1091
source "$KF_VENV/bin/activate"
export PYTHONPATH="$KF_REMOTE_DIR/src" TORCH_EXTENSIONS_DIR="$KF_REMOTE_DIR/.kf/torch_ext" \
  TRITON_CACHE_DIR="$KF_REMOTE_DIR/.kf/triton" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
