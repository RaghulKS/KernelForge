#!/bin/bash
# Sourced by every sbatch script AFTER the environment is set up (cwd = repo root).
# - detects the GPU architecture of THIS node (jobs may land on ampere/volta/adalovelace) and rebuilds for it
# - keeps a per-architecture torch extension cache so concurrent jobs on different GPUs never share a .so
# - provides kf(), a module-run wrapper that works without `pip install -e .`
mkdir -p logs benchmarks/results benchmarks/traces/raw
CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
if [ -n "$CC" ]; then
  export TORCH_CUDA_ARCH_LIST="$CC" CUDAARCHS="${CC/./}"
  export TORCH_EXTENSIONS_DIR="$PWD/.kf/torch_ext_sm${CC/./}"
fi
command -v cmake >/dev/null 2>&1 || module load cmake >/dev/null 2>&1 || true
kf() { python -m kernelforge.cli "$@"; }
export -f kf 2>/dev/null || true
echo "[kf] job=${SLURM_JOB_ID:-local} node_arch=sm_${CC/./} sha=${KF_GIT_SHA:-unknown} quick=${KF_QUICK:-0}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | head -1
QUICK_FLAG=""; [ "${KF_QUICK:-0}" = "1" ] && QUICK_FLAG="--quick"
