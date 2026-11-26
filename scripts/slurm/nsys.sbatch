#!/bin/bash
#SBATCH -J kf-nsys
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Override at submit time, e.g.: remote.sh submit scripts/slurm/nsys.sbatch -t 02:00:00 --mem=64G --constraint=ampere
# Optional env: KF_QUICK=1 (small sweep), KF_GIT_SHA=<sha> (rsync'd copy has no .git; pass --export=ALL,KF_GIT_SHA=...)
if [ -n "${KF_ENVSETUP:-}" ]; then eval "$KF_ENVSETUP"; else source "${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/env.sh"; fi
source scripts/slurm/common.sh
python -c "from kernelforge.benchmarking import microbench; print(microbench.build())"
for mode in sync_pageable async_single_stream multi_stream; do
  kf profile --suite transfers --tool nsight-systems --args "--mode $mode"
done
for be in torch cuda triton; do
python - <<PY
from pathlib import Path
from kernelforge.profiling import nsys
r = nsys.run_profile(["python", "scripts/profiling/workload.py", "--backend", "$be", "--iters", "3"],
                     Path("benchmarks/traces/nsys"), "workload-$be")
print({k: v for k, v in r.items() if k != "csv"})
PY
done
