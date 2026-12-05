#!/bin/bash
#SBATCH -J kf-demo
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
# Transformer block integration demo (examples/transformer_block.py) for both backends and all dtypes.
if [ -n "${KF_ENVSETUP:-}" ]; then eval "$KF_ENVSETUP"; else source "${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/env.sh"; fi
source scripts/slurm/common.sh
GPU=$(python -c "import torch;print(torch.cuda.get_device_name().replace('NVIDIA ','').lower().replace(' ','-'))")
mkdir -p benchmarks/results/integration
for be in cuda triton; do for dt in bf16 fp16 fp32; do
  python examples/transformer_block.py --backend $be --dtype $dt | sed "s/^/$be $dt | /"
done; done | tee "benchmarks/results/integration/transformer_block_$GPU-job$SLURM_JOB_ID.txt"
[ -n "${KF_PYTEST:-}" ] && python -m pytest -q -p no:cacheprovider $KF_PYTEST 2>&1 | tail -5
