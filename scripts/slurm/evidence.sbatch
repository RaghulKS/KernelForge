#!/bin/bash
#SBATCH -J kf-evidence
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Compiler / machine-code / occupancy evidence + integration demo (no hardware counters needed):
# ptxas register/smem/spill report, SASS opcode counts, CUDA occupancy API report, naive-vs-tiled experiment,
# Triton IR dump, Transformer block demo, cuBLAS reduced-precision experiment, CUDA GEMM pipeline stage sweep.
if [ -n "${KF_ENVSETUP:-}" ]; then eval "$KF_ENVSETUP"; else source "${KF_REMOTE_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/scripts/slurm/env.sh"; fi
source scripts/slurm/common.sh
GPU=$(python -c "import torch;print(torch.cuda.get_device_name().replace('NVIDIA ','').lower().replace(' ','-'))")
mkdir -p benchmarks/traces/ptxas benchmarks/results/optimization benchmarks/results/integration benchmarks/results/experiments
export TORCH_EXTENSIONS_DIR="$TORCH_EXTENSIONS_DIR-evidence"  # private cache: the rebuild below must not race other jobs
echo "== ptxas"; rm -rf "$TORCH_EXTENSIONS_DIR/kernelforge_C"
KF_PTXAS_VERBOSE=1 python -c "import kernelforge.ops.cuda as c; c.ext()" 2>&1 | grep -E "ptxas info|Compiling entry|spill" > "benchmarks/traces/ptxas/$GPU.txt"; wc -l "benchmarks/traces/ptxas/$GPU.txt"
echo "== sass";        python scripts/profiling/sass_counts.py
echo "== occupancy";   python scripts/profiling/occupancy_report.py
echo "== tiled";       python scripts/profiling/tiled_experiment.py --jsonl "benchmarks/results/optimization/tiled_experiment_$GPU.jsonl"
echo "== gemm stages"; python scripts/profiling/bench_cuda_opt.py matmul --dtypes fp16,bf16 --stages --jsonl "benchmarks/results/optimization/matmul_$GPU.jsonl"
echo "== norm vec";    python scripts/profiling/bench_cuda_opt.py norm --dtypes bf16,fp16,fp32 --jsonl "benchmarks/results/optimization/norm_$GPU.jsonl" | tail -5
echo "== triton ir";   python scripts/profiling/dump_triton_ir.py --stages ttgir,ptx 2>&1 | tail -5
echo "== cublas";      python scripts/experiments/cublas_reduced_precision.py | tail -1 > "benchmarks/results/experiments/cublas_reduced_precision_$GPU.json"
echo "== demo"
for be in cuda triton; do for dt in bf16 fp16 fp32; do
  python examples/transformer_block.py --backend $be --dtype $dt | sed "s/^/$be $dt | /"
done; done | tee "benchmarks/results/integration/transformer_block_$GPU.txt"
echo "== torch profiler"; python scripts/profiling/torch_profile.py 2>&1 | tail -8
