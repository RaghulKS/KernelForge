#!/bin/bash
# Submit one suite to every GPU architecture available on the cluster (one job per --constraint).
#   KF_VENV=/scratch/<netid>/kernelforge/.venv bash scripts/slurm/cross_arch.sh <suite> [extra sbatch args]
# suite: matmul | normalization | attention | transfers | microbench | validate
# Constraints are the Slurm node features of the gpu partition: ampere (A100/A40), volta (V100), adalovelace (L40S).
# Env: KF_ARCHS="ampere volta adalovelace" to change the list, KF_QUICK=1 for small sweeps, KF_GIT_SHA for metadata.
# Each job builds for its own node architecture (scripts/slurm/common.sh), so results land in
# benchmarks/results/<suite>/<gpu-slug>-<run_id>.jsonl with the GPU name inside every row.
set -euo pipefail
suite="${1:?usage: cross_arch.sh <suite> [sbatch args]}"; shift || true
case "$suite" in matmul|normalization|attention|transfers) script="bench_$suite";; microbench|validate) script="$suite";;
  *) echo "unknown suite $suite" >&2; exit 2;; esac
cd "$(dirname "$0")/../.."
for arch in ${KF_ARCHS:-ampere volta adalovelace}; do
  jid=$(sbatch --parsable --export=ALL --constraint="$arch" -J "kf-$suite-$arch" "$@" "scripts/slurm/$script.sbatch")
  echo "submitted $suite on $arch: job $jid"
done
