#!/usr/bin/env bash
# Build (CMake) and run every microbenchmark, writing one <outdir>/<tag>-<bench>.jsonl per binary.
#   csrc/microbench/run_all.sh [--quick] [--outdir DIR] [--tag TAG] [--arch 89] [--only "devinfo copy"] [-- extra args for every binary]
# Defaults: outdir=benchmarks/results/microbench, tag=job$SLURM_JOB_ID (or jobN/local), arch=$CUDAARCHS or 89. Run it on a GPU node, not the login node.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/benchmarks/results/microbench"; TAG="job${SLURM_JOB_ID:-local}"; ARCH="${CUDAARCHS:-89}"; QUICK=""; ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --quick) QUICK="--quick" ;;
    --outdir) OUT="$2"; shift ;;
    --tag) TAG="$2"; shift ;;
    --arch) ARCH="$2"; shift ;;
    --only) ONLY="$2"; shift ;;
    --) shift; break ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
BUILD="$ROOT/build/microbench"
# Compute nodes may not have cmake on PATH by default (Lmod module on Amarel).
command -v cmake >/dev/null 2>&1 || module load cmake >/dev/null 2>&1 || true
cmake -S "$ROOT/csrc/microbench" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$ARCH" >&2
cmake --build "$BUILD" -j"$(nproc)" >&2
mkdir -p "$OUT"
for b in devinfo vector_add copy strided coalescing reductions launch_overhead transfers pipeline; do
  [[ -n "$ONLY" && " $ONLY " != *" $b "* ]] && continue
  echo "[run_all] $b" >&2
  "$BUILD/$b" $QUICK "$@" > "$OUT/$TAG-$b.jsonl"
done
echo "[run_all] wrote $OUT/$TAG-*.jsonl" >&2
