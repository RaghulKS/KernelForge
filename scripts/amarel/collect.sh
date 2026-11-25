#!/usr/bin/env bash
# Fetch results, traces and logs from Amarel into this checkout (read-only on the cluster side).
#   scripts/amarel/collect.sh [--all]
# By default large binary artifacts (.nsys-rep, .ncu-rep, .sqlite, gzipped chrome traces, benchmarks/traces/raw) are
# skipped; --all includes them (they are gitignored anyway). Uses the same config as remote.sh (scripts/amarel/.env).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
[[ -f "$HERE/.env" ]] && source "$HERE/.env"
: "${KF_SSH_HOST:=amarel}" "${KF_SSH_SOCK:=$HOME/.ssh/cm-amarel}"
: "${KF_REMOTE_DIR:?set KF_REMOTE_DIR in scripts/amarel/.env}"
EXCL=(--exclude '*.nsys-rep' --exclude '*.ncu-rep' --exclude '*.sqlite' --exclude '*.qdstrm' --exclude '*.json.gz'
      --exclude 'raw/')
[[ "${1:-}" == "--all" ]] && EXCL=()
RS=(rsync -az "${EXCL[@]}" -e "ssh -S $KF_SSH_SOCK -o BatchMode=yes")
mkdir -p "$ROOT/benchmarks/results" "$ROOT/benchmarks/traces" "$ROOT/logs"
"${RS[@]}" "$KF_SSH_HOST:$KF_REMOTE_DIR/benchmarks/results/" "$ROOT/benchmarks/results/"
"${RS[@]}" "$KF_SSH_HOST:$KF_REMOTE_DIR/benchmarks/traces/" "$ROOT/benchmarks/traces/" || true
"${RS[@]}" "$KF_SSH_HOST:$KF_REMOTE_DIR/logs/" "$ROOT/logs/" || true
echo "collected results, traces and logs into $ROOT (see git status before committing)"
