#!/usr/bin/env bash
# Thin wrapper for driving Amarel from a workstation that already has an authenticated SSH
# ControlMaster socket (no credentials are handled here).
#
#   scripts/amarel/remote.sh sync                 # rsync repo -> $KF_REMOTE_DIR
#   scripts/amarel/remote.sh exec 'cmd'           # run cmd in $KF_REMOTE_DIR on the login node (no GPU work!)
#   scripts/amarel/remote.sh gpu  'cmd' [sbatch-args...]  # sync, then run cmd on a GPU node via sbatch --wait
#   scripts/amarel/remote.sh submit script.sbatch [args]  # sync, then sbatch (returns job id)
#   scripts/amarel/remote.sh fetch [subdir]       # rsync remote benchmarks/ (or subdir) back
#
# Configuration (scripts/amarel/.env, gitignored): KF_SSH_HOST, KF_SSH_SOCK, KF_REMOTE_DIR, KF_VENV
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
[[ -f "$HERE/.env" ]] && source "$HERE/.env"
: "${KF_SSH_HOST:=amarel}" "${KF_SSH_SOCK:=$HOME/.ssh/cm-amarel}"
: "${KF_REMOTE_DIR:?set KF_REMOTE_DIR in scripts/amarel/.env}" "${KF_VENV:=$KF_REMOTE_DIR/.venv}"
SSH=(ssh -S "$KF_SSH_SOCK" -o BatchMode=yes "$KF_SSH_HOST")

sync() {
  rsync -az --delete -e "ssh -S $KF_SSH_SOCK -o BatchMode=yes" \
    --exclude .git --exclude .venv --exclude '__pycache__' --exclude 'benchmarks/results' \
    --exclude 'benchmarks/traces' --exclude 'logs' --exclude '.kf' --exclude private --exclude-from "$ROOT/.git/info/exclude" \
    --exclude '.env' "$ROOT/" "$KF_SSH_HOST:$KF_REMOTE_DIR/"
}

ENVSETUP="cd $KF_REMOTE_DIR && module load cuda/12.8.1 >/dev/null 2>&1; source $KF_VENV/bin/activate; \
export PYTHONPATH=$KF_REMOTE_DIR/src TORCH_EXTENSIONS_DIR=$KF_REMOTE_DIR/.kf/torch_ext \
TRITON_CACHE_DIR=$KF_REMOTE_DIR/.kf/triton TORCH_CUDA_ARCH_LIST=\${TORCH_CUDA_ARCH_LIST:-8.9}"

cmd="${1:-}"; shift || true
case "$cmd" in
  sync) sync ;;
  exec) "${SSH[@]}" "$ENVSETUP; $1" ;;
  gpu)
    sync
    body="$1"; shift
    printf '#!/bin/bash\n%s\n%s\n' "$ENVSETUP" "$body" | "${SSH[@]}" "mkdir -p $KF_REMOTE_DIR/logs && cat > $KF_REMOTE_DIR/logs/adhoc.sh"
    "${SSH[@]}" "cd $KF_REMOTE_DIR && sbatch --wait --parsable -p gpu --gres=gpu:1 -c 4 --mem=24G -t 00:30:00 \
      -o logs/adhoc-%j.out ${*:-} logs/adhoc.sh >/tmp/kf_job.\$\$ ; rc=\$?; j=\$(cat /tmp/kf_job.\$\$); \
      echo \"[job \$j rc=\$rc]\"; for i in \$(seq 30); do [ -s logs/adhoc-\$j.out ] && break; sleep 2; done; sleep 3; tail -c 20000 logs/adhoc-\$j.out; exit \$rc"
    ;;
  submit)
    sync
    s="$1"; shift
    "${SSH[@]}" "cd $KF_REMOTE_DIR && mkdir -p logs && KF_ENVSETUP='$ENVSETUP' sbatch --parsable --export=ALL ${*:-} $s"
    ;;
  fetch)
    rsync -az -e "ssh -S $KF_SSH_SOCK -o BatchMode=yes" "$KF_SSH_HOST:$KF_REMOTE_DIR/benchmarks/${1:-}" "$ROOT/benchmarks/${1:-}"
    ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
