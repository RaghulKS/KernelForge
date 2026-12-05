"""Run metadata attached to every result row. Deliberately excludes hostnames, usernames and filesystem paths."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

from .. import hardware as hw

_PATH = re.compile(r"(?:[A-Za-z]:)?(?:[\\/][\w.\-+@]+){2,}")


def scrub(text: str) -> str:
    """Replace absolute filesystem paths (which can embed user names / cluster layout) by <path>/basename."""
    return _PATH.sub(lambda m: "<path>/" + re.split(r"[\\/]", m.group(0))[-1], text)


def repo_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


def results_root() -> Path:
    return Path(os.environ.get("KF_RESULTS_DIR") or repo_root() / "benchmarks" / "results")


def git_info() -> dict:
    """Short SHA + dirty flag. Falls back to $KF_GIT_SHA (the rsync'd Amarel copy has no .git)."""
    sha = os.environ.get("KF_GIT_SHA") or None
    dirty = None
    try:
        root = repo_root()
        if (root / ".git").exists():
            sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                                 timeout=10, check=True).stdout.strip() or sha
            dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
                                        timeout=10, check=True).stdout.strip())
    except Exception:
        pass
    return {"git_sha": sha or "unknown", "git_dirty": dirty}


def tf32_flags() -> dict:
    try:
        import torch

        return {"matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "float32_matmul_precision": torch.get_float32_matmul_precision()}
    except Exception:
        return {}


def new_run_id() -> str:
    # job id suffix: concurrent SLURM jobs starting in the same second must not share a result file
    job = os.environ.get("SLURM_JOB_ID")
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + (f"-j{job}" if job else "")


def run_metadata(run_id: str | None = None) -> dict:
    """Constants for a whole run (computed once)."""
    dev = hw.device_info(use_binary=False)
    peaks = hw.lookup_peaks(dev["name"]) if dev else None
    v = hw.versions()
    return {
        "run_id": run_id or new_run_id(), **git_info(),
        "gpu": dev["name"] if dev else None, "gpu_slug": hw.gpu_slug(dev["name"] if dev else None),
        "cc": dev["cc"] if dev else None, "sm_count": dev["sm_count"] if dev else None,
        "peaks": peaks.to_dict() if peaks else None,
        "versions": {k: v[k] for k in ("python", "torch", "torch_cuda", "triton", "driver", "nvcc") if k in v},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


def row_metadata(const: dict, clocks_before: dict | None, clocks_after: dict | None) -> dict:
    return {**const, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tf32": tf32_flags(),
            "clocks_before": clocks_before, "clocks_after": clocks_after}
