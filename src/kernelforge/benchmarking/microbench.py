"""Build (CMake) and run the standalone CUDA microbenchmarks in csrc/microbench, collecting their JSON lines.

Each binary prints one JSON object per measurement on stdout; this module adds run metadata and writes
benchmarks/results/microbench/<gpu-slug>-<run_id>-<bench>.jsonl. Build failures and binary failures are recorded
as rows (status "error") instead of raising.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from .. import hardware as hw
from .metadata import repo_root, row_metadata, run_metadata
from .results import ResultWriter

BENCHES = ("devinfo", "vector_add", "copy", "strided", "coalescing", "reductions", "launch_overhead", "transfers",
           "pipeline")


def cuda_arch() -> str:
    """CMAKE_CUDA_ARCHITECTURES for this GPU: $CUDAARCHS, else the current device's cc (8.9 -> 89), else 89."""
    if os.environ.get("CUDAARCHS"):
        return os.environ["CUDAARCHS"]
    dev = hw.device_info(use_binary=False)
    return dev["cc"].replace(".", "") if dev else "89"


def build(build_dir: Path | None = None, arch: str | None = None, log=print) -> tuple[Path | None, str | None]:
    """cmake configure + build. Returns (build_dir, None) or (None, error message)."""
    root = repo_root()
    src, bdir = root / "csrc" / "microbench", build_dir or root / "build" / "microbench"
    if not shutil.which("cmake"):
        return None, "cmake not found on PATH (on Amarel: `module load cmake`)"
    if not shutil.which("nvcc"):
        return None, "nvcc not found on PATH (on Amarel: `module load cuda/12.8.1`)"
    for cmd in (["cmake", "-S", str(src), "-B", str(bdir), "-DCMAKE_BUILD_TYPE=Release",
                 f"-DCMAKE_CUDA_ARCHITECTURES={arch or cuda_arch()}"],
                ["cmake", "--build", str(bdir), "-j", str(os.cpu_count() or 4)]):
        log("[microbench] " + " ".join(cmd[:3]))
        rc, out, err = hw.run(cmd, timeout=900)
        if rc != 0:
            return None, f"{' '.join(cmd[:2])} failed (rc={rc}): {(err or out)[-600:]}"
    return bdir, None


def run_microbench(quick: bool = False, only: list[str] | None = None, run_id: str | None = None, out_root=None,
                   log=print, arch: str | None = None, **_ignored) -> str:
    if not hw.has_cuda():
        raise RuntimeError("microbench suite requires a CUDA GPU")
    const = run_metadata(run_id)
    bdir, err = build(arch=arch, log=log)
    root = Path(out_root) if out_root else None
    written = []
    for bench in (only or BENCHES):
        w = ResultWriter("microbench", const["gpu_slug"], const["run_id"], root, tag=f"-{bench}")
        before = hw.snapshot()
        if bdir is None:
            w.write({"suite": "microbench", "bench": bench, "variant": "build", "status": "error",
                     "message": err, "meta": row_metadata(const, before, None)})
            w.close()
            continue
        exe = bdir / bench
        t0 = time.perf_counter()
        try:
            p = subprocess.run([str(exe)] + (["--quick"] if quick else []), capture_output=True, text=True,
                               timeout=900, check=False)
            rc, out, errtxt = p.returncode, p.stdout, p.stderr
        except Exception as e:
            rc, out, errtxt = 1, "", f"{type(e).__name__}: {e}"
        n = 0
        for ln in out.splitlines():
            try:
                row = json.loads(ln)
            except ValueError:
                continue
            row.update(suite="microbench", status="ok", message=None, impl=f"{row.get('bench')}:{row.get('variant')}")
            row["meta"] = row_metadata(const, before, None)
            w.write(row)
            n += 1
        if rc != 0 or n == 0:
            w.write({"suite": "microbench", "bench": bench, "variant": "run", "status": "error",
                     "message": f"rc={rc}: {errtxt[-400:]}", "meta": row_metadata(const, before, hw.snapshot())})
        log(f"[microbench] {bench}: {n} rows in {time.perf_counter() - t0:.1f}s (rc={rc})")
        w.close()
        written.append(str(w.path))
    return str(Path(written[0]).parent) if written else ""
