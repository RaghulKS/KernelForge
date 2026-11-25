"""PyTorch-profiler comparison of the transformer-block workload across backends.

For each backend: warm up (a failing op is recorded as the backend's failure -- no substitution), then profile a few
iterations with CPU+CUDA activities, record_shapes, profile_memory, with_stack. Outputs per backend in out_dir:
  torch-<backend>.trace.json.gz  chrome trace (open in chrome://tracing or Perfetto; large, gitignored)
  torch-<backend>.keyavg.txt     key_averages table sorted by CUDA time
  torch-profile.json             summary (per-region CUDA time, failures, versions)
Profiler overhead inflates times: these are NOT latency benchmarks.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

from .. import hardware as hw
from ..benchmarking.metadata import repo_root, run_metadata, scrub
from .workload import Block


def profile_callable(fn, tag: str, out_dir: Path, iters: int, warmup: int = 2) -> dict:
    """Profile `fn()` for `iters` iterations. A raised exception is recorded, never propagated."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    res: dict = {"tag": tag}
    try:
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True,
                         profile_memory=True, with_stack=True) as prof:
                for _ in range(iters):
                    fn()
                torch.cuda.synchronize()
    except Exception as e:
        res.update(status="error", message=scrub(f"{type(e).__name__}: {str(e)[:400]}"))
        return res
    raw = out_dir / f"{tag}.trace.json"
    prof.export_chrome_trace(str(raw))
    with open(raw, "rb") as f_in, gzip.open(f"{raw}.gz", "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    raw.unlink()
    avgs = prof.key_averages()
    (out_dir / f"{tag}.keyavg.txt").write_text(
        avgs.table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=60), encoding="utf-8")
    regions = {}
    for a in avgs:
        if a.key.startswith(("kf:", "torch:")):
            tot = getattr(a, "device_time_total", None)
            tot = getattr(a, "cuda_time_total", 0) if tot is None else tot
            # a record_function range yields a CPU-side and a device-side entry with the same key: keep the larger
            prev = regions.get(a.key, {"cuda_time_total_us": 0, "cpu_time_total_us": 0})
            regions[a.key] = {"calls": a.count, "cuda_time_total_us": max(tot, prev["cuda_time_total_us"]),
                              "cpu_time_total_us": max(a.cpu_time_total, prev["cpu_time_total_us"])}
    res.update(status="ok", iters=iters, regions=regions, trace=f"{tag}.trace.json.gz",
               peak_mem_bytes=torch.cuda.max_memory_allocated())
    return res


def profile_backend(blk: Block, x, backend: str, out_dir: Path, iters: int) -> dict:
    r = profile_callable(lambda: blk.forward(x, backend), f"torch-{backend}", out_dir, iters)
    r["backend"] = backend
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="reference,torch,cuda,triton")
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", default=None, help="output dir (default benchmarks/traces/torch)")
    a = ap.parse_args(argv)
    if not hw.has_cuda():
        print("torch_profile: no CUDA device; the PyTorch profiler workload needs a GPU")
        return 2
    out = Path(a.out) if a.out else repo_root() / "benchmarks" / "traces" / "torch"
    out.mkdir(parents=True, exist_ok=True)
    blk = Block(a.d_model, a.heads, int(a.d_model * 2.75) // 64 * 64, a.dtype)
    x = blk.inputs(a.batch, a.seq)
    meta = run_metadata()
    results = [profile_backend(blk, x, be.strip(), out, a.iters) for be in a.backends.split(",")]
    for r in results:
        print(f"[torch_profile] {r['backend']}: {r['status']} {r.get('message', '')}")
    summary = {"note": "profiler overhead inflates timings; not a latency benchmark",
               "config": {"batch": a.batch, "seq": a.seq, "d_model": a.d_model, "heads": a.heads, "dtype": a.dtype,
                          "iters": a.iters},
               "meta": {k: meta[k] for k in ("run_id", "git_sha", "gpu", "versions", "slurm_job_id")},
               "backends": results}
    (out / "torch-profile.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if any(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
