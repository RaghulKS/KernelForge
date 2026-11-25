"""Nsight Systems wrapper and timeline analysis.

`nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true` -> .nsys-rep, then `nsys stats` CSV exports
(kernel summary, memcpy time summary, CUDA API summary, GPU trace). The GPU-trace CSV is parsed to compute how much
copy time overlaps kernel time (interval intersection) as timeline evidence for stream/pipeline experiments.
"""

from __future__ import annotations

import csv
import glob
import io
from dataclasses import dataclass
from pathlib import Path

from .. import hardware as hw

STATS_REPORTS = ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum", "cuda_api_sum")


def profile_cmd(cmd: list[str], out_base: Path, extra: list[str] | None = None) -> list[str]:
    return ["nsys", "profile", "--trace=cuda,nvtx,osrt", "--cuda-memory-usage=true", "--force-overwrite=true",
            "-o", str(out_base), *(extra or []), *cmd]


def stats_cmd(rep: Path, reports: tuple[str, ...] | str, out_base: Path) -> list[str]:
    r = reports if isinstance(reports, str) else ",".join(reports)
    return ["nsys", "stats", "--report", r, "--format", "csv", "--force-export=true", "--force-overwrite=true",
            "--output", str(out_base), str(rep)]


def run_profile(cmd: list[str], out_dir: Path, name: str, raw_dir: Path | None = None, timeout: float = 900) -> dict:
    """Profile `cmd`, export stats CSVs into out_dir. Returns a status dict (never raises)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = raw_dir or out_dir.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    base = raw_dir / name
    if not hw.which_version("nsys")["path"]:
        return {"status": "unavailable", "message": "nsys not found on PATH"}
    rc, out, err = hw.run(profile_cmd(cmd, base), timeout)
    rep = Path(f"{base}.nsys-rep")
    if rc != 0 or not rep.exists():
        return {"status": "error", "message": f"nsys profile rc={rc}: {(err or out)[-500:]}"}
    res: dict = {"status": "ok", "report": str(rep), "csv": {}}
    for reports in (STATS_REPORTS, "cuda_gpu_trace"):
        rc, o, e = hw.run(stats_cmd(rep, reports, out_dir / name), timeout)
        if rc != 0:
            res["status"] = "partial"
            res.setdefault("stats_errors", []).append((e or o)[-300:])
    for f in sorted(glob.glob(str(out_dir / f"{name}_*.csv"))):
        res["csv"][Path(f).stem.removeprefix(f"{name}_")] = f
    trace = res["csv"].get("cuda_gpu_trace")
    if trace:
        res["overlap"] = overlap_from_csv(Path(trace))
        (out_dir / f"{name}_overlap.json").write_text(_json(res["overlap"]), encoding="utf-8")
    return res


def _json(o) -> str:
    import json

    return json.dumps(o, indent=2)


# ------------------------------------------------------------------ timeline overlap
@dataclass(frozen=True)
class Interval:
    start_ns: float
    end_ns: float
    kind: str  # "kernel" | "copy"
    name: str = ""
    stream: str = ""


def _col(header: list[str], *names: str) -> int | None:
    low = [h.strip().lower() for h in header]
    for n in names:
        for i, h in enumerate(low):
            if h == n.lower() or h.startswith(n.lower()):
                return i
    return None


def parse_gpu_trace(text: str) -> list[Interval]:
    """Parse `nsys stats --report cuda_gpu_trace --format csv`: kernels vs memcpy (memsets are ignored)."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.lower().startswith(("start", '"start'))), None)
    if start is None:
        return []
    rows = list(csv.reader(io.StringIO("\n".join(lines[start:]))))
    h = rows[0]
    i_s, i_d, i_n = _col(h, "Start"), _col(h, "Duration"), _col(h, "Name")
    i_str = _col(h, "Strm", "Stream")
    if i_s is None or i_d is None:
        return []
    out = []
    for r in rows[1:]:
        if len(r) <= max(i_s, i_d):
            continue
        try:
            s, d = float(r[i_s].replace(",", "")), float(r[i_d].replace(",", ""))
        except ValueError:
            continue
        name = r[i_n] if i_n is not None and i_n < len(r) else ""
        if name.startswith("[CUDA memset"):
            continue
        kind = "copy" if name.startswith("[CUDA memcpy") else "kernel"
        out.append(Interval(s, s + d, kind, name, r[i_str] if i_str is not None and i_str < len(r) else ""))
    return out


def _union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for s, e in sorted(iv):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def _intersection_len(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    tot = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            tot += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def overlap_stats(intervals: list[Interval]) -> dict:
    """Kernel/copy overlap from interval intersection of the merged (union) kernel and copy timelines."""
    k = _union([(x.start_ns, x.end_ns) for x in intervals if x.kind == "kernel"])
    c = _union([(x.start_ns, x.end_ns) for x in intervals if x.kind == "copy"])
    kt, ct = sum(e - s for s, e in k), sum(e - s for s, e in c)
    ov = _intersection_len(k, c)
    allv = [(x.start_ns, x.end_ns) for x in intervals]
    span = (max(e for _, e in allv) - min(s for s, _ in allv)) if allv else 0.0
    return {"kernel_busy_ms": kt / 1e6, "copy_busy_ms": ct / 1e6, "overlap_ms": ov / 1e6, "span_ms": span / 1e6,
            "overlap_frac_of_copy": ov / ct if ct else None, "overlap_frac_of_kernel": ov / kt if kt else None,
            "n_kernels": sum(x.kind == "kernel" for x in intervals),
            "n_copies": sum(x.kind == "copy" for x in intervals),
            "streams": sorted({x.stream for x in intervals if x.stream}),
            "source": "nsys cuda_gpu_trace interval intersection"}


def overlap_from_csv(path: Path) -> dict:
    return overlap_stats(parse_gpu_trace(Path(path).read_text(encoding="utf-8", errors="replace")))
