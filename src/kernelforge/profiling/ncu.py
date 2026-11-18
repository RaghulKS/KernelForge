"""Nsight Compute wrapper: runtime discovery, command construction, CSV export, JSON summary.

Sections/metrics are discovered at runtime (`ncu --list-sections`, `ncu --query-metrics`) so the wrapper adapts to
the installed ncu version. `ncu` needs access to GPU performance counters: if the driver restricts them the run
fails with ERR_NVGPUCTRPERM, which is reported as status "permission_denied" (a recorded limitation, not a crash).
ncu serializes and replays kernels: timings from an ncu run are not latency benchmarks.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from .. import hardware as hw

STANDARD_SECTIONS = ("SpeedOfLight", "Occupancy", "LaunchStats", "MemoryWorkloadAnalysis", "ComputeWorkloadAnalysis",
                     "SchedulerStats", "WarpStateStats", "InstructionStats")
# Extra metrics requested explicitly (only those the installed ncu reports via --query-metrics).
EXTRA_METRICS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "dram__bytes.sum",
                 "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
                 "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
                 "lts__t_sector_hit_rate.pct", "l1tex__t_sector_hit_rate.pct")

# summary key -> candidate raw-page metric names (first present wins)
FIELDS: dict[str, tuple[str, ...]] = {
    "duration_ns": ("gpu__time_duration.sum",),
    "registers_per_thread": ("launch__registers_per_thread",),
    "smem_static_bytes": ("launch__shared_mem_per_block_static",),
    "smem_dynamic_bytes": ("launch__shared_mem_per_block_dynamic",),
    "grid_size": ("launch__grid_size",),
    "block_size": ("launch__block_size",),
    "achieved_occupancy_pct": ("sm__warps_active.avg.pct_of_peak_sustained_active",),
    "theoretical_occupancy_pct": ("sm__maximum_warps_per_active_cycle_pct",),
    "dram_throughput_pct": ("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
                            "dram__throughput.avg.pct_of_peak_sustained_elapsed"),
    "sm_throughput_pct": ("sm__throughput.avg.pct_of_peak_sustained_elapsed",),
    "l1_hit_pct": ("l1tex__t_sector_hit_rate.pct",),
    "l2_hit_pct": ("lts__t_sector_hit_rate.pct",),
    "bank_conflicts": ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",),
    "tensor_pipe_pct": ("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",),
    "dram_bytes_read": ("dram__bytes_read.sum",),
    "dram_bytes_write": ("dram__bytes_write.sum",),
    "dram_bytes_total": ("dram__bytes.sum",),
}
_UNIT_SCALE = {"": 1.0, "byte": 1.0, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12,
               "nsecond": 1.0, "usecond": 1e3, "msecond": 1e6, "second": 1e9}


def discover() -> dict:
    """Installed ncu version, available section identifiers and metric base names (None when ncu is absent)."""
    v = hw.which_version("ncu")
    if not v["path"]:
        return {"available": False, "version": None, "sections": [], "metrics": None}
    rc, out, _ = hw.run(["ncu", "--list-sections"], 60)
    sections = []
    for ln in out.splitlines():
        tok = ln.split()
        if rc == 0 and tok and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]+", tok[0]) and tok[0] != "Identifier":
            sections.append(tok[0])
    rc, out, _ = hw.run(["ncu", "--query-metrics"], 120)
    metrics = {ln.split()[0] for ln in out.splitlines() if rc == 0 and ln.split() and "__" in ln.split()[0]} or None
    return {"available": True, "version": v["version"], "sections": sections, "metrics": sorted(metrics or [])}


def build_cmd(target: list[str], out_base: Path, *, kernel_regex: str | None = None, launch_skip: int = 0,
              launch_count: int = 1, info: dict | None = None, sections=STANDARD_SECTIONS) -> list[str]:
    info = info or discover()
    have = set(info.get("sections") or [])
    cmd = ["ncu", "--force-overwrite", "-o", str(out_base)]
    for s in sections:
        if not have or s in have:
            cmd += ["--section", s]
    known = {m.split(".")[0] for m in (info.get("metrics") or [])}
    extra = [m for m in EXTRA_METRICS if not known or m.split(".")[0] in known]
    if extra:
        cmd += ["--metrics", ",".join(extra)]
    if kernel_regex:
        cmd += ["--kernel-name", f"regex:{kernel_regex}"]
    return cmd + ["--launch-skip", str(launch_skip), "--launch-count", str(launch_count), *target]


def run_ncu(target: list[str], out_dir: Path, name: str, raw_dir: Path | None = None, timeout: float = 1200,
            **kw) -> dict:
    """Profile `target`, export raw-page CSV + JSON summary into out_dir. Never raises."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = raw_dir or out_dir.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    info = discover()
    if not info["available"]:
        return {"status": "unavailable", "message": "ncu not found on PATH"}
    base = raw_dir / name
    rc, out, err = hw.run(build_cmd(target, base, info=info, **kw), timeout)
    text = f"{out}\n{err}"
    if "ERR_NVGPUCTRPERM" in text:
        res = {"status": "permission_denied", "message": "ERR_NVGPUCTRPERM: GPU performance counters are restricted "
               "for this user/node (see https://developer.nvidia.com/ERR_NVGPUCTRPERM); no ncu metrics recorded"}
        (out_dir / f"{name}.json").write_text(json.dumps({"name": name, **res, "ncu": info["version"]}, indent=2),
                                              encoding="utf-8")
        return res
    rep = Path(f"{base}.ncu-rep")
    if rc != 0 or not rep.exists():
        return {"status": "error", "message": f"ncu rc={rc}: {text[-600:]}"}
    rc, csv_text, err = hw.run(["ncu", "--import", str(rep), "--csv", "--page", "raw"], timeout)
    if rc != 0:
        return {"status": "error", "message": f"ncu --import rc={rc}: {err[-400:]}"}
    (out_dir / f"{name}.csv").write_text(csv_text, encoding="utf-8")
    summary = {"name": name, "status": "ok", "ncu": info["version"], "kernels": parse_raw_csv(csv_text),
               "units_note": "ncu SI units (Kbyte=1e3 bytes); metrics absent on this arch/version are null"}
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _f(v: str, unit: str) -> float | None:
    try:
        return float(v.replace(",", "")) * _UNIT_SCALE.get(unit, 1.0)
    except ValueError:
        return None


def parse_raw_csv(text: str) -> list[dict]:
    """Parse `ncu --csv --page raw` output into one summary dict per profiled kernel launch."""
    lines = [ln for ln in text.splitlines() if ln.startswith('"')]  # drop ==PROF== chatter
    rows = list(csv.reader(io.StringIO("\n".join(lines))))
    if len(rows) < 2:
        return []
    header = rows[0]
    units = rows[1] if len(rows) > 1 and not rows[1][0].strip().isdigit() else [""] * len(header)
    data = rows[2:] if units is rows[1] else rows[1:]
    idx = {h: i for i, h in enumerate(header)}
    out = []
    for r in data:
        if len(r) != len(header):
            continue
        k = {"id": r[idx["ID"]] if "ID" in idx else None,
             "kernel": r[idx["Kernel Name"]] if "Kernel Name" in idx else None}
        for key, cands in FIELDS.items():
            k[key] = None
            for c in cands:
                if c in idx and r[idx[c]].strip() not in ("", "n/a"):
                    k[key] = _f(r[idx[c]], units[idx[c]].strip())
                    break
        if k["dram_bytes_total"] is None and (k["dram_bytes_read"] is not None or k["dram_bytes_write"] is not None):
            k["dram_bytes_total"] = (k["dram_bytes_read"] or 0.0) + (k["dram_bytes_write"] or 0.0)
        if k["duration_ns"] is not None:
            k["duration_us"] = k["duration_ns"] / 1e3
        out.append(k)
    return out
