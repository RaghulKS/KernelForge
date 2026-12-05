"""Load measured results (benchmarks/results/**.jsonl) and ncu JSON summaries. Nothing here synthesizes data."""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

from ..benchmarking.results import read_jsonl
from ..hardware import PeakSpec, lookup_peaks

KEY_FIELDS = ("suite", "op", "impl", "dtype", "shape_str", "causal", "kind", "direction", "memory", "non_blocking",
              "bench", "variant", "mode", "streams", "stride", "offset", "n", "bytes", "chunks", "k", "tf32")

SIDE_DIRS = {"optimization", "experiments", "integration"}

FAMILY_COLORS = {"torch": "#257de0", "cuda": "#f47230", "triton": "#00b894", "reference": "#666666",
                 "other": "#6a4ce2"}  # validated categorical slots 1,2,3 + neutral gray (references/palette.md)
DTYPE_COLORS = {"fp32": "#257de0", "fp16": "#f47230", "bf16": "#00b894"}
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
LINESTYLES = ("-", "--", "-.", ":")


def family(impl: str) -> str:
    if impl.startswith(("torch", "cublas")):
        return "torch"
    if impl.startswith("cuda"):
        return "cuda"
    if impl.startswith("triton"):
        return "triton"
    if impl.startswith(("reference", "unfused")):
        return "reference"
    return "other"


class Data:
    """Rows grouped by suite (latest run wins per measurement key), plus ncu kernel summaries."""

    def __init__(self, rows: list[dict], ncu: list[dict] | None = None):
        latest: dict[tuple, dict] = {}
        for r in rows:
            m = r.get("meta") or {}
            k = (m.get("gpu_slug") or r.get("_gpu_slug"),) + tuple(json.dumps(r.get(f), sort_keys=True)
                                                                   for f in KEY_FIELDS)
            if k not in latest or (m.get("run_id") or r.get("_run", "")) >= (
                    latest[k].get("meta", {}).get("run_id") or latest[k].get("_run", "")):
                latest[k] = r
        self.rows = list(latest.values())
        self.by_suite: dict[str, list[dict]] = defaultdict(list)
        for r in self.rows:
            self.by_suite[r.get("suite") or "unknown"].append(r)
        self.ncu = ncu or []
        self.occ: list[dict] = []
        impls = sorted({r["impl"] for r in self.rows if r.get("impl")})
        seen: dict[str, int] = defaultdict(int)
        self._style = {}
        for i in impls:  # color follows the implementation family; marker/linestyle disambiguate within it
            f = family(i)
            n = seen[f]
            seen[f] += 1
            self._style[i] = {"color": FAMILY_COLORS[f], "marker": MARKERS[n % len(MARKERS)], "ls": LINESTYLES[n % 3]}

    def style(self, impl: str) -> dict:
        return self._style.get(impl) or {"color": FAMILY_COLORS["other"], "marker": "o", "ls": "-"}

    def gpu(self, r: dict) -> str:
        return (r.get("meta") or {}).get("gpu_slug") or r.get("_gpu_slug") or "unknown"

    def ok(self, suite: str, gpu: str | None = None) -> list[dict]:
        return [r for r in self.by_suite.get(suite, []) if r.get("status") == "ok"
                and (gpu is None or self.gpu(r) == gpu)]

    def gpus(self) -> list[str]:
        return sorted({self.gpu(r) for r in self.rows})

    def primary_gpu(self, suite: str) -> str | None:
        c: dict[str, int] = defaultdict(int)
        for r in self.ok(suite):
            c[self.gpu(r)] += 1
        pref = os.environ.get("KF_PRIMARY_GPU", "l40s")  # the GPU with the full benchmark campaign
        return pref if pref in c else (max(c, key=c.get) if c else None)

    def gpu_name(self, slug: str | None) -> str:
        for r in self.rows:
            m = r.get("meta") or {}
            if m.get("gpu_slug") == slug and m.get("gpu"):
                return m["gpu"]
        return slug or "unknown GPU"

    def peaks(self, slug: str | None) -> PeakSpec | None:
        return lookup_peaks(self.gpu_name(slug))


def _file_ids(path: Path) -> tuple[str, str]:
    stem = path.stem
    m = re.match(r"^(.*?)-(\d{8}T\d{6}Z|\d{6,})(?:-.*)?$", stem)
    return (m.group(1), m.group(2)) if m else (stem.split("-")[0], "")


def load_results(results_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(Path(results_dir).rglob("*.jsonl")):
        if p.parent.name in SIDE_DIRS:  # ad-hoc experiment formats, documented in docs/optimization-log*.md
            continue
        slug, run = _file_ids(p)
        suite = p.parent.name
        for r in read_jsonl(p):
            r.setdefault("suite", suite)
            r.setdefault("status", "ok" if r.get("ok", True) else "error")  # raw C++ microbench rows carry only `ok`
            if "impl" not in r and r.get("bench"):
                r["impl"] = f"{r['bench']}:{r.get('variant')}"
            r["_gpu_slug"], r["_run"], r["_file"] = slug, run, p.name
            rows.append(r)
    return rows


def load_ncu(traces_dir: Path) -> list[dict]:
    """Kernel summaries from benchmarks/traces/ncu/*.json (written by profiling.ncu)."""
    out = []
    for p in sorted(Path(traces_dir).glob("ncu/*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if d.get("status") != "ok":
            continue
        for k in d.get("kernels", []):
            out.append({**k, "profile": d.get("name", p.stem)})
    return out


def load_occupancy(traces_dir: Path) -> list[dict]:
    """Theoretical occupancy per launched CUDA kernel instance (CUDA occupancy API; scripts/profiling/occupancy_report.py)."""
    out = []
    for p in sorted((Path(traces_dir) / "occupancy").glob("*.json")):
        d = json.loads(p.read_text())
        out += [{**k, "gpu_slug": d.get("gpu_slug", p.stem)} for k in d.get("kernels", [])]
    return out


def load(results_dir: Path, traces_dir: Path | None = None) -> Data:
    traces = traces_dir or Path(results_dir).parent / "traces"
    D = Data(load_results(results_dir), load_ncu(traces))
    D.occ = load_occupancy(traces)
    return D
