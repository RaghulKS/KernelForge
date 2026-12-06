"""Static report generator: benchmarks/results/**.jsonl (+ ncu JSON) -> index.html, plots/*.png, summary.md.

Only measured rows are ever plotted or tabulated. A section whose data does not exist renders the explicit
placeholder "PENDING — no measured data"; nothing is simulated, interpolated or filled in.
"""

from __future__ import annotations

import html
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import plots  # noqa: E402
from .data import Data, load  # noqa: E402
from .roofline import roofline_point  # noqa: E402

PENDING = "PENDING — no measured data"
FILTER_JS = ("function kfFilter(i){var t=document.getElementById(i.dataset.t),q=i.value.toLowerCase();"
             "for(var r of t.tBodies[0].rows){r.style.display=r.textContent.toLowerCase().indexOf(q)<0?'none':''}}")
CSS = ("body{font:14px/1.45 system-ui,sans-serif;color:#191919;margin:2rem auto;max-width:1100px;padding:0 1rem}"
       "h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:2.2rem;border-bottom:1px solid #e3e3e3;padding-bottom:.2rem}"
       "img{max-width:100%}.pending{background:#fff7e0;border-left:4px solid #f2a600;padding:.5rem .8rem;color:#6b4a00}"
       "table{border-collapse:collapse;font-size:12px;margin:.5rem 0}th,td{border:1px solid #e3e3e3;padding:2px 6px;"
       "text-align:right}th:first-child,td:first-child{text-align:left}th{background:#f6f6f6;position:sticky;top:0}"
       ".wrap{max-height:340px;overflow:auto}input{margin:.4rem 0;padding:3px 6px;width:260px}.note{color:#666;"
       "font-size:12px}nav a{margin-right:.8rem;font-size:12px}")


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


Table = tuple[list[str], list[list]]


def _perf_table(D: Data, suite: str, extra: list[str] | None = None, limit: int = 600) -> Table | None:
    rows = D.by_suite.get(suite, [])
    if not rows:
        return None
    cols = ["gpu", "op", "impl", "dtype", "shape", "status", "median_ms", "p95_ms", "cv", "first_call_ms", "tflops",
            "gbps", "pct_peak_bw", "peak_mem_mib", "passed", "rel_l2"] + (extra or [])
    out = []
    for r in sorted(rows, key=lambda r: (r.get("op", ""), r.get("shape_str", ""), r.get("dtype") or "", r["impl"])):
        n = r.get("numerics") if isinstance(r.get("numerics"), dict) else {}
        pm = r.get("peak_mem_bytes")
        vals = {**r, "gpu": D.gpu(r), "shape": r.get("shape_str"), "rel_l2": n.get("rel_l2"),
                "peak_mem_mib": pm / 2**20 if pm is not None else None}
        if r.get("causal") is not None:
            vals["shape"] = f"{r.get('shape_str')}{' causal' if r['causal'] else ''}"
        out.append([vals.get(c) for c in cols])
    return cols, out[:limit]


def t_runs(D: Data) -> Table | None:
    g: dict = defaultdict(lambda: Counter())
    info: dict = {}
    for r in D.rows:
        m = r.get("meta") or {}
        k = (m.get("run_id") or r.get("_run") or "?", D.gpu(r), r.get("suite"))
        g[k][r.get("status", "?")] += 1
        info[k] = (m.get("git_sha", ""), (m.get("versions") or {}).get("torch", ""), (m.get("versions") or {}).get(
            "triton", ""), (m.get("versions") or {}).get("driver", ""), m.get("slurm_job_id", ""), r.get("_file", ""))
    if not g:
        return None
    cols = ["run_id", "gpu", "suite", "rows", "ok", "skipped", "unsupported", "error", "oom", "git", "torch", "triton",
            "driver", "slurm job", "file"]
    return cols, [[*k[:3], sum(c.values()), *(c.get(s, 0) for s in ("ok", "skipped", "unsupported", "error", "oom")),
                   *info[k]] for k, c in sorted(g.items())]


def t_nonok(D: Data) -> Table | None:
    rows = [r for r in D.rows if r.get("status") not in ("ok", None)]
    if not rows:
        return None
    cnt: dict = Counter()
    for r in rows:
        cnt[(r.get("suite"), r.get("op"), r["impl"] if "impl" in r else r.get("bench"), r["status"],
             (r.get("message") or "")[:160])] += 1
    return ["suite", "op", "impl", "status", "message", "cases"], [list(k) + [v] for k, v in sorted(
        cnt.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]


def t_fusion(D: Data) -> Table | None:
    rows = [r for r in D.ok("normalization") if r.get("intermediate_bytes_avoided")]
    if not rows:
        return None
    base = {(D.gpu(r), r["op"], r["shape_str"], r["dtype"]): r["median_ms"] for r in rows
            if r["impl"] == "unfused-pytorch"}
    cols = ["gpu", "op", "shape", "dtype", "impl", "median_ms", "speedup_vs_unfused", "gbps",
            "unfused_temporaries", "intermediate_MiB_avoided"]
    out = []
    for r in sorted(rows, key=lambda r: (r["op"], r["shape_str"], r["dtype"], r["impl"])):
        b = base.get((D.gpu(r), r["op"], r["shape_str"], r["dtype"]))
        out.append([D.gpu(r), r["op"], r["shape_str"], r["dtype"], r["impl"], r["median_ms"],
                    b / r["median_ms"] if b else None, r.get("gbps"), r.get("unfused_intermediates"),
                    r["intermediate_bytes_avoided"] / 2**20])
    return cols, out[:600]


def t_transfers(D: Data) -> Table | None:
    rows = [r for r in D.ok("transfers") if r.get("kind") == "bandwidth"] + [
        r for r in D.ok("microbench") if r.get("bench") == "transfers"]
    if not rows:
        return None
    cols = ["source", "gpu", "memory", "direction", "mode", "bytes", "median_ms", "gbps"]
    return cols, [["pytorch" if r.get("suite") == "transfers" else "cuda-c++", D.gpu(r), r.get("memory"),
                   r.get("direction"), r.get("mode") or ("async" if r.get("non_blocking") else "sync"), r["bytes"],
                   r["median_ms"], r["gbps"]] for r in sorted(rows, key=lambda r: (
                       r.get("suite"), r.get("memory"), r.get("direction"), r["bytes"]))]


def t_pipeline(D: Data) -> Table | None:
    rows = [r for r in D.ok("transfers") if r.get("kind") == "pipeline"] + [
        r for r in D.ok("microbench") if r.get("bench") == "pipeline"]
    if not rows:
        return None
    cols = ["source", "gpu", "mode", "streams", "chunks", "chunk_MiB", "k", "wall_ms", "h2d_ms", "kernel_ms", "d2h_ms",
            "overlap", "throughput_gbps", "verified", "async_engines"]
    return cols, [["pytorch" if r.get("suite") == "transfers" else "cuda-c++", D.gpu(r), r["mode"], r["streams"],
                   r["chunks"], r["chunk_bytes"] / 2**20, r["k"], r["wall_ms"], r["h2d_ms"], r["kernel_ms"],
                   r["d2h_ms"], r.get("overlap"), r["throughput_gbps"], r.get("verified"),
                   r.get("async_engine_count")] for r in sorted(rows, key=lambda r: (r.get("suite"), r["mode"],
                                                                                    r["streams"]))]


def t_microbench(D: Data) -> Table | None:
    rows = [r for r in D.ok("microbench") if r.get("bench") not in ("transfers", "pipeline", "devinfo")]
    if not rows:
        return None
    cols = ["gpu", "bench", "variant", "n", "bytes", "median_ms", "min_ms", "p95_ms", "gbps", "us_per_launch",
            "bytes>4xL2", "ok"]
    return cols, [[D.gpu(r), r["bench"], r["variant"], r.get("n"), r.get("bytes"), r["median_ms"], r["min_ms"],
                   r["p95_ms"], r.get("gbps"), r.get("us_per_launch"), r.get("bytes_over_4x_l2"), r.get("ok")]
                  for r in sorted(rows, key=lambda r: (r["bench"], r["variant"], r.get("n") or 0))][:800]


def t_numerics(D: Data) -> Table | None:
    agg: dict = {}
    for r in D.rows:
        if r.get("status") != "ok" or r.get("suite") not in ("matmul", "normalization", "attention", "correctness"):
            continue
        n = r.get("numerics") if isinstance(r.get("numerics"), dict) else r
        if not isinstance(n.get("rel_l2"), (int, float)):
            continue
        k = (r["impl"], r["dtype"], r["op"])
        a = agg.setdefault(k, {"n": 0, "pass": 0, "rel_l2": 0.0, "max_abs": 0.0, "viol": 0.0})
        a["n"] += 1
        a["pass"] += bool(r.get("passed", n.get("passed")))
        a["rel_l2"], a["max_abs"] = max(a["rel_l2"], n["rel_l2"]), max(a["max_abs"], n["max_abs"])
        a["viol"] = max(a["viol"], n.get("worst_violation") or 0.0)
    if not agg:
        return None
    return (["impl", "dtype", "op", "cases", "passed", "max rel_l2", "max max_abs", "max violation (<=1 passes)"],
            [[*k, a["n"], a["pass"], a["rel_l2"], a["max_abs"], a["viol"]] for k, a in sorted(agg.items())])


def t_ncu(D: Data) -> Table | None:
    if not D.ncu:
        ks = plots.occ_rows(D)
        if ks:
            cols = ["name", "block_threads", "regs_per_thread", "total_smem_bytes", "local_bytes_per_thread",
                    "active_blocks_per_sm", "theoretical_occupancy"]
            return cols, [[k["name"] if c == "name" else (round(k[c], 3) if c == "theoretical_occupancy" else k[c])
                           for c in cols] for k in ks]
        return None
    cols = ["profile", "kernel", "duration_us", "achieved_occupancy_pct", "theoretical_occupancy_pct",
            "registers_per_thread", "smem_static_bytes", "smem_dynamic_bytes", "dram_throughput_pct",
            "sm_throughput_pct", "l1_hit_pct", "l2_hit_pct", "bank_conflicts", "tensor_pipe_pct", "dram_bytes_total"]
    return cols, [[str(k.get(c))[:60] if c == "kernel" else k.get(c) for c in cols] for k in D.ncu]


def t_roofline(D: Data) -> Table | None:
    out = []
    for suite in ("matmul", "attention", "normalization"):
        for r in D.ok(suite):
            p = roofline_point(r, D.peaks(D.gpu(r)))
            if p:
                out.append([D.gpu(r), r["op"], r["impl"], r["dtype"], r["shape_str"], p["ai"], p["ceiling_label"],
                            p["ceiling_tflops"], p["attainable_tflops"], p["achieved_tflops"],
                            p["pct_of_attainable"], p["bound"], p["ai_source"]])
    if not out:
        return None
    out.sort(key=lambda x: (x[0], x[1], -x[9]))
    return (["gpu", "op", "impl", "dtype", "shape", "AI (FLOP/B)", "ceiling", "ceiling TFLOPS", "attainable TFLOPS",
             "achieved TFLOPS", "% of attainable", "bound", "AI source"], out[:800])


# (id, title, description, plot fn, table fn)
SECTIONS = [
    ("runs", "Runs and data provenance", "Every result file read, with run metadata. Status counts show what was "
     "skipped / unsupported / failed rather than hiding it.", None, t_runs),
    ("nonok", "Skipped, unsupported, failed and OOM cases", "Backends or variants that were not available or could not "
     "run are recorded with their message, never substituted by another implementation.", None, t_nonok),
    ("latency", "Kernel latency by implementation", "Median latency (whisker = p95) at the best-covered shape per "
     "suite. CUDA-event timing, warmup, L2 flushed between reps.", plots.kernel_latency,
     lambda D: _perf_table(D, "matmul")),
    ("matmul_shape", "Matmul TFLOPS by shape", "GEMM FLOPs = 2MNK. Square shapes; one panel per dtype.",
     plots.matmul_by_shape, None),
    ("matmul_dtype", "Matmul TFLOPS by dtype", "Largest square shape measured; all dtypes accumulate in fp32.",
     plots.matmul_by_dtype, None),
    ("cuda_progress", "CUDA matmul optimization progression", "Hand-written variants in optimization order against "
     "cuBLAS at the same shape/dtype.", plots.cuda_progression, None),
    ("triton_cfg", "Triton config comparison", "Each config of the Triton matmul sweep vs the autotuned choice.",
     plots.triton_configs, None),
    ("norm_latency", "Normalization latency", "softmax / layer_norm / rms_norm / add_rms_norm / add_layer_norm; "
     "unfused PyTorch reference vs torch-native vs CUDA vs Triton.", plots.norm_latency,
     lambda D: _perf_table(D, "normalization")),
    ("fusion", "Fusion benefit", "Speedup over the unfused PyTorch reference, and a lower bound on intermediate HBM "
     "traffic avoided (temporaries written + read back).", plots.fusion_benefit, t_fusion),
    ("attn_latency", "Attention latency vs sequence length", "Explicit reference, CUDA, Triton and torch SDPA forced "
     "per backend (MATH / EFFICIENT / FLASH / CUDNN). Attention FLOPs = 4BHN^2D (x0.5 causal).", plots.attn_latency,
     lambda D: _perf_table(D, "attention")),
    ("attn_memory", "Attention peak memory vs sequence length", "torch.cuda.max_memory_allocated beyond the inputs, "
     "warm call.", plots.attn_memory, None),
    ("numerics", "Numerical error vs dtype", "Worst relative L2 error against the float64/fp32 reference "
     "(kernelforge.validation.compare).", plots.numerics_by_dtype, t_numerics),
    ("h2d", "H2D bandwidth: pageable vs pinned", "Logical bytes / host wall time; PCIe protocol overhead excluded.",
     plots.h2d_bandwidth, t_transfers),
    ("pipeline", "H2D / compute / D2H pipeline throughput by mode", "Overlap = (sum of phase times - wall) / sum of "
     "phase times.", plots.pipeline_throughput, t_pipeline),
    ("microbench", "Microbenchmarks: logical bandwidth", "Buffers larger than 4x L2 only (smaller sizes are "
     "L2-resident and not DRAM bandwidth). Real hardware traffic may differ from logical bytes.",
     plots.microbench_bandwidth, t_microbench),
    ("ncu", "Occupancy and registers", "Nsight Compute values when counters are permitted; otherwise THEORETICAL occupancy "
     "from the CUDA occupancy API + ptxas registers (ncu counters are blocked on Amarel: ERR_NVGPUCTRPERM).",
     plots.ncu_occupancy, t_ncu),
    ("roofline", "Roofline", "Attainable = min(peak, AI x DRAM bandwidth) with the precision-appropriate ceiling "
     "(FP32 CUDA-core vs tensor-core). AI is a logical estimate unless marked hardware-counter.", plots.roofline,
     t_roofline),
    ("hardware", "Hardware comparison", "Requires measured data from more than one GPU.", plots.hardware_comparison,
     None),
]


def _table_html(tid: str, tbl: Table) -> str:
    cols, rows = tbl
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_fmt(v))}</td>" for v in r) + "</tr>" for r in rows)
    return (f'<input placeholder="filter rows..." data-t="{tid}" oninput="kfFilter(this)">'
            f'<div class="wrap"><table id="{tid}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def _headlines(D: Data) -> list[str]:
    """Per-GPU headlines; repeated runs of the same impl/shape collapse to their median."""
    out = []
    for g in D.gpus():
        name = D.gpu_name(g)
        mm = [r for r in D.ok("matmul", g) if str(r.get("shape_class")).startswith("square") and r.get("tflops")]
        if mm:
            m = max(r["shape"]["M"] for r in mm)
            for dt in ("fp32", "fp16", "bf16"):
                by: dict[str, list[float]] = {}
                for r in mm:
                    if r["shape"]["M"] == m and r["dtype"] == dt:
                        by.setdefault(r["impl"], []).append(r["tflops"])
                best = sorted(((statistics.median(v), k, len(v)) for k, v in by.items()), reverse=True)[:5]
                if best:
                    out.append(f"- {name} matmul {m}^3 {dt}: " + ", ".join(
                        f"{k} {t:.1f}" + (f" (median of {n})" if n > 1 else "") for t, k, n in best) + " TFLOPS")
        bw = [r for r in D.ok("transfers", g) if r.get("kind") == "bandwidth" and r["direction"] == "h2d"]
        for mem in ("pinned", "pageable"):
            v = [r["gbps"] for r in bw if r["memory"] == mem]
            if v:
                out.append(f"- {name} PyTorch H2D {mem}: peak {max(v):.1f} GB/s")
        pipe = {}
        for r in D.ok("transfers", g):
            if r.get("kind") == "pipeline" and r.get("chunks") == 16:
                pipe[r["impl"]] = r  # files load in name (time) order -> latest run per mode wins
        for r in pipe.values():
            out.append(f"- {name} PyTorch pipeline {r['impl']} (16 chunks): wall {r['wall_ms']:.2f} ms, overlap "
                       f"{r['overlap']:.2f}, {r['throughput_gbps']:.1f} GB/s")
    return out


def generate(results_dir: Path, out_dir: Path | None = None, traces_dir: Path | None = None) -> dict:
    D = load(Path(results_dir), traces_dir)
    out = Path(out_dir) if out_dir else Path(results_dir).resolve().parent / "reports"
    (out / "plots").mkdir(parents=True, exist_ok=True)
    nplots = npend = 0
    parts, md, nav = [], [], []
    for sid, title, desc, plot_fn, table_fn in SECTIONS:
        img = fig = None
        if plot_fn is not None:
            try:
                fig = plot_fn(D)
            except Exception as e:  # a broken plot must not kill the report; say so explicitly
                parts_err = f"plot failed: {type(e).__name__}: {e}"
                fig = None
            else:
                parts_err = None
            if fig is not None:
                fig.savefig(out / "plots" / f"{sid}.png", bbox_inches="tight")
                plt.close(fig)
                img, nplots = f"plots/{sid}.png", nplots + 1
        tbl = table_fn(D) if table_fn else None
        has = img is not None or (plot_fn is None and tbl is not None)
        body = f'<p class="note">{html.escape(desc)}</p>'
        if plot_fn is not None:
            body += f'<img src="{img}" alt="{html.escape(title)}">' if img else f'<p class="pending">{PENDING}</p>'
            if plot_fn is not None and img is None and parts_err:
                body += f'<p class="note">{html.escape(parts_err)}</p>'
        elif tbl is None:
            body += f'<p class="pending">{PENDING}</p>'
        if tbl is not None:
            body += _table_html(f"t-{sid}", tbl)
        npend += not has
        nav.append(f'<a href="#{sid}">{html.escape(title)}</a>')
        parts.append(f'<h2 id="{sid}">{html.escape(title)}</h2>{body}')
        md.append(f"| {title} | {'measured' if has else PENDING} |")
    doc = (f"<!doctype html><html><head><meta charset='utf-8'><title>KernelForge report</title><style>{CSS}</style>"
           f"</head><body><h1>KernelForge performance report</h1><p class='note'>Generated from measured JSONL under "
           f"benchmarks/results. No synthetic data. {len(D.rows)} result rows, GPUs: "
           f"{html.escape(', '.join(D.gpus()) or 'none')}.</p><nav>{' '.join(nav)}</nav>{''.join(parts)}"
           f"<script>{FILTER_JS}</script></body></html>")
    (out / "index.html").write_text(doc, encoding="utf-8")
    head = _headlines(D)
    summary = ["# KernelForge benchmark summary", "",
               f"Generated from {len(D.rows)} measured result rows (GPUs: {', '.join(D.gpus()) or 'none'}).",
               "All numbers come from `benchmarks/results`; sections without data are marked PENDING.", "",
               "## Headlines", "", *(head or [PENDING]), "", "## Sections", "", "| section | status |", "|---|---|",
               *md, ""]
    (out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    return {"index": str(out / "index.html"), "summary": str(out / "summary.md"), "plots": nplots, "pending": npend}
