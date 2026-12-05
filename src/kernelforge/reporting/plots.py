"""Matplotlib figures for the report. Every function takes a Data object and returns a Figure, or None when the
measured data needed for the plot does not exist (the report then shows an explicit PENDING placeholder).
Colors: categorical slots from the validated palette (data.py); implementation families keep one color across all
plots, markers/linestyles disambiguate variants within a family so identity is never color-alone."""

from __future__ import annotations

import math
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..benchmarking.formulas import NORM_OPS  # noqa: E402
from .data import DTYPE_COLORS, FAMILY_COLORS, Data, family  # noqa: E402
from .roofline import roofline_point  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
CUDA_ORDER = ("naive", "tiled", "tiled16", "regblock", "wmma")


def _ax(ax, title="", xlabel="", ylabel="", logx=False, logy=False):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK2)
    if logx:
        ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def _legend(ax, **kw):
    h, lab = ax.get_legend_handles_labels()
    if len(h) >= 2:
        ax.legend(fontsize=7, frameon=False, **kw)


def _best(rows: list[dict], keyf, scoref=lambda g: 0):
    """Group rows by keyf; return rows of the group with most distinct impls (ties: scoref)."""
    g: dict = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    if not g:
        return None, []
    k = max(g, key=lambda k: (len({r["impl"] for r in g[k]}), scoref(g[k])))
    return k, g[k]


def _lines(ax, series: dict, D: Data, marker_size=4):
    for impl, pts in sorted(series.items()):
        pts = sorted(pts)
        st = D.style(impl)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=st["color"], marker=st["marker"], ls=st["ls"],
                lw=1.4, ms=marker_size, label=impl)


def _title(D, gpu, text):
    return f"{text}  [{D.gpu_name(gpu)}]"


# ------------------------------------------------------------------ 1. kernel latency by implementation
def kernel_latency(D: Data):
    panels = []
    for suite, keyf, sc in (("matmul", lambda r: (r["shape_str"], r["dtype"]), lambda g: g[0].get("flops") or 0),
                            ("normalization", lambda r: (r["op"], r["shape_str"], r["dtype"]),
                             lambda g: g[0].get("bytes") or 0),
                            ("attention", lambda r: (r["shape_str"], r["dtype"], r.get("causal")),
                             lambda g: g[0].get("flops") or 0)):
        gpu = D.primary_gpu(suite)
        if gpu:
            k, rows = _best(D.ok(suite, gpu), keyf, sc)
            if rows:
                panels.append((suite, gpu, k, rows))
    if not panels:
        return None
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 3.2 * len(panels)), dpi=110, squeeze=False)
    for ax, (suite, gpu, k, rows) in zip(axes[:, 0], panels, strict=True):
        rows = sorted(rows, key=lambda r: r["median_ms"], reverse=True)
        y = range(len(rows))
        ax.barh(list(y), [r["median_ms"] for r in rows], color=[D.style(r["impl"])["color"] for r in rows], height=0.6,
                xerr=[[0] * len(rows), [max(r["p95_ms"] - r["median_ms"], 0) for r in rows]],
                error_kw={"ecolor": INK2, "lw": 0.8, "capsize": 2})
        ax.set_yticks(list(y), [r["impl"] for r in rows], fontsize=7)
        label = " ".join("causal" if v is True else "noncausal" if v is False else str(v) for v in k)
        _ax(ax, _title(D, gpu, f"{suite}: {label}"), "median latency (ms), whisker = p95 (linear axis)")
        top = max(r["p95_ms"] for r in rows)
        ax.set_xlim(0, top * 1.15)
        for i, r in enumerate(rows):
            ax.text(max(r["p95_ms"], r["median_ms"]) + top * 0.01, i, f"{r['median_ms']:.3g}", va="center", fontsize=7,
                    color=INK)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 2. matmul TFLOPS
def matmul_by_shape(D: Data):
    gpu = D.primary_gpu("matmul")
    rows = [r for r in D.ok("matmul", gpu) if str(r.get("shape_class")).startswith("square") and r.get("tflops")]
    dts = [d for d in ("fp32", "fp16", "bf16") if any(r["dtype"] == d for r in rows)]
    if not rows:
        return None
    fig, axes = plt.subplots(1, len(dts), figsize=(5 * len(dts), 4.2), dpi=110, squeeze=False)
    for ax, dt in zip(axes[0], dts, strict=True):
        s = defaultdict(list)
        for r in rows:
            if r["dtype"] == dt:
                s[r["impl"]].append((r["shape"]["M"], r["tflops"]))
        _lines(ax, s, D)
        _ax(ax, _title(D, gpu, f"matmul {dt}") if len(dts) == 1 else f"matmul {dt}", "M = N = K", "TFLOPS (2MNK)",
            logx=True)
        _legend(ax)
    fig.tight_layout()
    return fig


def matmul_by_dtype(D: Data):
    gpu = D.primary_gpu("matmul")
    rows = [r for r in D.ok("matmul", gpu) if str(r.get("shape_class")).startswith("square") and r.get("tflops")]
    if not rows:
        return None
    m = max(r["shape"]["M"] for r in rows)
    rows = [r for r in rows if r["shape"]["M"] == m]
    impls = sorted({r["impl"] for r in rows})
    dts = [d for d in ("fp32", "fp16", "bf16") if any(r["dtype"] == d for r in rows)]
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(impls) + 3), 4.2), dpi=110)
    w = 0.8 / len(dts)
    for j, dt in enumerate(dts):
        v = {r["impl"]: r["tflops"] for r in rows if r["dtype"] == dt}
        ax.bar([i + j * w for i in range(len(impls))], [v.get(i, 0) for i in impls], w * 0.9, label=dt,
               color=DTYPE_COLORS[dt])
    ax.set_xticks([i + w * (len(dts) - 1) / 2 for i in range(len(impls))], impls, rotation=30, ha="right", fontsize=7)
    _ax(ax, _title(D, gpu, f"matmul TFLOPS by dtype, M=N=K={m}"), "", "TFLOPS")
    _legend(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 3. CUDA progression, 4. Triton configs
def cuda_progression(D: Data):
    gpu = D.primary_gpu("matmul")
    rows = [r for r in D.ok("matmul", gpu) if r["impl"].startswith("cuda:") and r.get("tflops")]
    k, g = _best(rows, lambda r: (r["shape_str"], r["dtype"]), lambda g: g[0]["flops"])
    if not g:
        return None
    for r in g:
        r["_v"] = r["impl"].split(":", 1)[1]
    g = sorted(g, key=lambda r: CUDA_ORDER.index(r["_v"]) if r["_v"] in CUDA_ORDER else 99)
    cub = [r for r in D.ok("matmul", gpu) if r["impl"] == "torch:cublas" and (r["shape_str"], r["dtype"]) == k]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=110)
    cols = plt.cm.Oranges([0.35 + 0.6 * i / max(len(g) - 1, 1) for i in range(len(g))])
    ax.bar([r["_v"] for r in g], [r["tflops"] for r in g], color=cols, width=0.6)
    for i, r in enumerate(g):
        ax.text(i, r["tflops"], f"{r['tflops']:.2f}", ha="center", va="bottom", fontsize=7)
    if cub:
        ax.axhline(cub[0]["tflops"], color=FAMILY_COLORS["torch"], ls="--", lw=1.2,
                   label=f"torch:cublas {cub[0]['tflops']:.1f}")
    _ax(ax, _title(D, gpu, f"CUDA matmul optimization progression, {k[0]} {k[1]}"), "", "TFLOPS")
    _legend(ax)
    fig.tight_layout()
    return fig


def triton_configs(D: Data):
    gpu = D.primary_gpu("matmul")
    rows = [r for r in D.ok("matmul", gpu) if r["impl"].startswith("triton:cfg:") and r.get("tflops")]
    k, g = _best(rows, lambda r: (r["shape_str"], r["dtype"]), lambda g: len(g))
    if not g:
        return None
    g = sorted(g, key=lambda r: r["tflops"])
    ref = [r for r in D.ok("matmul", gpu) if r["impl"] in ("triton:auto", "torch:cublas")
           and (r["shape_str"], r["dtype"]) == k]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(g) + 1.5)), dpi=110)
    ax.barh([r["impl"].removeprefix("triton:cfg:") for r in g], [r["tflops"] for r in g],
            color=FAMILY_COLORS["triton"], height=0.6)
    for r in ref:
        ax.axvline(r["tflops"], color=D.style(r["impl"])["color"], ls="--" if r["impl"] == "triton:auto" else ":",
                   lw=1.2, label=f"{r['impl']} {r['tflops']:.1f}")
    ax.tick_params(axis="y", labelsize=6)
    _ax(ax, _title(D, gpu, f"Triton matmul configs, {k[0]} {k[1]}"), "TFLOPS")
    _legend(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 5. normalization, 6. fusion
def _norm_pick(D):
    gpu = D.primary_gpu("normalization")
    rows = D.ok("normalization", gpu)
    if not rows:
        return None, []
    cnt = defaultdict(int)
    for r in rows:
        cnt[r["dtype"]] += 1
    dt = "fp16" if "fp16" in cnt else max(cnt, key=cnt.get)
    return gpu, [r for r in rows if r["dtype"] == dt]


def norm_latency(D: Data):
    gpu, rows = _norm_pick(D)
    if not rows:
        return None
    nrows = max({r["shape"]["rows"] for r in rows}, key=lambda v: sum(r["shape"]["rows"] == v for r in rows))
    rows = [r for r in rows if r["shape"]["rows"] == nrows]
    ops = [o for o in NORM_OPS if any(r["op"] == o for r in rows)]
    fig, axes = plt.subplots(1, len(ops), figsize=(4.2 * len(ops), 4), dpi=110, squeeze=False, sharey=False)
    for ax, op in zip(axes[0], ops, strict=True):
        s = defaultdict(list)
        for r in rows:
            if r["op"] == op:
                s[r["impl"]].append((r["shape"]["hidden"], r["median_ms"]))
        _lines(ax, s, D)
        _ax(ax, op, "hidden", "median latency (ms)", logx=True, logy=True)
        _legend(ax)
    fig.suptitle(_title(D, gpu, f"normalization latency, rows={nrows}, {rows[0]['dtype']}"), fontsize=10, x=0.01,
                 ha="left")
    fig.tight_layout()
    return fig


def fusion_benefit(D: Data):
    gpu, rows = _norm_pick(D)
    if not rows:
        return None
    k, g = _best(rows, lambda r: (r["shape_str"],), lambda g: len(g))
    base = {r["op"]: r["median_ms"] for r in g if r["impl"] == "unfused-pytorch"}
    ops = [o for o in NORM_OPS if o in base]
    if not ops:
        return None
    impls = sorted({r["impl"] for r in g if r["impl"] != "unfused-pytorch"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=110, gridspec_kw={"width_ratios": [2, 1]})
    w = 0.8 / max(len(impls), 1)
    for j, impl in enumerate(impls):
        v = {r["op"]: base[r["op"]] / r["median_ms"] for r in g if r["impl"] == impl and r["op"] in base}
        a1.bar([i + j * w for i in range(len(ops))], [v.get(o, 0) for o in ops], w * 0.9, label=impl,
               color=D.style(impl)["color"], hatch=("" if j == 0 else "//" if j == 1 else ".."), edgecolor="white")
    a1.axhline(1.0, color=INK2, lw=0.8)
    a1.set_xticks([i + w * (len(impls) - 1) / 2 for i in range(len(ops))], ops, fontsize=8)
    _ax(a1, _title(D, gpu, f"speedup vs unfused PyTorch reference, {k[0]} {g[0]['dtype']}"), "", "speedup (x)")
    _legend(a1)
    av = {r["op"]: r.get("intermediate_bytes_avoided") for r in g if r.get("intermediate_bytes_avoided")}
    a2.bar(list(av), [v / 2**20 for v in av.values()], color=FAMILY_COLORS["reference"], width=0.6)
    a2.tick_params(axis="x", rotation=30, labelsize=7)
    _ax(a2, "intermediate HBM traffic avoided by one-pass fusion", "", "MiB (write + read-back, lower bound)")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 7/8. attention
def _attn_group(D):
    gpu = D.primary_gpu("attention")
    rows = D.ok("attention", gpu)
    k, g = _best(rows, lambda r: (r["shape"]["D"], r.get("causal"), r["dtype"]), lambda g: len(g))
    return gpu, k, g


def attn_latency(D: Data):
    gpu, k, g = _attn_group(D)
    if not g:
        return None
    s = defaultdict(list)
    for r in g:
        s[r["impl"]].append((r["shape"]["N"], r["median_ms"]))
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=110)
    _lines(ax, s, D)
    _ax(ax, _title(D, gpu, f"attention latency, D={k[0]} causal={k[1]} {k[2]}"), "sequence length N",
        "median latency (ms)", logx=True, logy=True)
    _legend(ax)
    fig.tight_layout()
    return fig


def attn_memory(D: Data):
    gpu, k, g = _attn_group(D)
    g = [r for r in g if r.get("peak_mem_bytes") is not None]
    if not g:
        return None
    s = defaultdict(list)
    for r in g:
        s[r["impl"]].append((r["shape"]["N"], r["peak_mem_bytes"] / 2**20))
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=110)
    _lines(ax, s, D)
    _ax(ax, _title(D, gpu, f"attention peak extra memory, D={k[0]} causal={k[1]} {k[2]}"), "sequence length N",
        "peak allocated beyond inputs (MiB)", logx=True, logy=True)
    _legend(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 9. numerics
def _rel_l2(r):
    n = r.get("numerics")
    v = n.get("rel_l2") if isinstance(n, dict) else r.get("rel_l2")
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def numerics_by_dtype(D: Data):
    worst: dict = {}
    for r in D.rows:
        if r.get("status") != "ok" or r.get("suite") not in ("matmul", "normalization", "attention", "correctness"):
            continue
        v = _rel_l2(r)
        if v is not None and r.get("dtype"):
            k = (r["impl"], r["dtype"])
            worst[k] = max(worst.get(k, 0.0), v)
    if not worst:
        return None
    impls = sorted({k[0] for k in worst})
    dts = [d for d in ("fp32", "fp16", "bf16") if any(k[1] == d for k in worst)]
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(impls) + 3), 4.6), dpi=110)
    w = 0.8 / len(dts)
    for j, dt in enumerate(dts):
        ax.bar([i + j * w for i in range(len(impls))], [worst.get((i, dt), float("nan")) for i in impls], w * 0.9,
               color=DTYPE_COLORS[dt], label=dt)
    ax.set_yscale("log")
    ax.set_xticks([i + w * (len(dts) - 1) / 2 for i in range(len(impls))], impls, rotation=45, ha="right", fontsize=6)
    _ax(ax, "worst-case relative L2 error vs float64/fp32 reference (over all ops and shapes)", "", "rel L2 error",
        logy=True)
    _legend(ax)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 10/11. transfers
def _bw_series(D, rows, size_key, label_key):
    s = defaultdict(list)
    for r in rows:
        s[label_key(r)].append((r[size_key], r["gbps"]))
    return s


def h2d_bandwidth(D: Data):
    torch_rows = [r for r in D.ok("transfers") if r.get("kind") == "bandwidth" and r.get("direction") == "h2d"]
    mb_rows = [r for r in D.ok("microbench") if r.get("bench") == "transfers" and r.get("direction") == "h2d"]
    panels = [(t, rs, sk, lk) for t, rs, sk, lk in (
        ("PyTorch (copy_)", torch_rows, "bytes", lambda r: r["impl"]),
        ("CUDA C++ (cudaMemcpy[Async])", mb_rows, "bytes", lambda r: f"{r['memory']}-{r['mode']}")) if rs]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.4), dpi=110, squeeze=False)
    for ax, (t, rs, sk, lk) in zip(axes[0], panels, strict=True):
        for i, (lab, pts) in enumerate(sorted(_bw_series(D, rs, sk, lk).items())):
            pts.sort()
            c = FAMILY_COLORS["cuda"] if "pinned" in lab else FAMILY_COLORS["torch"]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="os^D"[i % 4], ls=("-", "--", ":")[i % 3], color=c,
                    ms=4, lw=1.4, label=lab)
        _ax(ax, f"H2D bandwidth, {t}", "transfer size (bytes)", "GB/s (logical bytes / host wall)", logx=True)
        _legend(ax)
    fig.tight_layout()
    return fig


def pipeline_throughput(D: Data):
    t = [r for r in D.ok("transfers") if r.get("kind") == "pipeline"]
    m = [r for r in D.ok("microbench") if r.get("bench") == "pipeline"]
    panels = [(n, rs) for n, rs in (("PyTorch", t), ("CUDA C++", m)) if rs]
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.4), dpi=110, squeeze=False)
    for ax, (n, rs) in zip(axes[0], panels, strict=True):
        order = ("sync_pageable", "sync_pinned", "async_single_stream", "multi_stream", "cuda_graph")
        rs = sorted(rs, key=lambda r: (order.index(r["mode"]) if r["mode"] in order else 99, r["streams"]))
        labs = [r["mode"] + (f"-{r['streams']}" if r["mode"] in ("multi_stream", "cuda_graph") else "") for r in rs]
        ax.bar(labs, [r["throughput_gbps"] for r in rs], color=FAMILY_COLORS["torch" if n == "PyTorch" else "cuda"],
               width=0.6)
        for i, r in enumerate(rs):
            ax.text(i, r["throughput_gbps"], f"ov {r['overlap']:.2f}" if r.get("overlap") is not None else "",
                    ha="center", va="bottom", fontsize=7)
        ax.tick_params(axis="x", rotation=35, labelsize=7)
        _ax(ax, f"pipeline throughput ({n}); label = overlap fraction", "", "input GB/s (total bytes / wall)")
    fig.tight_layout()
    return fig


def microbench_bandwidth(D: Data):
    rows = [r for r in D.ok("microbench") if r.get("bench") in ("copy", "vector_add", "reductions")
            and r.get("bytes_over_4x_l2") and r.get("gbps")]
    best: dict = {}
    for r in rows:
        k = f"{r['bench']}:{r['variant']}"
        if k not in best or r["bytes"] > best[k]["bytes"]:
            best[k] = r
    if not best:
        return None
    items = sorted(best.items(), key=lambda kv: kv[1]["gbps"])
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(items) + 1.8), dpi=110)
    ax.barh([k for k, _ in items], [v["gbps"] for _, v in items], color=FAMILY_COLORS["cuda"], height=0.6)
    gpu = D.primary_gpu("microbench")
    pk = D.peaks(gpu)
    if pk:
        ax.axvline(pk.dram_gbs, color=INK2, ls="--", lw=1, label=f"datasheet DRAM {pk.dram_gbs:g} GB/s")
        _legend(ax)
    ax.tick_params(axis="y", labelsize=6)
    _ax(ax, _title(D, gpu, "microbenchmark logical bandwidth (buffers > 4x L2)"), "GB/s")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 12. ncu
def ncu_occupancy(D: Data):
    ks = [k for k in D.ncu if k.get("achieved_occupancy_pct") is not None or k.get("registers_per_thread") is not None]
    if not ks:
        return occupancy_api(D)
    labs = [f"{k['profile']}\n{str(k.get('kernel'))[:28]}" for k in ks]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=110)
    x = range(len(ks))
    a1.bar([i - 0.2 for i in x], [k.get("theoretical_occupancy_pct") or 0 for k in ks], 0.4, label="theoretical",
           color=FAMILY_COLORS["reference"])
    a1.bar([i + 0.2 for i in x], [k.get("achieved_occupancy_pct") or 0 for k in ks], 0.4, label="achieved",
           color=FAMILY_COLORS["cuda"])
    a1.set_xticks(list(x), labs, rotation=30, ha="right", fontsize=6)
    _ax(a1, "occupancy (ncu hardware counters)", "", "% of peak warps")
    _legend(a1)
    a2.bar(list(x), [k.get("registers_per_thread") or 0 for k in ks], 0.5, color=FAMILY_COLORS["triton"])
    a2.set_xticks(list(x), labs, rotation=30, ha="right", fontsize=6)
    _ax(a2, "registers per thread", "", "registers")
    fig.tight_layout()
    return fig


def occ_rows(D: Data) -> list[dict]:
    """One representative instance per kernel (max block size) on the primary GPU, from the occupancy API."""
    if not D.occ:
        return []
    gpu = "l40s" if any(k["gpu_slug"] == "l40s" for k in D.occ) else D.occ[0]["gpu_slug"]
    best: dict[str, dict] = {}
    for k in D.occ:
        if k["gpu_slug"] != gpu:
            continue
        m = re.search(r"(\w+_kernel)<([^,>]+)", k["kernel"])
        name = f"{m.group(1)}<{m.group(2).replace('__nv_bfloat16', 'bf16').replace('__half', 'fp16')}>" if m else k["kernel"][:40]
        if name not in best or k["regs_per_thread"] > best[name]["regs_per_thread"]:
            best[name] = {**k, "name": name}
    return sorted(best.values(), key=lambda k: k["theoretical_occupancy"])


def occupancy_api(D: Data):
    ks = occ_rows(D)
    if not ks:
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 0.22 * len(ks) + 1.6), dpi=110, sharey=True)
    y = range(len(ks))
    a1.barh(list(y), [100 * k["theoretical_occupancy"] for k in ks], color=FAMILY_COLORS["cuda"])
    a1.set_yticks(list(y), [k["name"] for k in ks], fontsize=6)
    _ax(a1, f"theoretical occupancy ({ks[0]['gpu_slug']}, CUDA occupancy API; not achieved)", "% of max warps/SM", "")
    a2.barh(list(y), [k["regs_per_thread"] for k in ks], color=FAMILY_COLORS["reference"])
    _ax(a2, "registers per thread (ptxas)", "registers", "")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 13. roofline
def roofline(D: Data):
    gpu = D.primary_gpu("matmul") or D.primary_gpu("attention") or D.primary_gpu("normalization")
    spec = D.peaks(gpu)
    if spec is None:
        return None
    pts = {}
    for suite in ("matmul", "attention", "normalization"):
        for r in D.ok(suite, gpu):
            p = roofline_point(r, spec)
            if p:
                k = (r["op"], r["impl"], r["dtype"])
                if k not in pts or r["tflops"] > pts[k][0]["tflops"]:
                    pts[k] = (r, p)
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=110)
    bw = spec.dram_gbs
    xs = [2 ** (i / 4) for i in range(-8, 56)]
    ceilings: dict[float, list] = defaultdict(lambda: ["", False])
    for _, p in pts.values():
        c = ceilings[p["ceiling_tflops"]]
        c[0] = p["ceiling_label"].split(" (proxy")[0]
        c[1] = c[1] or "(proxy" in p["ceiling_label"]
    for peak, (lab, proxy) in ceilings.items():
        ax.plot(xs, [min(peak, x * bw / 1e3) for x in xs], color="#999999", lw=1.2)
        ax.text(xs[-1], peak, f"{lab}{' (also proxy for non-tensor fp16/bf16)' if proxy else ''} {peak:g} TFLOPS",
                fontsize=6.5, color=INK2, ha="right", va="bottom")
    ax.plot([], [], color="#999999", lw=1.2, label=f"memory roof: DRAM {bw:g} GB/s (datasheet)")
    marks = {"matmul": "o", "attention": "s", "softmax": "^"}
    for (op, impl, _), (_, p) in pts.items():
        ax.scatter(p["ai"], p["achieved_tflops"], s=18, color=D.style(impl)["color"],
                   marker=marks.get(op, "^" if op in NORM_OPS else "o"), edgecolor="white", linewidth=0.5, zorder=3)
    for fam in sorted({family(k[1]) for k in pts}):
        ax.scatter([], [], color=FAMILY_COLORS[fam], label=fam, s=18)
    for op, m in (("matmul", "o"), ("attention", "s"), ("normalization", "^")):
        ax.scatter([], [], color=INK2, marker=m, label=op, s=18)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    _ax(ax, _title(D, gpu, "roofline (logical arithmetic intensity; ceilings = datasheet peaks)"),
        "arithmetic intensity (FLOP / logical byte)", "achieved TFLOPS", logx=True, logy=True)
    _legend(ax, loc="lower right")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 14. hardware comparison
def hardware_comparison(D: Data):
    """Same-shape cuBLAS fp16 matmul and best >4x-L2 copy bandwidth per GPU; needs data from >= 2 GPUs."""
    mm: dict[str, dict[int, float]] = {}
    bw: dict[str, float] = {}
    for g in D.gpus():
        for r in D.ok("matmul", g):
            sq = r["shape"]["M"] == r["shape"]["N"] == r["shape"]["K"]
            if r["impl"] == "torch:cublas" and r["dtype"] == "fp16" and r.get("tflops") and sq:
                mm.setdefault(g, {})[r["shape"]["M"]] = r["tflops"]
        v = [r["gbps"] for r in D.ok("microbench", g) if r.get("bench") == "copy" and r.get("bytes_over_4x_l2")
             and r.get("gbps")]
        if v:
            bw[g] = max(v)
    common = set.intersection(*(set(v) for v in mm.values())) if len(mm) >= 2 else set()
    panels = []
    if common:
        m = max(common)
        panels.append((f"cuBLAS fp16 matmul, M=N=K={m}", "TFLOPS", {g: v[m] for g, v in mm.items()}))
    if len(bw) >= 2:
        panels.append(("best measured copy bandwidth (> 4x L2)", "GB/s", bw))
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), dpi=110, squeeze=False)
    for ax, (title, unit, vals) in zip(axes[0], panels, strict=True):
        ax.bar(list(vals), list(vals.values()), color=FAMILY_COLORS["torch"], width=0.6)
        for i, v in enumerate(vals.values()):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.tick_params(axis="x", rotation=15, labelsize=7)
        _ax(ax, title, "", unit)
    fig.tight_layout()
    return fig
