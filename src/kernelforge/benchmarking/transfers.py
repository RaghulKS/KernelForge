"""PyTorch-level H2D/D2H bandwidth and H2D -> compute -> D2H pipeline experiments.

Mirrors csrc/microbench/{transfers,pipeline}.cu with the PyTorch primitives: pageable vs pinned (pin_memory),
``non_blocking=True`` copies, ``torch.cuda.Stream`` objects, CUDA events as buffer-reuse guards, and a ring of
device buffers for double/multi-buffering. "Compute" is k iterations of ``x = x*a + b`` done as two in-place
PyTorch kernels per iteration (NOT one fused FMA loop as in the C++ pipeline), so compute cost scales with k
but is memory-bound at the device level.

Overlap = (sum of per-phase times - wall) / sum of per-phase times; >0 means phases ran concurrently.
Logical bytes are reported; the PCIe link carries the same payload plus protocol overhead.
"""

from __future__ import annotations

import time

from .. import hardware as hw
from .metadata import row_metadata, run_metadata
from .results import ResultWriter
from .timer import summarize

A_COEF, B_COEF = 1.0001, 0.5
MODES = ("sync_pageable", "sync_pinned", "async_single_stream", "multi_stream")


def _torch():
    import torch

    return torch


def _compute(x, k):
    for _ in range(k):
        x.mul_(A_COEF).add_(B_COEF)


def _cpu_ref(sample, k):
    y = sample.clone()
    _compute(y, k)
    return y


def _bandwidth_rows(quick: bool):
    torch = _torch()
    sizes = [1 << p for p in ((16, 20, 24, 26) if quick else range(12, 29, 2))]  # 4 KiB .. 256 MiB
    dev = torch.device("cuda")
    for nbytes in sizes:
        reps = (3 if quick else 8) if nbytes > (64 << 20) else (5 if quick else 15) if nbytes > (1 << 20) else 20
        d = torch.empty(nbytes, dtype=torch.uint8, device=dev)
        for memory in ("pageable", "pinned"):
            t0 = time.perf_counter()
            h = torch.empty(nbytes, dtype=torch.uint8, pin_memory=(memory == "pinned"))
            alloc_ms = (time.perf_counter() - t0) * 1e3
            h.fill_(1)
            for direction in ("h2d", "d2h"):
                for nb in (False, True):
                    if nb and memory == "pageable":
                        continue  # non_blocking is a no-op for pageable memory; the sync row covers it
                    dst, src = (d, h) if direction == "h2d" else (h, d)
                    for _ in range(3):
                        dst.copy_(src, non_blocking=nb)
                    torch.cuda.synchronize()
                    walls, calls, evs = [], [], []
                    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    for _ in range(reps):
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        s.record()
                        dst.copy_(src, non_blocking=nb)
                        t1 = time.perf_counter()
                        e.record()
                        torch.cuda.synchronize()
                        t2 = time.perf_counter()
                        walls.append((t2 - t0) * 1e3)
                        calls.append((t1 - t0) * 1e3)
                        evs.append(s.elapsed_time(e))
                    st = summarize(walls)
                    yield {"kind": "bandwidth", "op": "transfer", "impl": f"{memory}-{'async' if nb else 'sync'}",
                           "direction": direction, "memory": memory, "non_blocking": nb, "bytes": nbytes,
                           "shape_str": str(nbytes), "alloc_ms": alloc_ms, **st,
                           "gbps": nbytes / (st["median_ms"] * 1e-3) / 1e9,
                           "event_median_ms": summarize(evs)["median_ms"],
                           "call_median_ms": summarize(calls)["median_ms"],
                           "status": "ok", "message": None,
                           "note": "median_ms is host wall (copy + sync); logical bytes, PCIe overhead not included"}
            del h
        del d


def _run_mode(mode, h_in, h_out, k, n_streams):
    """One full pass over all chunks. Returns (wall_ms, phases_ms dict)."""
    torch = _torch()
    chunks, elems = h_in.shape
    nvtx = torch.cuda.nvtx
    dev = torch.device("cuda")
    h2d = kern = d2h = 0.0
    if mode in ("sync_pageable", "sync_pinned"):
        d = torch.empty(elems, dtype=torch.float32, device=dev)
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        nvtx.range_push(f"pipeline:{mode}")
        for i in range(chunks):
            t0 = time.perf_counter()
            nvtx.range_push("h2d")
            d.copy_(h_in[i])
            nvtx.range_pop()
            t1 = time.perf_counter()
            nvtx.range_push("kernel")
            _compute(d, k)
            torch.cuda.synchronize()
            nvtx.range_pop()
            t2 = time.perf_counter()
            nvtx.range_push("d2h")
            h_out[i].copy_(d)
            nvtx.range_pop()
            t3 = time.perf_counter()
            h2d, kern, d2h = h2d + (t1 - t0), kern + (t2 - t1), d2h + (t3 - t2)
        nvtx.range_pop()
        wall = time.perf_counter() - w0
        return wall * 1e3, {"h2d_ms": h2d * 1e3, "kernel_ms": kern * 1e3, "d2h_ms": d2h * 1e3,
                            "phase_source": "host_wall"}

    # async modes: per-phase event pairs on each phase's stream
    n_buf = 1 if mode == "async_single_stream" else n_streams
    bufs = [torch.empty(elems, dtype=torch.float32, device=dev) for _ in range(n_buf)]
    if mode == "async_single_stream":
        sh = sk = sd = torch.cuda.Stream()
    else:
        sh, sk, sd = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    marks = []  # (h2d_start, h2d_end, k_start, k_end, d2h_start, d2h_end)
    free = [None] * n_buf  # event recorded after D2H of the chunk that last used buffer j (reuse guard)
    torch.cuda.synchronize()
    w0 = time.perf_counter()
    nvtx.range_push(f"pipeline:{mode}")
    for i in range(chunks):
        j = i % n_buf
        m = [ev() for _ in range(6)]
        with torch.cuda.stream(sh):
            if free[j] is not None:
                sh.wait_event(free[j])  # do not overwrite buffer j until its previous D2H finished
            nvtx.range_push("h2d")
            m[0].record(sh)
            bufs[j].copy_(h_in[i], non_blocking=True)
            m[1].record(sh)
            nvtx.range_pop()
            ready = torch.cuda.Event()
            ready.record(sh)
        with torch.cuda.stream(sk):
            sk.wait_event(ready)
            nvtx.range_push("kernel")
            m[2].record(sk)
            _compute(bufs[j], k)
            m[3].record(sk)
            nvtx.range_pop()
            done_k = torch.cuda.Event()
            done_k.record(sk)
        with torch.cuda.stream(sd):
            sd.wait_event(done_k)
            nvtx.range_push("d2h")
            m[4].record(sd)
            h_out[i].copy_(bufs[j], non_blocking=True)
            m[5].record(sd)
            nvtx.range_pop()
            free[j] = torch.cuda.Event()
            free[j].record(sd)
        marks.append(m)
    nvtx.range_pop()
    torch.cuda.synchronize()
    wall = time.perf_counter() - w0
    for m in marks:
        h2d += m[0].elapsed_time(m[1])
        kern += m[2].elapsed_time(m[3])
        d2h += m[4].elapsed_time(m[5])
    return wall * 1e3, {"h2d_ms": h2d, "kernel_ms": kern, "d2h_ms": d2h, "phase_source": "events"}


def _pipeline_rows(quick: bool, chunk_mb: float, chunks: int, k: int, stream_counts):
    torch = _torch()
    elems = int(chunk_mb * (1 << 20)) // 4
    reps = 3 if quick else 5
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(chunks, elems, generator=gen)
    sample_n = 2048
    ref = _cpu_ref(base[:, :sample_n], k)
    engines = (hw.device_info(use_binary=False) or {}).get("async_engine_count")
    plan = [("sync_pageable", 1), ("sync_pinned", 1), ("async_single_stream", 1)]
    plan += [("multi_stream", n) for n in stream_counts]
    for mode, ns in plan:
        pinned = mode != "sync_pageable"
        h_in = torch.empty(chunks, elems, pin_memory=pinned)
        h_in.copy_(base)
        h_out = torch.zeros(chunks, elems, pin_memory=pinned)
        _run_mode(mode, h_in, h_out, k, ns)  # warmup
        runs = [_run_mode(mode, h_in, h_out, k, ns) for _ in range(reps)]
        verified = bool(torch.allclose(h_out[:, :sample_n], ref, rtol=1e-5, atol=1e-5))
        runs.sort(key=lambda r: r[0])
        wall, ph = runs[len(runs) // 2]  # median run (its phases, consistent with its wall)
        st = summarize([r[0] for r in runs])
        total = h_in.numel() * 4
        ssum = ph["h2d_ms"] + ph["kernel_ms"] + ph["d2h_ms"]
        yield {"kind": "pipeline", "op": "pipeline", "impl": mode if mode != "multi_stream" else f"multi_stream-{ns}",
               "mode": mode, "streams": ns, "chunks": chunks, "chunk_bytes": elems * 4, "total_bytes": total, "k": k,
               "shape_str": f"{chunks}x{elems * 4 >> 20}MiB,k={k}", "wall_ms": wall, **st, **ph, "sum_phase_ms": ssum,
               "overlap": (ssum - wall) / ssum if ssum else None, "throughput_gbps": total / (wall * 1e-3) / 1e9,
               "verified": verified, "async_engine_count": engines, "status": "ok" if verified else "error",
               "message": None if verified else "output mismatch vs CPU reference"}
        del h_in, h_out


def run_transfers(quick: bool = False, chunk_mb: float | None = None, chunks: int | None = None, k: int = 8,
                  run_id: str | None = None, out_root=None, log=print, **_ignored) -> str:
    """PyTorch transfer bandwidth sweep + pipeline modes -> benchmarks/results/transfers/. Requires CUDA."""
    if not hw.has_cuda():
        raise RuntimeError("transfers suite requires a CUDA GPU")
    const = run_metadata(run_id)
    w = ResultWriter("transfers", const["gpu_slug"], const["run_id"], out_root)
    chunk_mb = chunk_mb or (8 if quick else 16)
    chunks = chunks or (8 if quick else 16)
    gens = [_bandwidth_rows(quick), _pipeline_rows(quick, chunk_mb, chunks, k, (2, 3) if quick else (2, 3, 4))]
    counts: dict[str, int] = {}
    for g in gens:
        before = hw.snapshot()
        try:
            for row in g:
                row["suite"] = "transfers"
                row["meta"] = row_metadata(const, before, hw.snapshot())
                w.write(row)
                counts[row["status"]] = counts.get(row["status"], 0) + 1
                before = hw.snapshot()
        except Exception as e:  # keep what we have, record the failure
            w.write({"suite": "transfers", "kind": "error", "op": "transfer", "impl": "*", "status": "error",
                     "message": f"{type(e).__name__}: {str(e)[:300]}", "meta": row_metadata(const, None, None)})
            counts["error"] = counts.get("error", 0) + 1
    w.close()
    log(f"[transfers] wrote {w.n} rows -> {w.path}  status counts: {counts}")
    return str(w.path)
