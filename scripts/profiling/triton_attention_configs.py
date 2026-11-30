#!/usr/bin/env python
"""Per-config register / spill / local-memory / latency sweep of the Triton attention kernel.

For each case (dtype, head dim D) every candidate ``(BLOCK_M, BLOCK_N, num_warps, num_stages)`` is compiled
through ``_attn_fwd.fn`` (the raw jit function, i.e. no autotuner) and recorded with

* ``n_regs`` / ``n_spills`` as reported by the compiled kernel (``n_spills`` = local-memory 4-byte words/thread),
* SASS ``LDL`` / ``STL`` counts (local-memory loads/stores = spill traffic; needs ``cuobjdump`` on PATH),
* shared-memory bytes, CUDA-event latency (``triton.testing.do_bench``), TFLOPS.

It then runs the production autotuned path (``attention()``) for the same shape and records the config it
settled on and the autotuner's own per-config timings.  ``--baseline FILE`` additionally benchmarks the public
op of an older ``attention.py`` (loaded as a sibling module) against the current one in the same process, which is how
before/after numbers are produced on one GPU in one job.

Run on a GPU node:
    python scripts/profiling/triton_attention_configs.py [--out JSON] [--n 2048] [--bh 2x8] [--cases fp32:128,...]
"""

import argparse
import importlib
import importlib.util
import itertools
import json
import math
import re
import sys
from pathlib import Path

import torch

import triton
from triton.runtime.errors import OutOfResources

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dump_triton_ir import sass_of  # noqa: E402  (same directory)

at = importlib.import_module("kernelforge.ops.triton.attention")
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
CURRENT = ((128, 64, 4, 3), (128, 64, 8, 2), (64, 64, 4, 3), (64, 64, 4, 2), (128, 32, 4, 3), (64, 32, 4, 3),
           (32, 32, 2, 3))  # the original autotune space
WIDE = tuple(itertools.product((16, 32, 64, 128), (16, 32, 64), (2, 4, 8), (1, 2, 3)))


def space_for(dtype: str, wide: bool):
    return WIDE if wide and dtype == "fp32" else CURRENT  # fp16/bf16 is the healthy control: original configs only


def local_counts(sass: str | None) -> dict:
    if sass is None:
        return {"LDL": None, "STL": None}
    return {"LDL": len(re.findall(r"\bLDL\b", sass)), "STL": len(re.findall(r"\bSTL\b", sass))}


def make_inputs(dtype, b, h, n, d):
    torch.manual_seed(0)
    return tuple(torch.randn(b, h, n, d, device="cuda").to(dtype) for _ in range(3))


def bench(fn):
    return triton.testing.do_bench(fn, warmup=25, rep=100, return_mode="median")


def flops(b, h, n, d, causal):
    return 4.0 * b * h * n * n * d / (2.0 if causal else 1.0)


def sweep_case(name, dtype, d, b, h, n, wide):
    q, k, v = make_inputs(DT[dtype], b, h, n, d)
    o = torch.empty_like(q)
    scale = (1.0 / math.sqrt(d)) * at.LOG2E
    rows = []
    for bm, bn, nw, ns in space_for(dtype, wide):
        cfg = dict(BLOCK_M=bm, BLOCK_N=bn, num_warps=nw, num_stages=ns)
        grid = (triton.cdiv(n, bm), b * h)
        rec = {"BLOCK_M": bm, "BLOCK_N": bn, "num_warps": nw, "num_stages": ns}

        def run(grid=grid, cfg=cfg):
            return at._attn_fwd.fn[grid](q, k, v, o, n, 256, scale, D=d, CAUSAL=False, **cfg)

        try:
            kern = run()
            sass = sass_of(kern.asm["cubin"]) if "cubin" in kern.asm else None
            rec.update(status="ok", n_regs=kern.n_regs, n_spills=kern.n_spills, shared_bytes=kern.metadata.shared,
                       **local_counts(sass))
            rec["ms"] = bench(run)
            rec["tflops"] = flops(b, h, n, d, False) / rec["ms"] / 1e9
        except OutOfResources as e:
            rec.update(status="out_of_resources", message=str(e)[:120])
        except Exception as e:  # compile failure of one config must not abort the sweep
            rec.update(status="error", message=f"{type(e).__name__}: {str(e)[:200]}")
        rows.append(rec)
        print(f"{name} {bm}x{bn} w{nw} s{ns}: " + (
            f"regs={rec['n_regs']} spills={rec['n_spills']} LDL={rec['LDL']} STL={rec['STL']} "
            f"smem={rec['shared_bytes']} {rec['ms']:.3f} ms {rec['tflops']:.2f} TFLOPS"
            if rec["status"] == "ok" else rec["status"]), flush=True)
    return rows


def tuned_case(mod, dtype, d, b, h, n, causal):
    """Production path: time ``mod.attention`` and report which config its autotuner picked."""
    q, k, v = make_inputs(DT[dtype], b, h, n, d)
    mod.attention(q, k, v, causal)  # first call tunes
    ms = bench(lambda: mod.attention(q, k, v, causal))
    rec = {"causal": causal, "ms": ms, "tflops": flops(b, h, n, d, causal) / ms / 1e9}
    tuner = mod._attn_fwd
    best = getattr(tuner, "best_config", None)
    if best is not None:
        rec["picked"] = {**best.kwargs, "num_warps": best.num_warps, "num_stages": best.num_stages}
    timings = getattr(tuner, "configs_timings", None)
    if timings:
        rec["autotuner_timings_ms"] = [{**c.kwargs, "num_warps": c.num_warps, "num_stages": c.num_stages,
                                        "ms": (t[0] if isinstance(t, (list, tuple)) else t)}
                                       for c, t in timings.items()]
    return rec


def load_baseline(path: Path):
    """Load an older attention.py as ``kernelforge.ops.triton.attention_baseline`` (relative imports resolve)."""
    name = "kernelforge.ops.triton.attention_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "traces" / "triton_attention_configs.json")
    ap.add_argument("--n", type=int, default=2048, help="sequence length of the per-config sweep")
    ap.add_argument("--bh", default="2x8", help="BxH of the per-config sweep")
    ap.add_argument("--cases", default="fp32:128,fp32:64,fp16:128", help="dtype:D list for the sweep")
    ap.add_argument("--no-sweep", action="store_true", help="skip the per-config sweep (tuned/compare only)")
    ap.add_argument("--narrow", action="store_true", help="sweep only the original config space (no wide grid)")
    ap.add_argument("--compare", default="", help="comma list dtype:B:H:N:D[:c] of tuned-path timings to record")
    ap.add_argument("--merge", action="store_true", help="update an existing --out file instead of overwriting it")
    ap.add_argument("--baseline", type=Path, help="older attention.py to time as the 'before' in --compare")
    args = ap.parse_args()
    b, h = map(int, args.bh.split("x"))
    out = {"triton": triton.__version__, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
           "capability": list(torch.cuda.get_device_capability()), "sweep_shape": {"B": b, "H": h, "N": args.n},
           "cases": {}, "compare": []}
    if args.merge and args.out.exists():
        prev = json.loads(args.out.read_text())
        out["cases"], out["compare"] = prev.get("cases", {}), prev.get("compare", [])
        out["sweep_shape"] = prev.get("sweep_shape", out["sweep_shape"])
    def dump():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))

    if not args.no_sweep:
        for case in args.cases.split(","):
            dtype, d = case.split(":")
            d = int(d)
            name = f"{dtype}_d{d}"
            rows = sweep_case(name, dtype, d, b, h, args.n, not args.narrow)
            ok = [r for r in rows if r["status"] == "ok"]
            out["cases"][name] = {
                "configs": rows,
                "best": min(ok, key=lambda r: r["ms"]) if ok else None,
                "zero_spill_best": min((r for r in ok if r["n_spills"] == 0), key=lambda r: r["ms"], default=None),
                "tuned": tuned_case(at, dtype, d, b, h, args.n, False),  # production path of the code under test
            }
            dump()  # incremental: a job that hits its time limit still leaves the finished cases
    baseline = load_baseline(args.baseline) if args.baseline else None
    for spec in filter(None, args.compare.split(",")):
        dtype, B, H, N, d, *c = spec.split(":")
        B, H, N, d, causal = int(B), int(H), int(N), int(d), bool(c)
        rec = {"dtype": dtype, "B": B, "H": H, "N": N, "D": d, "causal": causal,
               "after": tuned_case(at, dtype, d, B, H, N, causal)}
        if baseline is not None:
            rec["before"] = tuned_case(baseline, dtype, d, B, H, N, causal)
        out["compare"].append(rec)
        print("compare", json.dumps({k: v for k, v in rec.items()
                                     if k in ("dtype", "B", "H", "N", "D", "causal")}),
              {w: (round(rec[w]["ms"], 3), rec[w].get("picked")) for w in ("before", "after") if w in rec},
              flush=True)
    dump()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
