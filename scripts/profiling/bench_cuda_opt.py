"""Before/after timing for the CUDA optimizations in docs/optimization-log.md (run on a GPU node).

    python scripts/profiling/bench_cuda_opt.py norm   [--dtypes bf16,fp16,fp32] [--hidden 768,...] [--repeat N] [--jsonl FILE]
    python scripts/profiling/bench_cuda_opt.py matmul [--dtypes fp16,bf16] [--jsonl FILE]

Same measurement rules as docs/benchmark-methodology.md (CUDA events around the op only, L2 flushed before every rep,
warmup, adaptive reps, median), via kernelforge.benchmarking.timer. "Before" and "after" run in the same process on
the same GPU: the scalar kernels are the unchanged pre-optimization code, selected with ext().set_norm_vec(0).
"""

from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn.functional as Fn

import kernelforge as kf
from kernelforge.benchmarking import formulas as F
from kernelforge.benchmarking.timer import L2Flusher, time_fn
from kernelforge.ops import cuda as C

DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
EPS = {"layer_norm": 1e-5, "add_layer_norm": 1e-5, "rms_norm": 1e-6, "add_rms_norm": 1e-6}
NORM_OPS = ("softmax", "layer_norm", "rms_norm", "add_layer_norm", "add_rms_norm")


def _emit(f, rec, line):
    print(line, flush=True)
    if f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def _time(fn, flush, reps=None):
    return time_fn(fn, warmup=5, reps=reps, flush=flush)["median_ms"]


def bench_norm(args, f):
    ext = C.ext()
    flush = L2Flusher()
    rows = args.rows
    for dname in args.dtypes:
        dt = DT[dname]
        for op in NORM_OPS:
            for hidden in args.hidden:
                x = torch.randn(rows, hidden, device="cuda").to(dt)
                r = torch.randn(rows, hidden, device="cuda").to(dt) if op.startswith("add_") else None
                w = (1 + 0.1 * torch.randn(hidden, device="cuda")).to(dt) if op != "softmax" else None
                b = (0.1 * torch.randn(hidden, device="cuda")).to(dt) if op.endswith("layer_norm") else None
                e = EPS.get(op)

                def api(be):
                    return {"softmax": lambda: kf.softmax(x, backend=be),
                            "layer_norm": lambda: kf.layer_norm(x, w, b, e, backend=be),
                            "rms_norm": lambda: kf.rms_norm(x, w, e, backend=be),
                            "add_layer_norm": lambda: kf.add_layer_norm(x, r, w, b, e, backend=be),
                            "add_rms_norm": lambda: kf.add_rms_norm(x, r, w, e, backend=be)}[op]

                def native():
                    if op == "softmax":
                        return Fn.softmax(x, dim=-1)
                    if op == "layer_norm":
                        return Fn.layer_norm(x, (hidden,), w, b, e)
                    if op == "rms_norm":
                        return Fn.rms_norm(x, (hidden,), w, e)
                    s = x + r
                    return (Fn.layer_norm(s, (hidden,), w, b, e) if op == "add_layer_norm"
                            else Fn.rms_norm(s, (hidden,), w, e)), s

                nbytes = F.norm_bytes(op, rows, hidden, dname, w is not None, b is not None)
                ref = native()
                ref0 = (ref[0] if isinstance(ref, tuple) else ref).float()
                impls = [("cuda:scalar", 0, api("cuda")), ("cuda:vec", 1, api("cuda"))]
                if args.sweep:
                    impls += [("cuda:vec-min2", 2, api("cuda")), ("cuda:vec-min4", 4, api("cuda"))]
                impls += [("triton", None, api("triton")), ("torch-native", None, native)]
                for name, knob, fn, rep in [(n_, k_, f_, r_) for r_ in range(args.repeat) for (n_, k_, f_) in impls]:
                    if knob is not None:
                        ext.set_norm_vec(knob)
                    try:
                        out = fn()
                        o0 = (out[0] if isinstance(out, tuple) else out).float()
                        err = float((o0 - ref0).abs().max())
                        med = _time(fn, flush)
                    except Exception as ex:  # unsupported / error rows are recorded, never hidden
                        _emit(f, {"suite": "norm", "op": op, "dtype": dname, "rows": rows, "hidden": hidden,
                                  "impl": name, "rep": rep, "status": "error", "message": str(ex)[:200]},
                              f"{op:15s} {dname} {rows}x{hidden:<6d} {name:14s} ERROR {str(ex)[:80]}")
                        continue
                    finally:
                        ext.set_norm_vec(1)
                    rec = {"suite": "norm", "op": op, "dtype": dname, "rows": rows, "hidden": hidden, "impl": name,
                           "rep": rep, "median_us": med * 1e3, "gbs": nbytes / (med * 1e-3) / 1e9, "max_abs_diff_vs_native": err,
                           "status": "ok"}
                    _emit(f, rec, f"{op:15s} {dname} {rows}x{hidden:<6d} {name:14s} {rec['median_us']:9.1f} us "
                                  f"{rec['gbs']:7.1f} GB/s  max|d|={err:.2e}")
                del x, r, w, b


def bench_matmul(args, f):
    flush = L2Flusher()
    ext = C.ext()
    shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes]  # (M, N, K)
    for dname in args.dtypes:
        dt = DT[dname]
        for m, n, k in shapes:
            a = torch.randn(m, k, device="cuda").to(dt)
            bm = torch.randn(k, n, device="cuda").to(dt)
            flops = F.gemm_flops(m, n, k)
            ref = torch.matmul(a, bm)
            pipes = ("wmma_pipe", "mma_pipe")
            impls = [("cuda:wmma", lambda: kf.matmul(a, bm, backend="cuda", variant="wmma"))]
            impls += [(f"cuda:{v}", lambda v=v: kf.matmul(a, bm, backend="cuda", variant=v)) for v in pipes]
            if args.stages and k % 8 == 0 and n % 8 == 0:
                impls += [(f"cuda:{v}-{s}stage", lambda v=v, s=s: getattr(ext, f"matmul_{v}")(a, bm, s))
                          for v in pipes for s in (2, 3, 4)]
            if not args.no_baselines:
                impls += [("torch:cublas", lambda: torch.matmul(a, bm)),
                          ("triton:auto", lambda: kf.matmul(a, bm, backend="triton"))]
            for name, fn in impls:
                try:
                    out = fn()
                    err = float((out.float() - ref.float()).abs().max() / ref.float().abs().max())
                    med = _time(fn, flush)
                except Exception as ex:
                    _emit(f, {"suite": "matmul", "dtype": dname, "M": m, "N": n, "K": k, "impl": name,
                              "status": "error", "message": str(ex)[:200]},
                          f"matmul {dname} {m}x{n}x{k} {name:22s} ERROR {str(ex)[:80]}")
                    continue
                rec = {"suite": "matmul", "dtype": dname, "M": m, "N": n, "K": k, "impl": name,
                       "median_ms": med, "tflops": flops / (med * 1e-3) / 1e12, "rel_err_vs_cublas": err,
                       "status": "ok"}
                _emit(f, rec, f"matmul {dname} {m}x{n}x{k} {name:22s} {med:9.3f} ms {rec['tflops']:7.1f} TFLOPS  "
                              f"relerr={err:.1e}")
            del a, bm, ref


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("norm", "matmul"))
    p.add_argument("--dtypes", default=None)
    p.add_argument("--hidden", default="768,1024,2048,4096,8192,16384")
    p.add_argument("--rows", type=int, default=4096)
    p.add_argument("--sweep", action="store_true", help="norm: also time the 2 and 4 vectors-per-thread plans")
    p.add_argument("--shapes", default="2048x2048x2048,4096x4096x4096,4096x11008x4096,2047x2049x2051",
                   help="matmul MxNxK list")
    p.add_argument("--stages", action="store_true", help="matmul: also time the 2/3/4-stage wmma_pipe instances")
    p.add_argument("--repeat", type=int, default=1, help="norm: repeat the whole impl list N times (interleaved) to expose noise")
    p.add_argument("--no-baselines", action="store_true")
    p.add_argument("--jsonl")
    a = p.parse_args(argv)
    a.dtypes = (a.dtypes or ("bf16,fp16,fp32" if a.what == "norm" else "fp16,bf16")).split(",")
    a.hidden = [int(v) for v in a.hidden.split(",")]
    a.shapes = a.shapes.split(",")
    print(f"gpu: {torch.cuda.get_device_name()}  cc={torch.cuda.get_device_capability()}  torch {torch.__version__}")
    f = open(a.jsonl, "w") if a.jsonl else None
    (bench_norm if a.what == "norm" else bench_matmul)(a, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
