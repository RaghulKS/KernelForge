"""`kernelforge` command line: doctor | build | validate | benchmark | profile | report.

GPU-requiring commands exit with status 2 and a clear message on machines without CUDA; `doctor` always works
(and says explicitly that CUDA kernels are NOT validated when no GPU is present).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import hardware as hw

SUITE_CHOICES = ("matmul", "normalization", "attention", "transfers", "microbench", "all")
TOOLS = ("nsight-compute", "nsight-systems", "torch")
OPERATORS = ("matmul", "softmax", "layer_norm", "rms_norm", "add_layer_norm", "add_rms_norm", "attention")


def _need_gpu(cmd: str) -> bool:
    if hw.has_cuda():
        return False
    print(f"kernelforge {cmd}: requires an NVIDIA GPU (torch.cuda.is_available() is False). "
          "Run it on a GPU node (see docs/amarel-setup.md); nothing was executed.", file=sys.stderr)
    return True


# ------------------------------------------------------------------ doctor
def cmd_doctor(a) -> int:
    d = hw.describe()
    if a.json:
        print(json.dumps(d, indent=2, default=str))
        return 0
    v, dev = d["versions"], d["device"]
    print("KernelForge doctor")
    print(f"  python {v['python']} | torch {v['torch']} (CUDA {v['torch_cuda']}) | triton {v['triton']} | "
          f"numpy {v['numpy']}")
    if dev:
        print(f"  GPU: {dev['name']}  sm_{dev['cc'].replace('.', '')}  {dev['sm_count']} SMs  "
              f"{dev['total_memory_bytes'] / 2**30:.1f} GiB  driver {v['driver']}")
        print(f"       warp {dev['warp_size']}, smem/block {dev['shared_mem_per_block']}, smem/SM "
              f"{dev['shared_mem_per_sm']}, regs/SM {dev['regs_per_sm']}, L2 {dev['l2_cache_bytes']}")
        pk = d["peaks"]
        print("  datasheet peaks: " + (f"{pk['name']}: {pk['dram_gbs']} GB/s, FP32 {pk['fp32_tflops']} TFLOPS, "
                                       f"FP16 tensor {pk['fp16_tensor_tflops']} TFLOPS dense ({pk['source']})"
                                       if pk else "unknown GPU -> none (roofline disabled)"))
        if d["snapshot"]:
            print(f"  live: {d['snapshot']}")
    else:
        print("  GPU: none (torch.cuda.is_available() is False)")
        print("  *** NO GPU: CUDA kernels NOT validated on this machine; only CPU/reference checks can run. ***")
    for name, t in d["tools"].items():
        print(f"  {name:18s} {t['path'] or 'NOT FOUND'}{('  ' + t['version']) if t['version'] else ''}")
    return 0


# ------------------------------------------------------------------ build
def cmd_build(a) -> int:
    if _need_gpu("build"):
        return 2
    if a.ptxas:
        os.environ["KF_PTXAS_VERBOSE"] = "1"
    try:
        from .ops import cuda

        mod = cuda.ext(verbose=a.verbose or a.ptxas)
    except Exception as e:
        print(f"build failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"built native extension: {getattr(mod, '__file__', mod)}")
    return 0


# ------------------------------------------------------------------ validate
def cmd_validate(a) -> int:
    if a.backend != "reference" and _need_gpu("validate"):
        return 2
    from .benchmarking.correctness import run_validate

    path, t = run_validate(a.operator, a.backend, quick=a.quick,
                           variants=a.variant.split(",") if a.variant else None, out_root=a.out)
    print(f"validate {a.operator}[{a.backend}]: {t['passed']}/{t['total']} passed, {t['failed']} failed, "
          f"{t['errors']} errors, {t['unsupported']} unsupported -> {path}")
    if t["failed"] or t["errors"]:
        return 1
    if t["passed"] == 0:
        print("nothing was validated (every case unsupported)", file=sys.stderr)
        return 3
    return 0


# ------------------------------------------------------------------ benchmark
def cmd_benchmark(a) -> int:
    if _need_gpu("benchmark"):
        return 2
    from .benchmarking import microbench, suites, transfers

    runners = {**suites.SUITES, "transfers": transfers.run_transfers, "microbench": microbench.run_microbench}
    names = list(runners) if a.suite == "all" else [a.suite]
    kw = {"quick": a.quick}
    if a.out:
        kw["out_root"] = a.out
    rc = 0
    for n in names:
        extra = {}
        if n in suites.SUITES:
            extra = {"dtypes": a.dtypes.split(",") if a.dtypes else None,
                     "impls": a.impls.split(",") if a.impls else None, "reps": a.reps}
        if n == "normalization" and a.ops:
            extra["ops"] = a.ops.split(",")
        try:
            print(f"== benchmark {n} {'(quick)' if a.quick else ''}")
            runners[n](**kw, **extra)
        except Exception as e:  # a suite failing must not hide the others
            print(f"suite {n} failed: {type(e).__name__}: {e}", file=sys.stderr)
            rc = 1
    return rc


# ------------------------------------------------------------------ profile
def _traces() -> Path:
    from .benchmarking.metadata import repo_root

    return repo_root() / "benchmarks" / "traces"


def cmd_profile(a) -> int:
    if _need_gpu("profile"):
        return 2
    import shlex

    tr = _traces()
    py = sys.executable
    if a.suite:
        if a.suite != "transfers" or a.tool != "nsight-systems":
            print("profile --suite currently supports only: --suite transfers --tool nsight-systems", file=sys.stderr)
            return 2
        from .benchmarking import microbench
        from .profiling import nsys

        runs = []  # (name, command): one nsys profile per pipeline mode so each timeline stands alone
        if a.target == "torch":
            runs.append(("transfers-torch", [py, "-m", "kernelforge.cli", "benchmark", "--suite", "transfers",
                                             "--quick"]))
        else:
            bdir, err = microbench.build()
            if bdir is None:
                print(f"cannot build pipeline binary: {err}", file=sys.stderr)
                return 1
            if a.args:
                runs.append(("pipeline", [str(bdir / "pipeline"), *shlex.split(a.args)]))
            else:
                for mode in ("sync_pageable", "sync_pinned", "async_single_stream", "multi_stream", "cuda_graph"):
                    runs.append((f"pipeline-{mode}", [str(bdir / "pipeline"), "--mode", mode, "--streams", "3"]))
        rc = 0
        for name, target in runs:
            res = nsys.run_profile(target, tr / "nsys", name)
            print(name, json.dumps({k: v for k, v in res.items() if k not in ("csv", "stats_errors")}))
            rc |= res["status"] not in ("ok", "partial")
        return int(rc)
    if not a.operator:
        print("profile: give --operator X or --suite transfers", file=sys.stderr)
        return 2
    tag = f"{a.operator}-{a.backend}{'-' + a.variant if a.variant else ''}"
    op_args = ["--op", a.operator, "--backend", a.backend, "--dtype", a.dtype]
    op_args += ["--variant", a.variant] if a.variant else []
    op_args += ["--shape", a.shape] if a.shape else []
    target = [py, "-m", "kernelforge.profiling.op_target", *op_args]
    if a.tool == "nsight-compute":
        from .profiling import ncu

        res = ncu.run_ncu(target, tr / "ncu", tag, kernel_regex=a.kernel_regex, launch_skip=a.launch_skip,
                          launch_count=a.launch_count)
    elif a.tool == "nsight-systems":
        from .profiling import nsys

        res = nsys.run_profile(target, tr / "nsys", tag)
    else:
        from .profiling import op_target, torch_profile

        out = tr / "torch"
        out.mkdir(parents=True, exist_ok=True)
        fn = op_target.make_call(a.operator, a.backend, a.shape, a.dtype, a.variant)
        res = torch_profile.profile_callable(fn, f"torch-{tag}", out, iters=3)
        (out / f"torch-{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("kernels", "csv")}, indent=2))
    if res.get("kernels"):
        for k in res["kernels"]:
            print(f"  {str(k['kernel'])[:50]:50s} occ {k['achieved_occupancy_pct']}/{k['theoretical_occupancy_pct']}% "
                  f"regs {k['registers_per_thread']} dram% {k['dram_throughput_pct']} sm% {k['sm_throughput_pct']}")
    return 0 if res.get("status") in ("ok", "partial") else 1


# ------------------------------------------------------------------ report
def cmd_report(a) -> int:
    from .reporting import report

    out = report.generate(Path(a.results), Path(a.out) if a.out else None)
    print(f"report written: {out['index']}  ({out['plots']} plots, {out['pending']} sections PENDING)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kernelforge", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="environment / GPU / tool check (works on CPU)")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=cmd_doctor)

    b = sub.add_parser("build", help="build the native CUDA extension (GPU node)")
    b.add_argument("--ptxas", action="store_true", help="print ptxas register/smem usage (-Xptxas=-v)")
    b.add_argument("--verbose", action="store_true")
    b.set_defaults(fn=cmd_build)

    v = sub.add_parser("validate", help="correctness sweep vs the float64/fp32 reference")
    v.add_argument("--operator", required=True, choices=OPERATORS + ("all",))
    v.add_argument("--backend", required=True, choices=("reference", "cuda", "triton"))
    v.add_argument("--variant", help="comma-separated CUDA matmul variants (default: all)")
    v.add_argument("--quick", action="store_true")
    v.add_argument("--out", help="results root (default benchmarks/results)")
    v.set_defaults(fn=cmd_validate)

    k = sub.add_parser("benchmark", help="run a benchmark suite (GPU node)")
    k.add_argument("--suite", required=True, choices=SUITE_CHOICES)
    k.add_argument("--quick", action="store_true")
    k.add_argument("--dtypes", help="comma list of fp32,fp16,bf16")
    k.add_argument("--impls", help="comma list of impl-name prefixes, e.g. cuda,triton,torch")
    k.add_argument("--ops", help="normalization ops (comma list)")
    k.add_argument("--reps", type=int, default=None, help="fixed reps (default adaptive)")
    k.add_argument("--out", help="results root (default benchmarks/results)")
    k.set_defaults(fn=cmd_benchmark)

    pr = sub.add_parser("profile", help="Nsight Compute / Nsight Systems / torch profiler (GPU node)")
    pr.add_argument("--operator", choices=OPERATORS)
    pr.add_argument("--suite", choices=("transfers",))
    pr.add_argument("--tool", required=True, choices=TOOLS)
    pr.add_argument("--backend", default="cuda")
    pr.add_argument("--variant")
    pr.add_argument("--shape", help="matmul N | MxNxK, norms RxH, attention BxHxNxD")
    pr.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    pr.add_argument("--kernel-regex", help="ncu --kernel-name regex:")
    pr.add_argument("--launch-skip", type=int, default=0)
    pr.add_argument("--launch-count", type=int, default=1)
    pr.add_argument("--target", choices=("binary", "torch"), default="binary", help="transfers: C++ pipeline or torch")
    pr.add_argument("--args", help="extra args for the pipeline binary")
    pr.set_defaults(fn=cmd_profile)

    r = sub.add_parser("report", help="generate benchmarks/reports from benchmarks/results")
    r.add_argument("--results", default="benchmarks/results")
    r.add_argument("--out", help="report dir (default benchmarks/reports)")
    r.set_defaults(fn=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
