"""Benchmark suites: matmul, normalization, attention.

Operators are called ONLY through the public API ``kernelforge.<op>(..., backend=...)`` (plus torch-native
baselines). A backend/variant that is missing, unsupported or broken yields a row with status
"unsupported" / "error" / "oom" and its message -- it never aborts the suite and is never replaced by
another implementation. Row statuses: ok | skipped | unsupported | error | oom.

FLOPs/bytes conventions: see formulas.py and docs/benchmark-methodology.md.
"""

from __future__ import annotations

import gc
import time
import traceback
import warnings
from collections.abc import Callable, Iterable

from .. import hardware as hw
from . import formulas as F
from .metadata import row_metadata, run_metadata
from .results import ResultWriter
from .timer import L2Flusher, time_first_call, time_fn

DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
NUMERICS_MAX_ELEMS = 4_000_000  # compare on an evenly strided row sample above this (recorded in the row)
NAIVE_MAX_MNK = 4096**3 * 2  # naive CUDA matmul is skipped above this M*N*K ("skipped: too slow")



def _alloc_status(e: Exception) -> str:
    """Only a real CUDA OOM is 'oom'; anything else (e.g. no kernel image for this arch) is 'error'."""
    import torch

    return "oom" if isinstance(e, torch.cuda.OutOfMemoryError) else "error"

def _torch():
    import torch

    return torch


def _dt(name: str):
    return getattr(_torch(), DTYPES[name])


class Bench:
    """Shared measurement machinery: first-call time, steady-state stats, peak memory, numerics, metadata."""

    def __init__(self, suite: str, *, quick: bool = False, run_id: str | None = None, out_root=None,
                 flush_l2: bool = True, warmup: int | None = None, reps: int | None = None,
                 dtypes: Iterable[str] | None = None, impls: Iterable[str] | None = None, log=print):
        self.suite, self.quick, self.log = suite, quick, log
        self.const = run_metadata(run_id)
        self.cuda = hw.has_cuda()
        self.writer = ResultWriter(suite, self.const["gpu_slug"], self.const["run_id"], out_root)
        self.warmup = warmup if warmup is not None else (2 if quick else 5)
        self.reps = reps  # None => adaptive (time_fn target_ms)
        self.target_ms = 60.0 if quick else 300.0
        self.dtypes = [d for d in (dtypes or (["fp32", "fp16"] if quick else list(DTYPES))) if d in DTYPES]
        self.impl_filter = tuple(impls) if impls else None
        self.flusher = L2Flusher() if (flush_l2 and self.cuda) else None
        self.dead: str | None = None  # set when a CUDA error poisoned the context
        self.counts: dict[str, int] = {}

    # ------------------------------------------------------------ helpers
    def wants(self, impl: str) -> bool:
        return self.impl_filter is None or any(impl.startswith(p) for p in self.impl_filter)

    def reference(self, fn: Callable):
        """Run the validation reference; (tensor-or-tuple | None, error message | None). Never raises."""
        try:
            return fn(), None
        except Exception as e:  # incl. OOM: numerics are then recorded as unavailable
            self._cleanup()
            return None, f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"

    def _cleanup(self):
        gc.collect()
        if self.cuda:
            _torch().cuda.empty_cache()

    def emit(self, row: dict, before=None, after=None) -> dict:
        row["meta"] = row_metadata(self.const, before, after)
        self.writer.write(row)
        self.counts[row["status"]] = self.counts.get(row["status"], 0) + 1
        return row

    # ------------------------------------------------------------ the core measurement
    def measure(self, base: dict, fn: Callable, *, ref=None, ref_err: str | None = None, tol: tuple | None = None,
                flops: float | None = None, nbytes: float | None = None, skip: str | None = None,
                op_for_tol: str | None = None, k: int | None = None, flush: bool = True) -> dict:
        """Time `fn` (zero-arg closure over preallocated inputs) and emit one row.

        `tol` overrides (atol, rtol); default comes from kernelforge.validation.tolerance(op_for_tol, dtype, k).
        """
        from .. import UnsupportedError, last_backend
        from ..validation import compare, tolerance

        torch = _torch()
        row = dict(base, suite=self.suite, flops=flops, bytes=nbytes, status="ok", message=None)
        before = hw.snapshot() if self.cuda else None
        if skip:
            row.update(status="skipped", message=skip)
            return self.emit(row)
        if self.dead:
            row.update(status="error", message=f"not run: CUDA context poisoned earlier ({self.dead})")
            return self.emit(row)
        out = None
        try:
            if self.cuda:
                torch.cuda.synchronize()
            first_ms, out = time_first_call(fn, self.cuda)
            row["first_call_ms"] = first_ms
            if base.get("backend") in ("cuda", "triton", "reference"):  # torch-native rows never touch the dispatcher
                row["resolved_backend"] = last_backend()
            if self.cuda:  # peak memory on a warm second call (excludes compile/autotune scratch)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                m0 = torch.cuda.memory_allocated()
                fn()
                torch.cuda.synchronize()
                row["peak_mem_bytes"] = torch.cuda.max_memory_allocated() - m0
            row.update(time_fn(fn, warmup=self.warmup, reps=self.reps, target_ms=self.target_ms,
                               flush=self.flusher if flush else None, cuda=self.cuda))
            if flops:
                row["tflops"] = flops / (row["median_ms"] * 1e-3) / 1e12
            if nbytes:
                row["gbps"] = nbytes / (row["median_ms"] * 1e-3) / 1e9
                peaks = self.const.get("peaks")
                if peaks:
                    row["pct_peak_bw"] = 100.0 * row["gbps"] / peaks["dram_gbs"]
        except UnsupportedError as e:
            row.update(status="unsupported", message=str(e)[:500])
        except torch.cuda.OutOfMemoryError as e:
            row.update(status="oom", message=str(e).splitlines()[0][:300])
            self._cleanup()
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            status = "unsupported" if ("No available kernel" in msg or isinstance(e, ImportError)) else "error"
            if isinstance(e, ImportError):
                msg = f"backend unavailable: {msg}"
            row.update(status=status, message=msg[:500])
            if status == "error":
                row["traceback_tail"] = traceback.format_exc().splitlines()[-4:]
            self._poison_check()
        if row["status"] == "ok":
            row["numerics"], row["passed"] = self._numerics(out, ref, ref_err, compare, tolerance, op_for_tol, tol, k,
                                                            row, base)
        del out
        return self.emit(row, before, hw.snapshot() if self.cuda else None)

    def _poison_check(self):
        if self.cuda:
            try:
                _torch().cuda.synchronize()
            except Exception as e:
                self.dead = f"{type(e).__name__}: {str(e)[:120]}"

    def _numerics(self, out, ref, ref_err, compare, tolerance, op, tol, k, row, base):
        if ref is None:
            return {"status": f"no reference ({ref_err})"}, None
        try:
            outs = out if isinstance(out, tuple) else (out,)
            refs = ref if isinstance(ref, tuple) else (ref,)
            comps = []
            for o, r in zip(outs, refs, strict=True):
                o, r, sampled = _sample(o, r)
                a, rt = tol if tol else tolerance(op, o.dtype, k)
                c = compare(o, r, op, row.get("resolved_backend") or base.get("backend", "?"), a, rt,
                            shape=base.get("shape_str", ""))
                d = c.to_dict()
                d["sampled"] = sampled
                comps.append(d)
            d = dict(comps[0])
            if len(comps) > 1:
                d["aux"] = comps[1:]
            return d, all(c["passed"] for c in comps)
        except Exception as e:
            return {"status": f"compare failed: {type(e).__name__}: {str(e)[:200]}"}, None

    def close(self):
        self.writer.close()
        self.log(f"[{self.suite}] wrote {self.writer.n} rows -> {self.writer.path}  status counts: {self.counts}")
        return self.writer.path


def _sample(o, r):
    """Evenly strided row subsample for large tensors so compare() (float64 on CPU) stays cheap."""
    if o.numel() <= NUMERICS_MAX_ELEMS:
        return o, r, False
    o2, r2 = o.reshape(-1, o.shape[-1]), r.reshape(-1, r.shape[-1])
    step = -(-o2.numel() // NUMERICS_MAX_ELEMS)
    return o2[::step], r2[::step], True


def _shape_str(d: dict) -> str:
    return "x".join(str(v) for v in d.values())


def _rand(*shape, dtype, scale=1.0):
    torch = _torch()
    return (torch.randn(*shape, device="cuda" if hw.has_cuda() else "cpu", dtype=torch.float32) * scale).to(dtype)


# ===================================================================== matmul
SQUARE = (256, 512, 1024, 2048, 4096, 8192)
RECT = ((1024, 4096, 2048), (4096, 1024, 2048), (2048, 2048, 8192), (8192, 512, 1024))  # (M, N, K)
TRANSFORMER = ((4096, 4096, 4096), (4096, 11008, 4096), (4096, 4096, 11008))  # 4096 tokens x (K -> N)
ODD = ((257, 257, 257), (1000, 1000, 1000), (1023, 1025, 1027), (127, 4097, 129))
SWEEP_SHAPES = ((1024, 1024, 1024), (4096, 4096, 4096))


def matmul_shapes(quick: bool):
    if quick:
        return [("square", (n, n, n)) for n in (256, 1024, 2048)] + [("odd", ODD[0])]
    sq = [("square+transformer" if (n, n, n) in TRANSFORMER else "square", (n, n, n)) for n in SQUARE]
    return (sq + [("rect", s) for s in RECT] + [("transformer", s) for s in TRANSFORMER if s[0] != s[1] or s[1] != s[2]]
            + [("odd", s) for s in ODD])


def _triton_configs():
    """(list of (name, cfg_dict), None) or ([], reason). Guarded: matmul_configs() may not exist yet."""
    try:
        from ..ops import triton as kt

        cfgs = kt.matmul_configs()
    except Exception as e:
        return [], f"kernelforge.ops.triton.matmul_configs unavailable: {type(e).__name__}: {str(e)[:200]}"
    if isinstance(cfgs, dict):
        return list(cfgs.items()), None
    return [(_cfg_name(c, i), c) for i, c in enumerate(cfgs)], None


def _cfg_name(c, i):
    if isinstance(c, dict):
        return "_".join(f"{k}{v}" for k, v in c.items() if isinstance(v, (int, str)))[:60] or f"cfg{i}"
    return f"cfg{i}"


def _cuda_variants():
    try:
        from ..ops import cuda as kc

        return list(kc.MATMUL_VARIANTS), None
    except Exception as e:
        return [], f"kernelforge.ops.cuda unavailable: {type(e).__name__}: {str(e)[:200]}"


def run_matmul(quick: bool = False, **kw) -> str:
    """Matmul suite. Returns the result file path."""
    b = Bench("matmul", quick=quick, **kw)
    variants, verr = _cuda_variants()
    tcfgs, terr = _triton_configs()
    if b.cuda and variants:  # build/load the extension once so first_call_ms of row 1 is not the JIT build
        try:
            t0 = time.perf_counter()
            from ..ops import cuda as kc

            kc.ext()
            b.log(f"[matmul] cuda extension ready in {time.perf_counter() - t0:.1f}s")
        except Exception as e:
            b.log(f"[matmul] cuda extension build failed: {e}")
    if not variants:
        b.emit({"suite": "matmul", "op": "matmul", "impl": "cuda:*", "backend": "cuda", "dtype": None, "shape": {},
                "shape_str": "", "status": "unsupported", "message": verr or "MATMUL_VARIANTS is empty"})
    if not tcfgs:
        b.emit({"suite": "matmul", "op": "matmul", "impl": "triton:config-sweep", "backend": "triton", "dtype": None,
                "shape": {}, "shape_str": "", "status": "unsupported", "message": terr})
    for cls, shp in matmul_shapes(quick):
        for dname in b.dtypes:
            _matmul_case(b, cls, shp, dname, variants, tcfgs)
            b._cleanup()  # locals of the case are released on return
    return str(b.close())


def _matmul_case(b: Bench, cls: str, shp: tuple, dname: str, variants: list, tcfgs: list) -> None:
    import kernelforge as kf
    from kernelforge.ops import reference as ref_ops

    torch = _torch()
    m, n, k = shp
    dt = _dt(dname)
    shape = {"M": m, "N": n, "K": k}
    base0 = {"op": "matmul", "dtype": dname, "shape": shape, "shape_str": f"{m}x{n}x{k}", "shape_class": cls}
    try:
        a, w = _rand(m, k, dtype=dt), _rand(k, n, dtype=dt)
    except Exception as e:
        b.emit({**base0, "suite": "matmul", "impl": "*", "backend": None, "status": _alloc_status(e),
                "message": f"input allocation failed: {str(e)[:200]}"})
        b._cleanup()
        return
    ref, rerr = b.reference(lambda: ref_ops.matmul(a, w, upcast=True))
    common = dict(ref=ref, ref_err=rerr, flops=F.gemm_flops(m, n, k), nbytes=F.gemm_bytes(m, n, k, dname),
                  op_for_tol="matmul", k=k)

    def go(impl, backend, fn, variant=None, config=None, skip=None, tf32=None):
        if b.wants(impl):
            b.measure({**base0, "impl": impl, "backend": backend, "variant": variant, "config": config,
                       "tf32": tf32}, fn, skip=skip, **common)

    for v in variants:
        skip = "skipped: too slow" if v == "naive" and m * n * k > NAIVE_MAX_MNK else None
        go(f"cuda:{v}", "cuda", lambda v=v: kf.matmul(a, w, backend="cuda", variant=v), variant=v, skip=skip)
    go("triton:auto", "triton", lambda: kf.matmul(a, w, backend="triton"), variant="autotuned")
    if shp in SWEEP_SHAPES and dname in ("fp16", "fp32") and (not b.quick or shp == SWEEP_SHAPES[0]):
        for name, cfg in tcfgs[: 3 if b.quick else None]:
            go(f"triton:cfg:{name}", "triton", lambda c=cfg: kf.matmul(a, w, backend="triton", config=c),
               variant="config", config=cfg)
    tf = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        go("torch:cublas", "torch", lambda: torch.matmul(a, w), variant="cublas", tf32=False)
        if dname == "fp32":  # TF32 only changes fp32 GEMMs
            torch.backends.cuda.matmul.allow_tf32 = True
            go("torch:cublas-tf32", "torch", lambda: torch.matmul(a, w), variant="cublas-tf32", tf32=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf


# ===================================================================== normalization
NORM_ROWS = (4096, 8192, 16384, 32768)
NORM_HIDDEN = (768, 1024, 2048, 4096, 8192, 16384)
EPS = {"layer_norm": 1e-5, "add_layer_norm": 1e-5, "rms_norm": 1e-6, "add_rms_norm": 1e-6}


def _norm_inputs(op, rows, hidden, dt):
    x = _rand(rows, hidden, dtype=dt)
    r = _rand(rows, hidden, dtype=dt) if op.startswith("add_") else None
    w = (1 + _rand(hidden, dtype=dt, scale=0.1)) if op != "softmax" else None
    bb = _rand(hidden, dtype=dt, scale=0.1) if op.endswith("layer_norm") else None
    return x, r, w, bb


def _norm_fns(op, x, r, w, bb):
    """{impl: (backend, closure)} -- reference = unfused PyTorch (ops.reference), native = torch.nn.functional."""
    import torch.nn.functional as Fn

    import kernelforge as kf

    e, h = EPS.get(op), x.shape[-1]
    api = {"softmax": lambda be: kf.softmax(x, backend=be),
           "layer_norm": lambda be: kf.layer_norm(x, w, bb, e, backend=be),
           "rms_norm": lambda be: kf.rms_norm(x, w, e, backend=be),
           "add_layer_norm": lambda be: kf.add_layer_norm(x, r, w, bb, e, backend=be),
           "add_rms_norm": lambda be: kf.add_rms_norm(x, r, w, e, backend=be)}[op]

    def native():
        if op == "softmax":
            return Fn.softmax(x, dim=-1)
        if op == "layer_norm":
            return Fn.layer_norm(x, (h,), w, bb, e)
        if op == "rms_norm":
            return Fn.rms_norm(x, (h,), w, e)
        s = x + r  # torch-native has no fused residual+norm: separate add, then the fused norm kernel
        return (Fn.layer_norm(s, (h,), w, bb, e) if op == "add_layer_norm" else Fn.rms_norm(s, (h,), w, e)), s

    return {"unfused-pytorch": ("reference", lambda: api("reference")), "torch-native": ("torch", native),
            "cuda": ("cuda", lambda: api("cuda")), "triton": ("triton", lambda: api("triton"))}


def _norm_ref(op, x, r, w, bb):
    from kernelforge.ops import reference as R

    e = EPS.get(op)
    return {"softmax": lambda: R.softmax(x, upcast=True),
            "layer_norm": lambda: R.layer_norm(x, w, bb, e, upcast=True),
            "rms_norm": lambda: R.rms_norm(x, w, e, upcast=True),
            "add_layer_norm": lambda: R.add_layer_norm(x, r, w, bb, e, upcast=True),
            "add_rms_norm": lambda: R.add_rms_norm(x, r, w, e, upcast=True)}[op]


def run_normalization(quick: bool = False, ops: Iterable[str] | None = None, **kw) -> str:
    b = Bench("normalization", quick=quick, **kw)
    rows_l, hid_l = ((4096,), (1024, 4096)) if quick else (NORM_ROWS, NORM_HIDDEN)
    for op in (ops or F.NORM_OPS):
        for rows in rows_l:
            for hidden in hid_l:
                for dname in b.dtypes:
                    dt = _dt(dname)
                    shape = {"rows": rows, "hidden": hidden}
                    base0 = {"op": op, "dtype": dname, "shape": shape, "shape_str": f"{rows}x{hidden}"}
                    try:
                        x, r, w, bb = _norm_inputs(op, rows, hidden, dt)
                    except Exception as e:
                        b.emit({**base0, "suite": "normalization", "impl": "*", "backend": None,
                                "status": _alloc_status(e),
                                "message": f"input allocation failed: {str(e)[:200]}"})
                        b._cleanup()
                        continue
                    ref, rerr = b.reference(_norm_ref(op, x, r, w, bb))
                    nb = F.norm_bytes(op, rows, hidden, dname, w is not None, bb is not None)
                    avoided = F.intermediate_bytes_avoided(op, rows, hidden, dname, w is not None, bb is not None)
                    for impl, (backend, fn) in _norm_fns(op, x, r, w, bb).items():
                        if not b.wants(impl):
                            continue
                        b.measure({**base0, "impl": impl, "backend": backend, "intermediate_bytes_avoided": avoided,
                                   "unfused_intermediates": F.unfused_intermediates(op, w is not None, bb is not None)},
                                  fn, ref=ref, ref_err=rerr, flops=F.norm_flops(op, rows, hidden), nbytes=nb,
                                  op_for_tol=op)
                    del x, r, w, bb, ref
                    b._cleanup()
    return str(b.close())


# ===================================================================== attention
ATTN_SEQ = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
ATTN_REF_MAX_SEQ = 8192  # numerics reference materializes B*H*N^2 fp32; skipped above this
SDPA_BACKENDS = ("MATH", "EFFICIENT_ATTENTION", "FLASH_ATTENTION", "CUDNN_ATTENTION")


def _sdpa(q, k, v, causal, name):
    import torch.nn.functional as Fn
    from torch.nn.attention import SDPBackend, sdpa_kernel

    be = getattr(SDPBackend, name)

    def fn():
        with warnings.catch_warnings(), sdpa_kernel(be):
            warnings.simplefilter("ignore")  # forced backends warn why they were skipped; status rows record it
            return Fn.scaled_dot_product_attention(q, k, v, is_causal=causal)

    return fn


def run_attention(quick: bool = False, **kw) -> str:
    b = Bench("attention", quick=quick, **kw)
    seqs, ds = ((128, 512, 1024), (64,)) if quick else (ATTN_SEQ, (64, 128))
    for n in seqs:
        for d in ds:
            for causal in (False, True):
                for dname in b.dtypes:
                    _attention_case(b, n, d, causal, dname)
                    b._cleanup()
    return str(b.close())


def _attention_case(b: Bench, n: int, d: int, causal: bool, dname: str) -> None:
    import kernelforge as kf
    from kernelforge.ops import reference as R

    dt = _dt(dname)
    bs, h = (2, 8) if n <= 4096 else (1, 8)
    shape = {"B": bs, "H": h, "N": n, "D": d}
    base0 = {"op": "attention", "dtype": dname, "shape": shape, "shape_str": f"{bs}x{h}x{n}x{d}", "causal": causal}
    try:
        q, k, v = (_rand(bs, h, n, d, dtype=dt) for _ in range(3))
    except Exception as e:
        b.emit({**base0, "suite": "attention", "impl": "*", "backend": None, "status": _alloc_status(e),
                "message": f"input allocation failed: {str(e)[:200]}"})
        b._cleanup()
        return
    ref_fn = R.attention if n <= ATTN_REF_MAX_SEQ else R.attention_chunked
    ref, rerr = b.reference(lambda: ref_fn(q, k, v, causal, None, upcast=True))
    common = dict(ref=ref, ref_err=rerr, flops=F.attention_flops(bs, h, n, d, causal),
                  nbytes=F.attention_bytes(bs, h, n, d, dname), op_for_tol="attention")
    impls = [("reference-explicit", "reference", lambda: kf.attention(q, k, v, causal, None, backend="reference")),
             ("cuda:tiled", "cuda", lambda: kf.attention(q, k, v, causal, None, backend="cuda", variant="tiled")),
             ("cuda:wmma", "cuda", lambda: kf.attention(q, k, v, causal, None, backend="cuda", variant="wmma")),
             ("triton", "triton", lambda: kf.attention(q, k, v, causal, None, backend="triton"))]
    impls += [(f"torch-sdpa:{s.split('_')[0].lower()}", "torch", _sdpa(q, k, v, causal, s)) for s in SDPA_BACKENDS]
    for impl, backend, fn in impls:
        if b.wants(impl):
            b.measure({**base0, "impl": impl, "backend": backend,
                       "sdpa_backend": impl.split(":")[1] if ":" in impl else None}, fn, **common)


SUITES = {"matmul": run_matmul, "normalization": run_normalization, "attention": run_attention}
