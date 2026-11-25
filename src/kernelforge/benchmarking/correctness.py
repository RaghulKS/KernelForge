"""Compact correctness sweep behind `kernelforge validate`.

Calls the public API with the requested backend, compares against ``ops.reference.<op>(..., upcast=True)`` using
``kernelforge.validation`` tolerances (never loosened here), and writes one Comparison dict per case to
benchmarks/results/correctness/<gpu-slug>-<run_id>.jsonl. Unsupported cases are recorded, not counted as failures.
"""

from __future__ import annotations

from .. import hardware as hw
from .metadata import row_metadata, run_metadata
from .results import ResultWriter

OPS = ("matmul", "softmax", "layer_norm", "rms_norm", "add_layer_norm", "add_rms_norm", "attention")
DTYPES = ("float32", "float16", "bfloat16")
SHORT = {"float32": "fp32", "float16": "fp16", "bfloat16": "bf16"}
MATMUL_SHAPES = ((1, 1, 1), (7, 13, 5), (64, 64, 64), (127, 129, 131), (256, 300, 200), (1024, 1024, 1024),
                 (4096, 32, 4096))
ROW_SHAPES = ((1, 1), (3, 7), (64, 1000), (256, 4096), (32, 16384), (2, 3, 512))
ATTN_SHAPES = ((1, 1, 1, 64), (1, 2, 33, 64), (2, 4, 128, 64), (1, 2, 257, 128), (1, 4, 1024, 64))
QUICK = {"matmul": MATMUL_SHAPES[2:5], "row": ROW_SHAPES[1:4], "attn": ATTN_SHAPES[2:4]}


def _cases(op: str, quick: bool):
    """Yield (shape_label, tensors-builder-kwargs) tuples: (label, dict(shape=..., extra))."""
    if op == "matmul":
        for s in (QUICK["matmul"] if quick else MATMUL_SHAPES):
            yield f"{s[0]}x{s[1]}x{s[2]}", {"mnk": s}
        yield "3x64x50x70(batched)", {"mnk": (64, 70, 50), "batch": 3}
    elif op == "attention":
        for s in (QUICK["attn"] if quick else ATTN_SHAPES):
            for causal in (False, True):
                yield f"{'x'.join(map(str, s))}{'-causal' if causal else ''}", {"shape": s, "causal": causal}
    else:
        for s in (QUICK["row"] if quick else ROW_SHAPES):
            yield "x".join(map(str, s)), {"shape": s}
        if op == "softmax":
            yield "64x1000(logits*30)", {"shape": (64, 1000), "scale": 30.0}


def _build(op, spec, dt, dev):
    import torch

    r = lambda *s, sc=1.0: (torch.randn(*s, device=dev, dtype=torch.float32) * sc).to(dt)  # noqa: E731
    if op == "matmul":
        m, n, k = spec["mnk"]
        bt = (spec["batch"],) if "batch" in spec else ()
        return (r(*bt, m, k), r(*bt, k, n)), {}, k
    if op == "attention":
        q, k, v = (r(*spec["shape"]) for _ in range(3))
        return (q, k, v, spec["causal"], None), {}, None
    sh = spec["shape"]
    x = r(*sh, sc=spec.get("scale", 1.0))
    w = 1 + r(sh[-1], sc=0.1)
    b = r(sh[-1], sc=0.1)
    return {"softmax": (x,), "layer_norm": (x, w, b, 1e-5), "rms_norm": (x, w, 1e-6),
            "add_layer_norm": (x, r(*sh), w, b, 1e-5), "add_rms_norm": (x, r(*sh), w, 1e-6)}[op], {}, None


def run_validate(operator: str, backend: str, quick: bool = False, variants: list[str] | None = None, run_id=None,
                 out_root=None, log=print) -> tuple[str, dict]:
    """Returns (jsonl path, {"total","passed","failed","unsupported","errors"})."""
    import torch

    import kernelforge as kf
    from kernelforge.validation import compare, tolerance

    from ..ops import reference as ref_mod

    dev = "cuda" if hw.has_cuda() else "cpu"
    const = run_metadata(run_id)
    w = ResultWriter("correctness", const["gpu_slug"], const["run_id"], out_root)
    tally = {"total": 0, "passed": 0, "failed": 0, "unsupported": 0, "errors": 0}
    for op in (OPS if operator == "all" else (operator,)):
        vlist: list[str | None] = [None]
        if op == "matmul" and backend == "cuda":
            try:
                from ..ops import cuda as kc

                vlist = [v for v in kc.MATMUL_VARIANTS if not variants or v in variants]
            except Exception:
                vlist = [None]
        for variant in vlist:
            for label, spec in _cases(op, quick):
                for dname in DTYPES:
                    dt = getattr(torch, dname)
                    tally["total"] += 1
                    row = {"suite": "correctness", "op": op, "backend": backend, "variant": variant,
                           "impl": f"{backend}:{variant}" if variant else backend, "dtype": SHORT[dname],
                           "shape_str": label, "status": "ok", "message": None}
                    try:
                        args, _, k = _build(op, spec, dt, dev)
                        kw = {"variant": variant} if variant else {}
                        out = getattr(kf, op)(*args, backend=backend, **kw)
                        ref = getattr(ref_mod, op)(*args, upcast=True)
                        outs = out if isinstance(out, tuple) else (out,)
                        refs = ref if isinstance(ref, tuple) else (ref,)
                        comps = []
                        for o, r in zip(outs, refs, strict=True):
                            a, rt = tolerance(op, o.dtype, k)
                            comps.append(compare(o, r, op, row["impl"], a, rt, shape=label).to_dict())
                        row.update(comps[0])
                        row.update(backend=backend, dtype=SHORT[dname])
                        row.update(passed=all(c["passed"] for c in comps), resolved_backend=kf.last_backend())
                        if len(comps) > 1:
                            row["aux"] = comps[1:]
                        tally["passed" if row["passed"] else "failed"] += 1
                    except (kf.UnsupportedError, ImportError) as e:
                        pre = "backend unavailable: " if isinstance(e, ImportError) else ""
                        row.update(status="unsupported", message=(pre + str(e))[:400], passed=None)
                        tally["unsupported"] += 1
                    except Exception as e:
                        row.update(status="error", message=f"{type(e).__name__}: {str(e)[:400]}", passed=False)
                        tally["errors"] += 1
                    row["meta"] = row_metadata(const, None, None)
                    w.write(row)
                    if row.get("passed") is False:
                        why = row["message"] or f"max_abs={row['max_abs']:.3e} violation={row['worst_violation']:.2f}"
                        log(f"FAIL {op}[{row['impl']}] {dname} {label}: {why}")
    w.close()
    return str(w.path), tally
