"""End-to-end harness checks on a real GPU (skipped without one): suites must record unavailable backends instead of
raising, timing rows must be internally consistent, and the pipeline experiment must verify its output."""

import json

import pytest

pytestmark = pytest.mark.cuda


def rows(path):
    return [json.loads(ln) for ln in open(path, encoding="utf-8")]


def test_matmul_suite_records_every_impl(tmp_path):
    from kernelforge.benchmarking import suites

    out = suites.run_matmul(quick=True, dtypes=["fp32"], impls=["cuda", "torch"], reps=3, out_root=tmp_path)
    rs = rows(out)
    by = {(r["impl"], r["shape_str"]): r for r in rs}
    cub = by[("torch:cublas", "256x256x256")]
    assert cub["status"] == "ok" and cub["passed"] is True and cub["tflops"] > 0
    assert cub["median_ms"] <= cub["p95_ms"] and cub["first_call_ms"] is not None
    assert cub["meta"]["gpu"] and cub["meta"]["versions"]["torch"] and "hostname" not in json.dumps(cub["meta"]).lower()
    tf32 = by[("torch:cublas-tf32", "1024x1024x1024")]
    assert tf32["tf32"] is True and cub["tf32"] is False  # TF32 on/off recorded per row
    assert {r["status"] for r in rs} <= {"ok", "skipped", "unsupported", "error", "oom"}


def test_missing_backend_is_a_row_not_a_crash(tmp_path):
    from kernelforge.benchmarking import suites

    out = suites.run_normalization(quick=True, dtypes=["fp16"], ops=["softmax"], impls=["cuda", "triton", "torch"],
                                   reps=3, out_root=tmp_path)
    rs = rows(out)
    assert {r["impl"] for r in rs} == {"cuda", "triton", "torch-native"}
    native = next(r for r in rs if r["impl"] == "torch-native")
    assert native["status"] == "ok" and native["gbps"] > 0 and native["passed"] is True
    for r in rs:
        assert r["status"] != "error" or r["message"]  # failures always carry their message


def test_attention_sdpa_backends_recorded_per_backend(tmp_path):
    from kernelforge.benchmarking import suites

    out = suites.run_attention(quick=True, dtypes=["fp32"], impls=["torch-sdpa"], reps=3, out_root=tmp_path)
    st = {r["sdpa_backend"]: r["status"] for r in rows(out)}
    assert st["math"] == "ok" and st["flash"] == "unsupported"  # flash has no fp32 kernel; recorded, not substituted


def test_transfers_pipeline_verifies_and_overlaps(tmp_path):
    from kernelforge.benchmarking.transfers import run_transfers

    out = run_transfers(quick=True, chunk_mb=4, chunks=6, out_root=tmp_path)
    pipe = {r["impl"]: r for r in rows(out) if r["kind"] == "pipeline"}
    assert all(r["verified"] for r in pipe.values())
    assert pipe["multi_stream-2"]["wall_ms"] < pipe["sync_pinned"]["wall_ms"]  # overlapping copies and compute wins
    assert pipe["multi_stream-2"]["overlap"] > 0.1


def test_oom_is_recorded_and_suite_continues(tmp_path):
    import torch

    from kernelforge.benchmarking.suites import Bench

    b = Bench("matmul", quick=True, out_root=tmp_path, reps=2, log=lambda *_: None)
    base = {"op": "x", "impl": "oom-probe", "backend": "torch", "dtype": "fp32", "shape": {}, "shape_str": "huge"}
    r = b.measure(base, lambda: torch.empty(2**42, dtype=torch.float32, device="cuda"))
    ok = b.measure({**base, "impl": "after"}, lambda: torch.ones(8, device="cuda"))
    b.close()
    assert r["status"] == "oom" and r["message"] and ok["status"] == "ok"
