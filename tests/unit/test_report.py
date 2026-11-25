"""Report generation from a tiny SYNTHETIC fixture. TEST-ONLY data: it lives under tests/ and is generated into a
tmp dir; it must never be copied into benchmarks/results (the report itself never fabricates data)."""

import json

import pytest

from kernelforge.reporting import report
from kernelforge.reporting.data import load

META = {"run_id": "TESTONLY", "gpu": "NVIDIA L40S", "gpu_slug": "l40s", "git_sha": "test",
        "versions": {"torch": "x"}}


def mm(impl, dtype, n, tflops, **kw):
    flops = 2.0 * n**3
    return {"suite": "matmul", "op": "matmul", "impl": impl, "dtype": dtype, "shape": {"M": n, "N": n, "K": n},
            "shape_str": f"{n}x{n}x{n}", "shape_class": "square", "status": "ok", "flops": flops,
            "bytes": 3.0 * n * n * 4, "median_ms": flops / max(tflops, 1e-9) / 1e9,
            "p95_ms": flops / max(tflops, 1e-9) / 1e9 * 1.1,
            "tflops": tflops, "numerics": {"rel_l2": 1e-7, "max_abs": 1e-6, "worst_violation": 0.1, "passed": True},
            "passed": True, "meta": META, "synthetic": True, **kw}


def write(root, suite, rows):
    d = root / suite
    d.mkdir(parents=True)
    (d / "l40s-TESTONLY.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


@pytest.fixture
def results(tmp_path):
    root = tmp_path / "results"
    rows = [mm(i, d, n, t) for n in (256, 1024) for d in ("fp32", "fp16")
            for i, t in (("cuda:naive", 3.0), ("torch:cublas", 40.0), ("cuda:wmma", 90.0))]
    rows.append({**mm("triton:auto", "fp16", 1024, 0), "status": "unsupported", "tflops": None,
                 "message": "backend unavailable: test"})
    rows.append({**mm("cuda:tiled", "fp32", 8192, 0), "status": "skipped", "message": "skipped: too slow"})
    write(root, "matmul", rows)
    return root


def test_report_from_synthetic_fixture(results, tmp_path):
    out = report.generate(results, tmp_path / "reports")
    html = (tmp_path / "reports" / "index.html").read_text(encoding="utf-8")
    assert out["plots"] >= 4 and (tmp_path / "reports" / "plots" / "matmul_shape.png").stat().st_size > 1000
    assert (tmp_path / "reports" / "plots" / "cuda_progress.png").exists()
    assert "kfFilter" in html and "<script>" in html and "filter rows" in html  # tiny inline JS filter box
    assert "skipped: too slow" in html and "backend unavailable: test" in html  # non-ok cases are shown
    assert report.PENDING in html  # sections without data (attention, ncu, ...) say so explicitly
    md = (tmp_path / "reports" / "summary.md").read_text(encoding="utf-8")
    assert "matmul 1024^3 fp16" in md and "cuda:wmma 90.00" in md


def test_report_with_no_data_is_all_pending(tmp_path):
    (tmp_path / "results").mkdir()
    out = report.generate(tmp_path / "results", tmp_path / "reports")
    html = (tmp_path / "reports" / "index.html").read_text(encoding="utf-8")
    assert out["plots"] == 0 and html.count(report.PENDING) >= len(report.SECTIONS) - 1
    assert not list((tmp_path / "reports" / "plots").glob("*.png"))  # nothing is drawn without measurements
    assert report.PENDING in (tmp_path / "reports" / "summary.md").read_text(encoding="utf-8")


def test_latest_run_wins_per_measurement_key(tmp_path):
    root = tmp_path / "results"
    old, new = mm("cuda:naive", "fp32", 256, 1.0), mm("cuda:naive", "fp32", 256, 2.0)
    old["meta"] = {**META, "run_id": "20260101T000000Z"}
    new["meta"] = {**META, "run_id": "20260102T000000Z"}
    write(root, "matmul", [new, old])
    D = load(root)
    assert [r["tflops"] for r in D.ok("matmul")] == [2.0]


def test_microbench_rows_without_status_are_loaded(tmp_path):
    root = tmp_path / "results"
    write(root, "microbench", [{"bench": "copy", "variant": "kernel_f32", "bytes": 1, "gbps": 5.0, "ok": True,
                                "median_ms": 1.0}])
    D = load(root)
    assert D.ok("microbench")[0]["impl"] == "copy:kernel_f32"
