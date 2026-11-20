"""Parsers for nsys / ncu output. The CSV text below is a hand-written format fixture (test-only), not measured data."""

import pytest

from kernelforge.profiling import ncu, nsys

TRACE = """Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Strm,Name
0,100,1,,,,,,,7,[CUDA memcpy Host-to-Device]
50,100,2,1,1,1,32,1,1,8,my_kernel
200,100,3,1,1,1,32,1,1,8,my_kernel
250,100,4,,,,,,,9,[CUDA memcpy Device-to-Host]
400,10,5,,,,,,,7,[CUDA memset]
"""


def test_gpu_trace_overlap_intervals():
    iv = nsys.parse_gpu_trace("Generating something\n" + TRACE)
    assert [x.kind for x in iv] == ["copy", "kernel", "kernel", "copy"]  # memset ignored
    st = nsys.overlap_stats(iv)
    # kernels [50,150] [200,300]; copies [0,100] [250,350] -> overlap 50 + 50 = 100 ns
    assert st["overlap_ms"] == pytest.approx(100 / 1e6)
    assert st["copy_busy_ms"] == pytest.approx(200 / 1e6) and st["kernel_busy_ms"] == pytest.approx(200 / 1e6)
    assert st["overlap_frac_of_copy"] == pytest.approx(0.5) and st["span_ms"] == pytest.approx(350 / 1e6)


def test_overlap_none_when_serial():
    iv = [nsys.Interval(0, 10, "copy"), nsys.Interval(10, 20, "kernel"), nsys.Interval(20, 30, "copy")]
    st = nsys.overlap_stats(iv)
    assert st["overlap_ms"] == 0 and st["overlap_frac_of_copy"] == 0
    assert nsys.overlap_stats([])["overlap_frac_of_copy"] is None


def test_union_merges_overlapping_intervals():
    assert nsys._union([(0, 5), (3, 8), (10, 12)]) == [(0, 8), (10, 12)]
    assert nsys._intersection_len([(0, 8)], [(5, 20)]) == 3


RAW = (
    '"ID","Kernel Name","gpu__time_duration.sum","launch__registers_per_thread","sm__warps_active.avg.pct_of_peak_'
    'sustained_active","sm__maximum_warps_per_active_cycle_pct","dram__bytes_read.sum","dram__bytes_write.sum"\n'
    '"","","usecond","register/thread","%","%","Mbyte","Kbyte"\n'
    '"0","matmul_naive_kernel(float const*, float*)","1,234.5","32","65.5","100","12.5","500"\n'
)


def test_ncu_raw_csv_parse_units_and_missing_metrics():
    k = ncu.parse_raw_csv("==PROF== Connected\n" + RAW)[0]
    assert k["kernel"].startswith("matmul_naive") and k["registers_per_thread"] == 32
    assert k["duration_ns"] == pytest.approx(1_234_500) and k["duration_us"] == pytest.approx(1234.5)
    assert k["achieved_occupancy_pct"] == 65.5 and k["theoretical_occupancy_pct"] == 100
    assert k["dram_bytes_read"] == pytest.approx(12.5e6) and k["dram_bytes_write"] == pytest.approx(5e5)
    assert k["dram_bytes_total"] == pytest.approx(13e6)  # derived when only read/write are present
    assert k["tensor_pipe_pct"] is None and k["bank_conflicts"] is None  # absent metrics stay null


def test_ncu_build_cmd_uses_discovered_sections():
    info = {"sections": ["SpeedOfLight", "Occupancy"], "metrics": ["dram__bytes_read"]}
    cmd = ncu.build_cmd(["python", "x.py"], __import__("pathlib").Path("out"), kernel_regex="matmul", launch_skip=1,
                        launch_count=2, info=info)
    assert cmd.count("--section") == 2 and "regex:matmul" in cmd and cmd[-2:] == ["python", "x.py"]
    assert cmd[cmd.index("--launch-skip") + 1] == "1" and cmd[cmd.index("--launch-count") + 1] == "2"
    assert "dram__bytes_read.sum" in cmd[cmd.index("--metrics") + 1]
    assert "dram__bytes_write.sum" not in cmd[cmd.index("--metrics") + 1]  # not offered by this (fake) ncu
