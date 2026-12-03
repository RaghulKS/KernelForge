import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from kernelforge.ops import cuda as C

pytestmark = pytest.mark.cuda

FIELDS = {"kernel", "op", "applies_to", "block_threads", "regs_per_thread", "static_smem_bytes", "dynamic_smem_bytes",
          "total_smem_bytes", "local_bytes_per_thread", "max_threads_per_block", "active_blocks_per_sm",
          "active_warps_per_sm", "max_warps_per_sm", "theoretical_occupancy"}


def test_occupancy_report_rows_are_consistent():
    rows = C.ext().occupancy_report()
    assert rows and all(FIELDS <= set(r) for r in rows)
    ops = {r["op"] for r in rows}
    assert {"matmul:naive", "matmul:tiled", "matmul:regblock", "matmul:wmma", "matmul:wmma_pipe", "matmul:mma_pipe", "softmax",
            "layer_norm", "rms_norm", "add_layer_norm", "add_rms_norm", "rms_norm_backward", "attention:tiled",
            "attention:wmma"} <= ops
    for r in rows:
        assert r["regs_per_thread"] > 0 and r["block_threads"] > 0
        assert r["active_blocks_per_sm"] >= 1, r  # every launched configuration must fit on an SM
        assert r["active_warps_per_sm"] == r["active_blocks_per_sm"] * -(-r["block_threads"] // 32)
        assert 0 < r["theoretical_occupancy"] <= 1.0
        assert r["theoretical_occupancy"] == pytest.approx(r["active_warps_per_sm"] / r["max_warps_per_sm"])
        assert r["total_smem_bytes"] == r["static_smem_bytes"] + r["dynamic_smem_bytes"]
        assert r["block_threads"] <= r["max_threads_per_block"]
        assert r["kernel"] != "?"  # cudaFuncGetName + demangle worked
    # keys are unique per (kernel, block size, dynamic smem)
    keys = [(r["kernel"], r["block_threads"], r["dynamic_smem_bytes"]) for r in rows]
    assert len(keys) == len(set(keys))


def test_occupancy_report_matches_the_block_sizes_the_launch_uses():
    """The registry mirrors the launch code: an aligned bf16 4096-wide row uses the vector kernel with 512 threads."""
    rows = C.ext().occupancy_report()
    hit = [r for r in rows if r["op"] == "layer_norm" and "bf16 N=4096 vector" in r["applies_to"]]
    assert len(hit) == 1 and hit[0]["block_threads"] == 512 and "layernorm_vec_kernel" in hit[0]["kernel"]
    pipe = [r for r in rows if r["op"] == "matmul:wmma_pipe" and "fp16 3-stage aligned" in r["applies_to"]]
    assert len(pipe) == 1 and pipe[0]["dynamic_smem_bytes"] == 56832 and pipe[0]["block_threads"] == 256


def test_occupancy_script_writes_json(tmp_path: Path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "profiling" / "occupancy_report.py"
    out = tmp_path / "occ.json"
    subprocess.run([sys.executable, str(script), "--out", str(out)], check=True, capture_output=True)
    doc = json.loads(out.read_text())
    assert "not achieved occupancy" in doc["label"] and doc["gpu"] == torch.cuda.get_device_name()
    assert len(doc["kernels"]) == len(C.ext().occupancy_report())
