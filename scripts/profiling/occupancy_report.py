"""Theoretical occupancy of every native CUDA kernel instance, from the CUDA occupancy API (run on a GPU node).

    python scripts/profiling/occupancy_report.py [--out benchmarks/traces/occupancy/<gpu-slug>.json] [--table]

THEORETICAL occupancy (cudaOccupancyMaxActiveBlocksPerMultiprocessor: how many blocks CAN be resident per SM given
registers, shared memory and block size), NOT achieved occupancy (resident warps actually sampled while the kernel
runs), which needs Nsight Compute counters (blocked on Amarel: ERR_NVGPUCTRPERM).

The list comes from the extension itself (`ext().occupancy_report()`): every .cu file registers the template instances
its host code launches, with the real block size and dynamic shared memory; norm / softmax kernels are listed for
representative row lengths using the same selection code as the launch path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from kernelforge.hardware import gpu_slug
from kernelforge.ops import cuda as C

LABEL = ("theoretical occupancy (CUDA occupancy API: cudaOccupancyMaxActiveBlocksPerMultiprocessor), "
         "not achieved occupancy (needs Nsight Compute counters)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", help="default: benchmarks/traces/occupancy/<gpu-slug>.json")
    p.add_argument("--table", action="store_true", help="also print a table")
    a = p.parse_args(argv)

    prop = torch.cuda.get_device_properties(0)
    slug = gpu_slug(prop.name)
    rows = C.ext().occupancy_report()
    rows.sort(key=lambda r: (r["op"], r["kernel"], r["block_threads"]))
    doc = {
        "label": LABEL,
        "gpu": prop.name,
        "gpu_slug": slug,
        "compute_capability": f"{prop.major}.{prop.minor}",
        "sm_count": prop.multi_processor_count,
        "max_threads_per_sm": prop.max_threads_per_multi_processor,
        "regs_per_sm": prop.regs_per_multiprocessor,
        "shared_mem_per_sm_bytes": getattr(prop, "shared_memory_per_multiprocessor", None),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "kernels": rows,
    }
    out = Path(a.out) if a.out else Path(__file__).resolve().parents[2] / "benchmarks/traces/occupancy" / f"{slug}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    print(f"{LABEL}\n{prop.name} sm_{prop.major}{prop.minor}, {len(rows)} kernel instances -> {out}")
    if a.table:
        print(f"{'op':20s}{'kernel':64s}{'thr':>5s}{'regs':>5s}{'smem':>8s}{'local':>6s}{'blk/SM':>7s}{'occ':>7s}  applies_to")
        for r in rows:
            k = r["kernel"].replace("(anonymous namespace)::", "").replace("__nv_bfloat16", "bf16").replace("__half", "fp16")
            k = k.split("(")[0]
            print(f"{r['op']:20s}{k[:63]:64s}{r['block_threads']:5d}{r['regs_per_thread']:5d}{r['total_smem_bytes']:8d}"
                  f"{r['local_bytes_per_thread']:6d}{r['active_blocks_per_sm']:7d}{r['theoretical_occupancy']:7.2f}  "
                  f"{r['applies_to'][:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
