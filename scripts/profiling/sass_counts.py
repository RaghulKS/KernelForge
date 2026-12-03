"""Count selected SASS opcodes per kernel in the built kernelforge_C extension (cuobjdump -sass).

Evidence that source-level changes produced the intended machine code: LDG.E.128 (vectorized loads),
LDGSTS (cp.async), LDSM (ldmatrix), HMMA (Tensor Core MMA), FFMA, BAR, local-memory spills (LDL/STL).

    python scripts/profiling/sass_counts.py [--out benchmarks/traces/sass/<gpu>.txt]
"""

from __future__ import annotations

import argparse
import re
import subprocess
from collections import Counter
from pathlib import Path

import torch

import kernelforge.ops.cuda as C

OPS = ["LDG.E.128", "LDG.E", "STG.E.128", "STG.E", "LDGSTS", "LDS", "LDS.128", "LDSM", "STS", "HMMA", "FFMA",
       "BAR", "MUFU", "LDL", "STL"]


def classify(op: str) -> str | None:
    base, wide = op.split(".")[0], ".128" in op
    if base in ("LDGSTS", "LDSM"):
        return base
    if base in ("LDG", "STG"):
        return f"{base}.E.128" if wide else f"{base}.E"
    if base == "LDS":
        return "LDS.128" if wide else "LDS"
    return base if base in OPS else None


def demangle(names: list[str]) -> list[str]:
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return [re.sub(r"\(.*\)$", "", n).replace("__nv_bfloat16", "bf16").replace("__half", "fp16") for n in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    so = Path(C.ext().__file__)
    sass = subprocess.run(["cuobjdump", "-sass", str(so)], capture_output=True, text=True, check=True).stdout
    funcs = re.split(r"\n\s*Function : (\S+)\n", sass)[1:]
    names, bodies = funcs[0::2], funcs[1::2]
    rows = []
    for name, body in zip(demangle(names), bodies, strict=True):
        ops = re.findall(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", body)
        c = Counter(k for k in map(classify, ops) if k)
        c["ninstr"] = len(ops)
        rows.append((name, c))
    gpu = torch.cuda.get_device_name().replace("NVIDIA ", "").lower().replace(" ", "-")
    cc = "".join(map(str, torch.cuda.get_device_capability()))
    lines = [f"# cuobjdump -sass {so.name} on {torch.cuda.get_device_name()} (sm_{cc})",
             f"{'kernel':60s}" + "".join(f"{k:>10s}" for k in OPS + ["ninstr"])]
    lines += [f"{n[:60]:60s}" + "".join(f"{c[k]:10d}" for k in OPS + ["ninstr"]) for n, c in sorted(rows)]
    out = Path(args.out or f"benchmarks/traces/sass/{gpu}.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} kernels -> {out}")


if __name__ == "__main__":
    main()
