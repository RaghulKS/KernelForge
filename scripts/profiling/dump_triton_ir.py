#!/usr/bin/env python
"""Compile the Triton matmul and attention kernels for one config each and dump every compiler stage.

For each kernel writes TTIR, TTGIR, LLIR, PTX (+ SASS when cuobjdump is on PATH) under
``<out>/<kernel>/`` and records instruction counts in ``<out>/summary.json``:

* PTX ``mma.sync`` instructions (Tensor Core ops: fp16/bf16 -> m16n8k16, tf32 -> m16n8k8) and ``ldmatrix``,
  ``cp.async`` (the software pipeline), ``fma.rn.f32``;
* SASS ``HMMA`` (Tensor Core) vs ``FFMA`` (CUDA-core fp32) when SASS is available.

The point is to verify from the generated code that fp16/bf16 use Tensor Cores and that the fp32
``input_precision="ieee"`` path does not. A tiny probe kernel compiled with ``tf32`` is the positive control
for "an fp32 dot *can* lower to Tensor Core instructions".

Run on a GPU node:  python scripts/profiling/dump_triton_ir.py [--out DIR] [--stages ttgir,ptx] [--save a,b]
"""

import argparse
import importlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import torch
import triton.language as tl

import triton

mm = importlib.import_module("kernelforge.ops.triton.matmul")
at = importlib.import_module("kernelforge.ops.triton.attention")

ROOT = Path(__file__).resolve().parents[2]
EXT = {"ttir": "ttir", "ttgir": "ttgir", "llir": "ll", "ptx": "ptx", "sass": "sass"}
MM_CFG = dict(zip(mm._KEYS, (128, 128, 32, 8, 4, 3), strict=True))  # fits smem for fp16/bf16
MM_CFG_FP32 = dict(zip(mm._KEYS, (64, 64, 32, 8, 4, 4), strict=True))  # fits smem for fp32
AT_CFG = dict(BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2)  # fits smem for fp32 at D=64


@triton.jit
def _dot_probe(a_ptr, b_ptr, c_ptr, PREC: tl.constexpr):
    i = tl.arange(0, 64)
    k = tl.arange(0, 32)
    a = tl.load(a_ptr + i[:, None] * 32 + k[None, :])
    b = tl.load(b_ptr + k[:, None] * 64 + i[None, :])
    tl.store(c_ptr + i[:, None] * 64 + i[None, :], tl.dot(a, b, input_precision=PREC))


def compile_matmul(dtype, cfg):
    M = N = K = 256
    a = torch.randn(M, K, device="cuda").to(dtype)
    b = torch.randn(K, N, device="cuda").to(dtype)
    c = torch.empty(M, N, device="cuda", dtype=dtype)
    grid = (triton.cdiv(M, cfg["BLOCK_M"]) * triton.cdiv(N, cfg["BLOCK_N"]), 1)
    return mm._matmul_fixed[grid](a, b, c, M, N, K, 0, K, 1, 0, N, 1, 0, N, 1, BLOCK_M=cfg["BLOCK_M"],
                                  BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"], GROUP_M=cfg["GROUP_M"],
                                  num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])


def compile_attention(dtype, causal, d=64):
    n = 256
    q, k, v = (torch.randn(1, 2, n, d, device="cuda").to(dtype) for _ in range(3))
    o = torch.empty_like(q)
    grid = (triton.cdiv(n, AT_CFG["BLOCK_M"]), 2)
    # .fn is the underlying JITFunction: bypasses the autotuner so exactly one config is compiled
    return at._attn_fwd.fn[grid](q, k, v, o, n, 256, 0.125 * at.LOG2E, D=d, CAUSAL=causal, **AT_CFG)


def compile_probe(prec):
    a = torch.randn(64, 32, device="cuda")
    b = torch.randn(32, 64, device="cuda")
    c = torch.empty(64, 64, device="cuda")
    return _dot_probe[(1,)](a, b, c, PREC=prec, num_warps=4)


KERNELS = {
    "matmul_fp16": lambda: compile_matmul(torch.float16, MM_CFG),
    "matmul_bf16": lambda: compile_matmul(torch.bfloat16, MM_CFG),
    "matmul_fp32_ieee": lambda: compile_matmul(torch.float32, MM_CFG_FP32),
    "attention_fp16_d64_causal": lambda: compile_attention(torch.float16, True),
    "attention_bf16_d64": lambda: compile_attention(torch.bfloat16, False),
    "attention_fp32_ieee_d64": lambda: compile_attention(torch.float32, False),
    "probe_dot_fp32_tf32": lambda: compile_probe("tf32"),
    "probe_dot_fp32_ieee": lambda: compile_probe("ieee"),
}


def ptx_counts(ptx: str) -> dict:
    ops = Counter(m.group(1) for m in re.finditer(r"^\s*(mma\.sync\.[\w.]+)", ptx, re.M))
    return {
        "mma_sync_total": sum(ops.values()),
        "mma_sync_by_op": dict(ops),
        "ldmatrix": len(re.findall(r"^\s*ldmatrix\.", ptx, re.M)),
        "cp_async": len(re.findall(r"^\s*cp\.async\.", ptx, re.M)),
        "fma_f32": len(re.findall(r"^\s*fma\.rn\.f32", ptx, re.M)),
        "ex2_approx": len(re.findall(r"^\s*ex2\.approx", ptx, re.M)),
    }


def sass_of(cubin: bytes) -> str | None:
    tool = shutil.which("cuobjdump")
    if tool is None:
        return None
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin)
    try:
        return subprocess.run([tool, "-sass", f.name], capture_output=True, text=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        return f"cuobjdump failed: {e.stderr}"
    finally:
        Path(f.name).unlink(missing_ok=True)


def sass_counts(sass: str) -> dict:
    return {"HMMA": len(re.findall(r"\bHMMA\.", sass)), "FFMA": len(re.findall(r"\bFFMA\b", sass)),
            "LDGSTS": len(re.findall(r"\bLDGSTS\b", sass)), "MUFU_EX2": len(re.findall(r"\bMUFU\.EX2\b", sass))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "traces" / "triton_ir")
    ap.add_argument("--stages", default="ttir,ttgir,llir,ptx,sass", help="comma list of stages to write to disk")
    ap.add_argument("--save", default="all", help="comma list of kernel names whose files are written")
    ap.add_argument("--kernels", default="all")
    args = ap.parse_args()
    stages = [s for s in args.stages.split(",") if s]
    names = list(KERNELS) if args.kernels == "all" else args.kernels.split(",")
    save = set(KERNELS) if args.save == "all" else set(args.save.split(","))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"triton": triton.__version__, "torch": torch.__version__, "device": torch.cuda.get_device_name(),
               "capability": list(torch.cuda.get_device_capability()), "kernels": {}}
    for name in names:
        k = KERNELS[name]()
        asm = k.asm
        texts = {s: asm[s] for s in ("ttir", "ttgir", "llir", "ptx") if s in asm}
        sass = sass_of(asm["cubin"]) if "cubin" in asm else None
        if sass is not None:
            texts["sass"] = sass
        rec = {"ptx": ptx_counts(texts["ptx"]), "n_regs": k.n_regs, "n_spills": k.n_spills,
               "shared_bytes": k.metadata.shared, "num_warps": k.metadata.num_warps,
               "num_stages": getattr(k.metadata, "num_stages", None)}
        if sass is not None:
            rec["sass"] = sass_counts(sass)
        summary["kernels"][name] = rec
        if name in save:
            d = args.out / name
            d.mkdir(parents=True, exist_ok=True)
            for s in stages:
                if s in texts:
                    (d / f"{name}.{EXT[s]}").write_text(texts[s])
        print(f"{name}: PTX mma.sync={rec['ptx']['mma_sync_total']} {rec['ptx']['mma_sync_by_op']} "
              f"fma.f32={rec['ptx']['fma_f32']} SASS={rec.get('sass', 'n/a')} regs={k.n_regs} smem={k.metadata.shared}")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
