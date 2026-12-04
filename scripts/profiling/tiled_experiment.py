"""Why does shared-memory tiling alone not beat the naive GEMM on this GPU?  (run on a GPU node)

    python scripts/profiling/tiled_experiment.py [--n 4096] [--jsonl FILE]

Builds standalone fp32 kernels with torch's load_inline (not part of the kernelforge extension) that differ in ONE
thing at a time and reports TFLOPS plus the real SASS instruction mix (cuobjdump) of each kernel:

  naive            one output per thread, A / B read straight from global memory (the production `naive` kernel)
  tiled_u1         32x32 smem tiles, one output per thread, inner k loop NOT unrolled (loop overhead visible)
  tiled_u32        same, inner loop fully unrolled (the production `tiled` kernel's structure)
  tiled_t2x2       32x32 tile, 2x2 outputs per thread (register blocking, 256 threads)
  tiled_t4x4       64x64 tile, 4x4 outputs per thread
  tiled_t8x8       128x128 tile, 8x8 outputs per thread (the structure of `regblock`, scalar LDS)

Hypothesis: with one output per thread every FFMA needs two operand loads, whether they come from L1 (naive: LDG) or
from shared memory (tiled: LDS). Tiling only changes WHERE the operands come from, not the number of load instructions
per FMA (2 : 1), and on Ampere/Ada L1 and shared memory are the same SRAM behind the same load/store pipe, so the load
pipe, not DRAM, is the limit. Register blocking (TMxTN outputs per thread -> (TM+TN) loads per TM*TN FMAs) is what changes
the ratio. The SASS LDS:FFMA column and the TFLOPS column below test exactly that.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter

import torch
from torch.utils.cpp_extension import load_inline

from kernelforge.benchmarking.timer import L2Flusher, time_fn

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>
#include <vector>
#include <string>

__global__ void naive_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int M, int N, int K) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc += a[(size_t)m * K + k] * b[(size_t)k * N + n];
  c[(size_t)m * N + n] = acc;
}

// BMxBN block tile, BK-deep smem tiles, TMxTN outputs per thread (interleaved so LDS stays conflict-free).
template <int BM, int BN, int BK, int TM, int TN, int UNROLL>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
tiled_k(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int M, int N, int K) {
  constexpr int NX = BN / TN, NY = BM / TM, NT = NX * NY;
  __shared__ float As[BM][BK + 1];
  __shared__ float Bs[BK][BN];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * NX + tx;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = tid; i < BM * BK; i += NT) {
      const int r = i / BK, cc = i % BK;
      As[r][cc] = (m0 + r < M && k0 + cc < K) ? a[(size_t)(m0 + r) * K + k0 + cc] : 0.f;
    }
    for (int i = tid; i < BK * BN; i += NT) {
      const int r = i / BN, cc = i % BN;
      Bs[r][cc] = (k0 + r < K && n0 + cc < N) ? b[(size_t)(k0 + r) * N + n0 + cc] : 0.f;
    }
    __syncthreads();
#pragma unroll UNROLL
    for (int k = 0; k < BK; ++k) {
      float af[TM], bf[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) af[i] = As[ty + i * NY][k];
#pragma unroll
      for (int j = 0; j < TN; ++j) bf[j] = Bs[k][tx + j * NX];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += af[i] * bf[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int r = m0 + ty + i * NY, cc = n0 + tx + j * NX;
      if (r < M && cc < N) c[(size_t)r * N + cc] = acc[i][j];
    }
}

template <int BM, int BN, int BK, int TM, int TN, int UNROLL>
void launch_t(const float* a, const float* b, float* c, int M, int N, int K) {
  dim3 block(BN / TN, BM / TM), grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  tiled_k<BM, BN, BK, TM, TN, UNROLL><<<grid, block>>>(a, b, c, M, N, K);
}

std::vector<std::string> names() {
  return {"naive", "tiled_u1", "tiled_u32", "tiled_t2x2", "tiled_t4x4", "tiled_t8x8"};
}

at::Tensor run(const at::Tensor& A, const at::Tensor& B, int64_t variant) {
  const int M = A.size(0), K = A.size(1), N = B.size(1);
  auto C = at::empty({M, N}, A.options());
  const float *a = A.data_ptr<float>(), *b = B.data_ptr<float>();
  float* c = C.data_ptr<float>();
  switch (variant) {
    case 0: naive_k<<<dim3((N + 31) / 32, (M + 7) / 8), dim3(32, 8)>>>(a, b, c, M, N, K); break;
    case 1: launch_t<32, 32, 32, 1, 1, 1>(a, b, c, M, N, K); break;
    case 2: launch_t<32, 32, 32, 1, 1, 32>(a, b, c, M, N, K); break;
    case 3: launch_t<32, 32, 32, 2, 2, 32>(a, b, c, M, N, K); break;
    case 4: launch_t<64, 64, 32, 4, 4, 32>(a, b, c, M, N, K); break;
    case 5: launch_t<128, 128, 32, 8, 8, 32>(a, b, c, M, N, K); break;
    default: TORCH_CHECK(false, "bad variant");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return C;
}
"""
CPP_SRC = "std::vector<std::string> names(); at::Tensor run(const at::Tensor&, const at::Tensor&, int64_t);"


def sass_mix(so: str) -> dict[str, Counter]:
    txt = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
    out: dict[str, Counter] = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = Counter()
            continue
        m = re.match(r"\s*/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)
        if m and cur:
            out[cur][m.group(1).split(".")[0]] += 1
    return out


def kernel_for(variant: int, mix: dict[str, Counter]) -> Counter:
    key = ["naive_k", "tiled_kILi32ELi32ELi32ELi1ELi1ELi1E", "tiled_kILi32ELi32ELi32ELi1ELi1ELi32E",
           "tiled_kILi32ELi32ELi32ELi2ELi2ELi32E", "tiled_kILi64ELi64ELi32ELi4ELi4ELi32E",
           "tiled_kILi128ELi128ELi32ELi8ELi8ELi32E"][variant]
    for name, c in mix.items():
        if key in name:
            return c
    return Counter()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--jsonl")
    a = p.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    mod = load_inline("kf_tiled_experiment", CPP_SRC, cuda_sources=CUDA_SRC, functions=["names", "run"],
                      extra_cuda_cflags=["-O3", "-lineinfo", "-std=c++17"], verbose=False)
    mix = sass_mix(mod.__file__)
    n = a.n
    A, B = torch.randn(n, n, device="cuda"), torch.randn(n, n, device="cuda")
    ref = A @ B
    flush = L2Flusher()
    f = open(a.jsonl, "w") if a.jsonl else None
    print(f"gpu: {torch.cuda.get_device_name()}  fp32 {n}x{n}x{n}  (cuBLAS fp32, TF32 off: "
          f"{2 * n**3 / (time_fn(lambda: A @ B, warmup=5, reps=None, flush=flush)['median_ms'] * 1e-3) / 1e12:.1f} TFLOPS)")
    print(f"{'variant':12s}{'ms':>9s}{'TFLOPS':>8s}{'maxrel':>9s}   {'LDG':>4s}{'LDS':>5s}{'FFMA':>6s}{'BAR':>4s}{'LDS/FFMA':>9s}{'LDG/FFMA':>9s}")
    for v, name in enumerate(mod.names()):
        out = mod.run(A, B, v)
        err = float((out - ref).abs().max() / ref.abs().max())
        med = time_fn(lambda v=v: mod.run(A, B, v), warmup=3, reps=None, flush=flush)["median_ms"]
        c = kernel_for(v, mix)
        ldg, lds, ffma, bar = c["LDG"], c["LDS"], c["FFMA"], c["BAR"]
        rec = {"variant": name, "n": n, "median_ms": med, "tflops": 2 * n**3 / (med * 1e-3) / 1e12, "max_rel_err": err,
               "sass": {"LDG": ldg, "LDS": lds, "FFMA": ffma, "BAR": bar, "total": sum(c.values())},
               "lds_per_ffma": lds / ffma if ffma else None, "ldg_per_ffma": ldg / ffma if ffma else None}
        print(f"{name:12s}{med:9.2f}{rec['tflops']:8.2f}{err:9.1e}   {ldg:4d}{lds:5d}{ffma:6d}{bar:4d}"
              f"{rec['lds_per_ffma'] or 0:9.2f}{rec['ldg_per_ffma'] or 0:9.2f}", flush=True)
        if f:
            f.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
