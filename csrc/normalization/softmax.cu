// Last-dim softmax over a contiguous (..., N) tensor; fp32 math, output in the input dtype.
//
//  * N <= 1024: one WARP per row. Each lane keeps its ceil(N/32) values in registers (MAXV, a power of
//    two chosen on the host), so x is read from global memory exactly once; max and sum are warp
//    shuffle butterflies. 4 rows (warps) per 128-thread block.
//  * N  > 1024: one BLOCK per row; strided loops with block_reduce (shuffle + one smem round) for the max
//    and the sum, three passes over the row (max, sum of exp, write). The row is re-read from L1/L2.
//
// Semantics match ops.reference.softmax exactly: m = rowmax; if m is not finite (all -inf row, or +inf
// present) m := 0; out = exp(x - m) / sum(exp(x - m)). Hence an all -inf row gives 0/0 = NaN and a +inf
// element gives inf/inf = NaN while the finite elements of that row give 0. expf (not __expf) keeps
// full fp32 accuracy for large |x - m|.
//
// Vectorized kernels (softmax_warp_vec_kernel / softmax_block_vec_kernel): when N % (16/sizeof(T)) == 0, x and y
// are 16-byte aligned and the row fits in registers, every thread loads 16-byte vectors (LDG.E.128), keeps the
// row in registers across the max / exp-sum / write phases, computes expf once per element (the scalar block
// kernel computes it twice) and stores with 16-byte writes. N <= 1024: one warp per row (ITEMS vectors per lane);
// N > 1024: one block per row (kf::plan_row). Same expf, same true division and same non-finite handling as the
// scalar kernels, which remain as the fallback / baseline (kf::g_norm_vec_min_items == 0 forces them).
#include "../common/common.cuh"
#include "../occupancy.h"

namespace {

template <typename T, int MAXV>
__global__ void __launch_bounds__(128) softmax_warp_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t rows, int N) {
  const int lane = threadIdx.x & 31;
  const int64_t row = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;  // uniform per warp: no block-level sync below
  const T* xr = x + row * N;
  T* yr = y + row * N;

  float v[MAXV];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int c = lane + i * 32;
    v[i] = c < N ? kf::to_float(xr[c]) : -INFINITY;
    m = fmaxf(m, v[i]);
  }
  m = kf::warp_max(m);
  if (!isfinite(m)) m = 0.f;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    v[i] = expf(v[i] - m);  // padded lanes: exp(-inf) = 0
    s += v[i];
  }
  s = kf::warp_sum(s);
#pragma unroll
  for (int i = 0; i < MAXV; ++i) {
    const int c = lane + i * 32;
    if (c < N) yr[c] = kf::from_float<T>(v[i] / s);
  }
}

template <typename T>
__global__ void softmax_block_kernel(const T* __restrict__ x, T* __restrict__ y, int N) {
  __shared__ float red[32];
  const int64_t row = blockIdx.x;
  const T* xr = x + row * N;
  T* yr = y + row * N;

  float m = -INFINITY;
  for (int i = threadIdx.x; i < N; i += blockDim.x) m = fmaxf(m, kf::to_float(xr[i]));
  m = kf::block_reduce<true>(m, red);
  if (!isfinite(m)) m = 0.f;
  float s = 0.f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) s += expf(kf::to_float(xr[i]) - m);
  s = kf::block_reduce<false>(s, red);
  for (int i = threadIdx.x; i < N; i += blockDim.x) yr[i] = kf::from_float<T>(expf(kf::to_float(xr[i]) - m) / s);
}

template <typename T, int ITEMS>
__global__ void __launch_bounds__(128) softmax_warp_vec_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t rows, int nvec) {
  constexpr int V = kf::kVec<T>;
  const int lane = threadIdx.x & 31;
  const int64_t row = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x) + row * nvec;
  uint4* yr = reinterpret_cast<uint4*>(y) + row * nvec;

  float v[ITEMS][V];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = lane + i * 32;
    if (idx < nvec) {
      kf::unpack16<T>(xr[idx], v[i]);
    } else {
#pragma unroll
      for (int j = 0; j < V; ++j) v[i][j] = -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < V; ++j) m = fmaxf(m, v[i][j]);
  }
  m = kf::warp_max(m);
  if (!isfinite(m)) m = 0.f;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i)
#pragma unroll
    for (int j = 0; j < V; ++j) {
      v[i][j] = expf(v[i][j] - m);  // padded lanes: exp(-inf) = 0
      s += v[i][j];
    }
  s = kf::warp_sum(s);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = lane + i * 32;
    if (idx < nvec) {
      float o[V];
#pragma unroll
      for (int j = 0; j < V; ++j) o[j] = v[i][j] / s;
      yr[idx] = kf::pack16<T>(o);
    }
  }
}

template <typename T, int ITEMS>
__global__ void __launch_bounds__(kf::kRowMaxThreads) softmax_block_vec_kernel(const T* __restrict__ x, T* __restrict__ y, int nvec) {
  constexpr int V = kf::kVec<T>;
  __shared__ float red[32];
  const int tid = threadIdx.x, nt = blockDim.x;
  const size_t roff = (size_t)blockIdx.x * nvec;
  const uint4* xr = reinterpret_cast<const uint4*>(x) + roff;
  uint4* yr = reinterpret_cast<uint4*>(y) + roff;

  float v[ITEMS][V];
  float m = -INFINITY;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = tid + i * nt;
    if (idx < nvec) {
      kf::unpack16<T>(xr[idx], v[i]);
    } else {
#pragma unroll
      for (int j = 0; j < V; ++j) v[i][j] = -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < V; ++j) m = fmaxf(m, v[i][j]);
  }
  m = kf::block_reduce<true>(m, red);
  if (!isfinite(m)) m = 0.f;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i)
#pragma unroll
    for (int j = 0; j < V; ++j) {
      v[i][j] = expf(v[i][j] - m);
      s += v[i][j];
    }
  s = kf::block_reduce<false>(s, red);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = tid + i * nt;
    if (idx < nvec) {
      float o[V];
#pragma unroll
      for (int j = 0; j < V; ++j) o[j] = v[i][j] / s;
      yr[idx] = kf::pack16<T>(o);
    }
  }
}

template <typename T>
using WarpVecFn = void (*)(const T*, T*, int64_t, int);
template <typename T>
using BlockVecFn = void (*)(const T*, T*, int);

template <typename T>
WarpVecFn<T> warp_vec_kernel(int items) {
  switch (items) {
    case 1: return softmax_warp_vec_kernel<T, 1>;
    case 2: return softmax_warp_vec_kernel<T, 2>;
    case 4: return softmax_warp_vec_kernel<T, 4>;
    default: return softmax_warp_vec_kernel<T, 8>;
  }
}
template <typename T>
BlockVecFn<T> block_vec_kernel(int items) {
  switch (items) {
    case 1: return softmax_block_vec_kernel<T, 1>;
    case 2: return softmax_block_vec_kernel<T, 2>;
    case 4: return softmax_block_vec_kernel<T, 4>;
    default: return softmax_block_vec_kernel<T, 8>;
  }
}

// Vector-path selection shared by launch and the occupancy registry. Returns 0 = scalar, 1 = warp-per-row vector
// (items = vectors per lane), 2 = block-per-row vector (plan = items / threads).
template <typename T>
int vec_mode(int N, const void* x, const void* y, kf::RowPlan& plan) {
  if (N % kf::kVec<T> != 0 || kf::g_norm_vec_min_items <= 0) return 0;
  if (x && !kf::aligned16(x)) return 0;
  if (y && !kf::aligned16(y)) return 0;
  const int nvec = N / kf::kVec<T>;
  if (N <= 1024) {
    int items = 1;
    while (items < kf::ceil_div(nvec, 32)) items <<= 1;
    if (items > 8) return 0;
    plan = {items, 128};
    return 1;
  }
  return kf::plan_row(nvec, plan) ? 2 : 0;
}

template <typename T, int MAXV>
void run_warp(const T* x, T* y, int64_t rows, int N, cudaStream_t stream) {
  constexpr int kWarpsPerBlock = 4;
  const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  softmax_warp_kernel<T, MAXV><<<(unsigned)blocks, kWarpsPerBlock * 32, 0, stream>>>(x, y, rows, N);
}

template <typename T>
void launch_softmax(const T* x, T* y, int64_t rows, int N, cudaStream_t stream) {
  kf::RowPlan plan;
  const int mode = vec_mode<T>(N, x, y, plan);
  if (mode == 1) {
    constexpr int kWarpsPerBlock = 4;
    auto k = warp_vec_kernel<T>(plan.items);
    k<<<(unsigned)((rows + kWarpsPerBlock - 1) / kWarpsPerBlock), kWarpsPerBlock * 32, 0, stream>>>(x, y, rows, N / kf::kVec<T>);
  } else if (mode == 2) {
    auto k = block_vec_kernel<T>(plan.items);
    k<<<(unsigned)rows, plan.threads, 0, stream>>>(x, y, N / kf::kVec<T>);
  } else if (N <= 1024) {
    const int per_lane = kf::ceil_div(N, 32);
    if (per_lane <= 1) run_warp<T, 1>(x, y, rows, N, stream);
    else if (per_lane <= 2) run_warp<T, 2>(x, y, rows, N, stream);
    else if (per_lane <= 4) run_warp<T, 4>(x, y, rows, N, stream);
    else if (per_lane <= 8) run_warp<T, 8>(x, y, rows, N, stream);
    else if (per_lane <= 16) run_warp<T, 16>(x, y, rows, N, stream);
    else run_warp<T, 32>(x, y, rows, N, stream);
  } else {
    int threads = kf::next_pow2(kf::ceil_div(N, 4));
    threads = threads < 128 ? 128 : (threads > 1024 ? 1024 : threads);
    softmax_block_kernel<T><<<(unsigned)rows, threads, 0, stream>>>(x, y, N);
  }
}

// Occupancy registry: the same selection logic as launch_softmax for representative row lengths.
template <typename T, int MAXV>
void occ_scalar_warp(kf::OccList& out, const std::string& cfg) {
  out.push_back({"softmax", cfg + " scalar-warp", (const void*)softmax_warp_kernel<T, MAXV>, 128, 0});
}

template <typename T>
void occ_softmax(kf::OccList& out, const char* tname) {
  for (int N : {31, 100, 256, 768, 1000, 1024, 1025, 2048, 4096, 8192, 12345, 16384, 65536}) {
    kf::RowPlan plan;
    const std::string cfg = std::string(tname) + " N=" + std::to_string(N);
    const int mode = vec_mode<T>(N, nullptr, nullptr, plan);
    if (mode == 1) {
      out.push_back({"softmax", cfg + " vector-warp", (const void*)warp_vec_kernel<T>(plan.items), 128, 0});
    } else if (mode == 2) {
      out.push_back({"softmax", cfg + " vector-block", (const void*)block_vec_kernel<T>(plan.items), plan.threads, 0});
    } else if (N <= 1024) {
      const int per_lane = kf::ceil_div(N, 32);
      if (per_lane <= 1) occ_scalar_warp<T, 1>(out, cfg);
      else if (per_lane <= 2) occ_scalar_warp<T, 2>(out, cfg);
      else if (per_lane <= 4) occ_scalar_warp<T, 4>(out, cfg);
      else if (per_lane <= 8) occ_scalar_warp<T, 8>(out, cfg);
      else if (per_lane <= 16) occ_scalar_warp<T, 16>(out, cfg);
      else occ_scalar_warp<T, 32>(out, cfg);
    } else {
      int threads = kf::next_pow2(kf::ceil_div(N, 4));
      threads = threads < 128 ? 128 : (threads > 1024 ? 1024 : threads);
      out.push_back({"softmax", cfg + " scalar-block", (const void*)softmax_block_kernel<T>, threads, 0});
    }
  }
}

}  // namespace

namespace kf {
void occupancy_softmax(OccList& out) {
  occ_softmax<float>(out, "fp32");
  occ_softmax<__half>(out, "fp16");
  occ_softmax<__nv_bfloat16>(out, "bf16");
}
}  // namespace kf

at::Tensor softmax(const at::Tensor& x) {
  KF_CHECK_INPUT(x);
  TORCH_CHECK(x.dim() >= 1 && x.numel() > 0, "softmax: expected a non-empty tensor with >= 1 dim");
  TORCH_CHECK(x.size(-1) <= INT_MAX, "softmax: last dim too large");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  const int N = (int)x.size(-1);
  const int64_t rows = x.numel() / N;
  TORCH_CHECK(rows <= INT_MAX, "softmax: too many rows for a 1-D grid");
  auto y = at::empty_like(x);
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(x.scalar_type(), "softmax", [&] {
    launch_softmax<scalar_t>(kf::ptr<scalar_t>(x), kf::ptr<scalar_t>(y), rows, N, stream);
  });
  KF_LAUNCH_CHECK();
  return y;
}
