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
#include "../common/common.cuh"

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

template <typename T, int MAXV>
void run_warp(const T* x, T* y, int64_t rows, int N, cudaStream_t stream) {
  constexpr int kWarpsPerBlock = 4;
  const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  softmax_warp_kernel<T, MAXV><<<(unsigned)blocks, kWarpsPerBlock * 32, 0, stream>>>(x, y, rows, N);
}

template <typename T>
void launch_softmax(const T* x, T* y, int64_t rows, int N, cudaStream_t stream) {
  if (N <= 1024) {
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

}  // namespace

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
