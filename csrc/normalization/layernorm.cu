// LayerNorm over the last dim (biased variance), optional weight/bias, plus the fused residual variant
// add_layer_norm(x, residual) -> (LayerNorm(h), h = x + residual).
//
// Scalar kernel (layernorm_kernel): one block per row (threads = N/4 rounded up to a power of two, <= 1024),
// strided coalesced loops. All statistics are fp32. Numerics: *corrected two-pass* algorithm
//     mean0 = sum(x)/N                         (pass 1)
//     d_i   = x_i - mean0
//     dm    = sum(d_i)/N,  var = sum(d_i^2)/N - dm^2   (pass 2)
//     y_i   = ((x_i - mean0) - dm) * rstd * w_i + b_i          (pass 3)
// The correction term dm removes the rounding error of the pass-1 mean, so a constant row has
// d_i == dm exactly, var == 0 and the output is exactly `bias` (no catastrophic cancellation) -- the
// failure mode of the one-pass E[x^2] - E[x]^2 formula. The mean is never re-assembled as mean0 + dm
// in fp32 (that sum has an absolute rounding error of ulp(mean), which is huge relative to the
// deviations when |mean| >> std): both x_i - mean0 and dm are small, so their difference is accurate.
// Rows are re-read from global memory (served by L1/L2); the fused variant writes h (rounded to the
// input dtype, exactly what an unfused model stores) and the later passes re-read h -- so the
// normalization sees the *rounded* sum, matching ops.reference.add_layer_norm. Every thread only
// re-reads indices it wrote itself, so no extra synchronization is needed for h.
//
// Vectorized kernel (layernorm_vec_kernel): used when N % (16/sizeof(T)) == 0, every pointer is 16-byte aligned
// and the row fits in registers (kf::plan_row). Each thread loads `ITEMS` 16-byte vectors (LDG.E.128) ONCE, keeps
// the fp32 values in registers for all three passes (DRAM sees x exactly once; the scalar kernel re-reads the row
// from L1/L2 twice) and writes y with 16-byte stores. Same corrected two-pass algorithm and the same per-element
// operation order; only the (already arbitrary) summation order inside the fp32 reductions differs. The two
// reductions of pass 2 share one block_sum2. The scalar kernel is kept unchanged as the fallback and baseline
// (kf::g_norm_vec_min_items == 0 forces it).
#include "../common/common.cuh"
#include "../occupancy.h"
#include "norm.h"

namespace {

template <typename T, bool ADD>
__global__ void layernorm_kernel(const T* __restrict__ x, const T* __restrict__ res, T* h, T* __restrict__ y,
                                 const T* __restrict__ w, const T* __restrict__ bias, int N, float eps) {
  __shared__ float red[32];
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x, nt = blockDim.x;
  const T* xr = x + row * N;
  T* yr = y + row * N;

  float sum = 0.f;
  const T* src = xr;
  if constexpr (ADD) {
    const T* rr = res + row * N;
    T* hr = h + row * N;
    for (int i = tid; i < N; i += nt) {
      const T hv = kf::from_float<T>(kf::to_float(xr[i]) + kf::to_float(rr[i]));
      hr[i] = hv;
      sum += kf::to_float(hv);
    }
    src = hr;
  } else {
    for (int i = tid; i < N; i += nt) sum += kf::to_float(xr[i]);
  }
  sum = kf::block_reduce<false>(sum, red);
  const float mean0 = sum / (float)N;

  float sq = 0.f, dsum = 0.f;
  for (int i = tid; i < N; i += nt) {
    const float d = kf::to_float(src[i]) - mean0;
    sq += d * d;
    dsum += d;
  }
  sq = kf::block_reduce<false>(sq, red);
  dsum = kf::block_reduce<false>(dsum, red);
  const float dm = dsum / (float)N;
  const float var = fmaxf(sq / (float)N - dm * dm, 0.f);
  const float rstd = rsqrtf(var + eps);

  for (int i = tid; i < N; i += nt) {
    float v = ((kf::to_float(src[i]) - mean0) - dm) * rstd;
    if (w) v *= kf::to_float(w[i]);
    if (bias) v += kf::to_float(bias[i]);
    yr[i] = kf::from_float<T>(v);
  }
}

template <typename T, int ITEMS, bool ADD>
__global__ void __launch_bounds__(kf::kRowMaxThreads)
    layernorm_vec_kernel(const T* __restrict__ x, const T* __restrict__ res, T* __restrict__ h, T* __restrict__ y,
                         const T* __restrict__ w, const T* __restrict__ bias, int N, float eps) {
  constexpr int V = kf::kVec<T>;
  __shared__ float red[64];
  const int tid = threadIdx.x, nt = blockDim.x, nvec = N / V;
  const size_t roff = (size_t)blockIdx.x * nvec;  // row offset in 16-byte units
  const uint4* xr = reinterpret_cast<const uint4*>(x) + roff;
  uint4* yr = reinterpret_cast<uint4*>(y) + roff;

  float f[ITEMS][V];  // fp32 values of the row (of the *rounded* h for ADD), resident for all passes
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = tid + i * nt;
    uint4 rx = make_uint4(0, 0, 0, 0);
    if (idx < nvec) rx = xr[idx];
    if constexpr (ADD) {
      uint4 rr = make_uint4(0, 0, 0, 0);
      if (idx < nvec) rr = reinterpret_cast<const uint4*>(res)[roff + idx];
      float a[V], b[V], s[V];
      kf::unpack16<T>(rx, a);
      kf::unpack16<T>(rr, b);
#pragma unroll
      for (int j = 0; j < V; ++j) s[j] = a[j] + b[j];
      const uint4 hp = kf::pack16<T>(s);  // h = x + residual rounded to T, exactly like the scalar kernel
      if (idx < nvec) reinterpret_cast<uint4*>(h)[roff + idx] = hp;
      kf::unpack16<T>(hp, f[i]);
    } else {
      kf::unpack16<T>(rx, f[i]);
    }
#pragma unroll
    for (int j = 0; j < V; ++j) sum += f[i][j];  // padding lanes loaded zeros
  }
  sum = kf::block_reduce<false>(sum, red);
  const float mean0 = sum / (float)N;

  float sq = 0.f, dsum = 0.f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    if (tid + i * nt < nvec) {
#pragma unroll
      for (int j = 0; j < V; ++j) {
        const float d = f[i][j] - mean0;
        sq += d * d;
        dsum += d;
      }
    }
  }
  kf::block_sum2(sq, dsum, red);
  const float dm = dsum / (float)N;
  const float var = fmaxf(sq / (float)N - dm * dm, 0.f);
  const float rstd = rsqrtf(var + eps);

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = tid + i * nt;
    if (idx < nvec) {
      float wv[V], bv[V], o[V];
      if (w) kf::unpack16<T>(reinterpret_cast<const uint4*>(w)[idx], wv);
      if (bias) kf::unpack16<T>(reinterpret_cast<const uint4*>(bias)[idx], bv);
#pragma unroll
      for (int j = 0; j < V; ++j) {
        float v = ((f[i][j] - mean0) - dm) * rstd;
        if (w) v *= wv[j];
        if (bias) v += bv[j];
        o[j] = v;
      }
      yr[idx] = kf::pack16<T>(o);
    }
  }
}

template <typename T>
using VecFn = void (*)(const T*, const T*, T*, T*, const T*, const T*, int, float);

template <typename T, bool ADD>
VecFn<T> vec_kernel(int items) {
  switch (items) {
    case 1: return layernorm_vec_kernel<T, 1, ADD>;
    case 2: return layernorm_vec_kernel<T, 2, ADD>;
    case 4: return layernorm_vec_kernel<T, 4, ADD>;
    default: return layernorm_vec_kernel<T, 8, ADD>;
  }
}

template <typename T, bool ADD>
void launch_layernorm(const T* x, const T* res, T* h, T* y, const T* w, const T* bias, int64_t rows, int N, float eps,
                      cudaStream_t stream) {
  kf::RowPlan p;
  if (kf::vec_row_ok<T>(N, p, {x, res, h, y, w, bias})) {
    auto k = vec_kernel<T, ADD>(p.items);
    k<<<(unsigned)rows, p.threads, 0, stream>>>(x, res, h, y, w, bias, N, eps);
  } else {
    layernorm_kernel<T, ADD><<<(unsigned)rows, kf::norm_threads(N), 0, stream>>>(x, res, h, y, w, bias, N, eps);
  }
}

// Occupancy registry: the same selection logic as launch_layernorm, for representative hidden sizes.
template <typename T, bool ADD>
void occ_layernorm(kf::OccList& out, const char* tname) {
  for (int N : {768, 1000, 1024, 2048, 4096, 8192, 12345, 16384, 65536}) {
    kf::RowPlan p;
    const std::string op = ADD ? "add_layer_norm" : "layer_norm", cfg = std::string(tname) + " N=" + std::to_string(N);
    if (kf::vec_row_ok<T>(N, p, {})) {
      out.push_back({op, cfg + " vector", (const void*)vec_kernel<T, ADD>(p.items), p.threads, 0});
    } else {
      out.push_back({op, cfg + " scalar", (const void*)layernorm_kernel<T, ADD>, kf::norm_threads(N), 0});
    }
  }
}

}  // namespace

namespace kf {
void occupancy_layernorm(OccList& out) {
  occ_layernorm<float, false>(out, "fp32");
  occ_layernorm<__half, false>(out, "fp16");
  occ_layernorm<__nv_bfloat16, false>(out, "bf16");
  occ_layernorm<float, true>(out, "fp32");
  occ_layernorm<__half, true>(out, "fp16");
  occ_layernorm<__nv_bfloat16, true>(out, "bf16");
}
}  // namespace kf

at::Tensor layer_norm(const at::Tensor& x, const c10::optional<at::Tensor>& weight,
                      const c10::optional<at::Tensor>& bias, double eps) {
  const auto r = kf::norm_rows(x, "layer_norm");
  kf::check_affine(weight, x, "layer_norm", "weight");
  kf::check_affine(bias, x, "layer_norm", "bias");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(x.scalar_type(), "layer_norm", [&] {
    launch_layernorm<scalar_t, false>(kf::ptr<scalar_t>(x), nullptr, nullptr, kf::ptr<scalar_t>(y),
                                      kf::opt_ptr<scalar_t>(weight), kf::opt_ptr<scalar_t>(bias), r.rows, r.N,
                                      (float)eps, stream);
  });
  KF_LAUNCH_CHECK();
  return y;
}

std::tuple<at::Tensor, at::Tensor> add_layer_norm(const at::Tensor& x, const at::Tensor& residual,
                                                  const c10::optional<at::Tensor>& weight,
                                                  const c10::optional<at::Tensor>& bias, double eps) {
  const auto r = kf::norm_rows(x, "add_layer_norm");
  kf::check_like(residual, x, "add_layer_norm", "residual");
  kf::check_affine(weight, x, "add_layer_norm", "weight");
  kf::check_affine(bias, x, "add_layer_norm", "bias");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  auto h = at::empty_like(x);
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(x.scalar_type(), "add_layer_norm", [&] {
    launch_layernorm<scalar_t, true>(kf::ptr<scalar_t>(x), kf::ptr<scalar_t>(residual), kf::ptr<scalar_t>(h),
                                     kf::ptr<scalar_t>(y), kf::opt_ptr<scalar_t>(weight),
                                     kf::opt_ptr<scalar_t>(bias), r.rows, r.N, (float)eps, stream);
  });
  KF_LAUNCH_CHECK();
  return std::make_tuple(y, h);
}
