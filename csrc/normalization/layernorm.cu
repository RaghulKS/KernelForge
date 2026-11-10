// LayerNorm over the last dim (biased variance), optional weight/bias, plus the fused residual variant
// add_layer_norm(x, residual) -> (LayerNorm(h), h = x + residual).
//
// One block per row (threads = N/4 rounded up to a power of two, <= 1024), strided coalesced loops.
// All statistics are fp32. Numerics: *corrected two-pass* algorithm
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
#include "../common/common.cuh"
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

}  // namespace

at::Tensor layer_norm(const at::Tensor& x, const c10::optional<at::Tensor>& weight,
                      const c10::optional<at::Tensor>& bias, double eps) {
  const auto r = kf::norm_rows(x, "layer_norm");
  kf::check_affine(weight, x, "layer_norm", "weight");
  kf::check_affine(bias, x, "layer_norm", "bias");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(x.scalar_type(), "layer_norm", [&] {
    layernorm_kernel<scalar_t, false><<<(unsigned)r.rows, kf::norm_threads(r.N), 0, stream>>>(
        kf::ptr<scalar_t>(x), nullptr, nullptr, kf::ptr<scalar_t>(y), kf::opt_ptr<scalar_t>(weight),
        kf::opt_ptr<scalar_t>(bias), r.N, (float)eps);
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
    layernorm_kernel<scalar_t, true><<<(unsigned)r.rows, kf::norm_threads(r.N), 0, stream>>>(
        kf::ptr<scalar_t>(x), kf::ptr<scalar_t>(residual), kf::ptr<scalar_t>(h), kf::ptr<scalar_t>(y),
        kf::opt_ptr<scalar_t>(weight), kf::opt_ptr<scalar_t>(bias), r.N, (float)eps);
  });
  KF_LAUNCH_CHECK();
  return std::make_tuple(y, h);
}
