// RMSNorm over the last dim: y = x * rstd * weight, rstd = rsqrt(mean(x^2) + eps), plus
//   * add_rms_norm(x, residual) -> (RMSNorm(h), h = x + residual)   (fused residual; h in the input dtype)
//   * rms_norm_backward(dy, x, weight, rstd) -> (dx, dw)
//
// Forward: one block per row, strided coalesced loops, fp32 sum of squares via block_reduce. The fused
// variant stores h rounded to the input dtype and normalizes the *rounded* h (matches the reference);
// each thread re-reads only the indices it wrote itself. rms_norm also writes rstd (fp32, one per row)
// for the backward pass.
//
// Backward (y_i = w_i x_i r, r = (mean(x^2)+eps)^-1/2, c = sum_j dy_j w_j x_j):
//     dx_i = r * dy_i * w_i  -  x_i * r^3 * c / N
//     dw_j = sum over rows of dy_j * x_j * r
// dw is reduced in fp32 WITHOUT atomics: the grid is capped (G ~ resident blocks); block b processes rows
// b, b+G, ... and accumulates its private partial row partial[b][:] (each column owned by one thread,
// so the read-modify-write is race-free). A second tiny kernel sums the G partials per column in a fixed
// order (deterministic, Neumaier-compensated so the error does not grow with G) and casts once to the
// weight dtype. Low-precision atomics are never used.
//
// Vectorized forward (rmsnorm_vec_kernel): when N % (16/sizeof(T)) == 0, all pointers are 16-byte aligned and the row
// fits in registers (kf::plan_row), each thread loads `ITEMS` 16-byte vectors (LDG.E.128) once, keeps the fp32 values
// in registers for both passes and stores y with 16-byte writes: x is read from DRAM exactly once. Same arithmetic
// per element as the scalar kernel (only the fp32 summation order differs). The scalar kernel stays as fallback
// and baseline (kf::g_norm_vec_min_items == 0 forces it). The backward kernels are unchanged.
#include "../common/common.cuh"
#include "../occupancy.h"
#include "norm.h"

namespace {

template <typename T, bool ADD>
__global__ void rmsnorm_kernel(const T* __restrict__ x, const T* __restrict__ res, T* h, T* __restrict__ y,
                               float* __restrict__ rstd_out, const T* __restrict__ w, int N, float eps) {
  __shared__ float red[32];
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x, nt = blockDim.x;
  const T* xr = x + row * N;
  T* yr = y + row * N;

  float ss = 0.f;
  const T* src = xr;
  if constexpr (ADD) {
    const T* rr = res + row * N;
    T* hr = h + row * N;
    for (int i = tid; i < N; i += nt) {
      const T hv = kf::from_float<T>(kf::to_float(xr[i]) + kf::to_float(rr[i]));
      hr[i] = hv;
      const float f = kf::to_float(hv);
      ss += f * f;
    }
    src = hr;
  } else {
    for (int i = tid; i < N; i += nt) {
      const float f = kf::to_float(xr[i]);
      ss += f * f;
    }
  }
  ss = kf::block_reduce<false>(ss, red);
  const float rstd = rsqrtf(ss / (float)N + eps);
  if (rstd_out && tid == 0) rstd_out[row] = rstd;

  for (int i = tid; i < N; i += nt) {
    float v = kf::to_float(src[i]) * rstd;
    if (w) v *= kf::to_float(w[i]);
    yr[i] = kf::from_float<T>(v);
  }
}

template <typename T, int ITEMS, bool ADD>
__global__ void __launch_bounds__(kf::kRowMaxThreads)
    rmsnorm_vec_kernel(const T* __restrict__ x, const T* __restrict__ res, T* __restrict__ h, T* __restrict__ y,
                       float* __restrict__ rstd_out, const T* __restrict__ w, int N, float eps) {
  constexpr int V = kf::kVec<T>;
  __shared__ float red[32];
  const int tid = threadIdx.x, nt = blockDim.x, nvec = N / V;
  const size_t roff = (size_t)blockIdx.x * nvec;
  const uint4* xr = reinterpret_cast<const uint4*>(x) + roff;
  uint4* yr = reinterpret_cast<uint4*>(y) + roff;

  float f[ITEMS][V];
  float ss = 0.f;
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
      const uint4 hp = kf::pack16<T>(s);  // h rounded to T, normalized below exactly like the scalar kernel
      if (idx < nvec) reinterpret_cast<uint4*>(h)[roff + idx] = hp;
      kf::unpack16<T>(hp, f[i]);
    } else {
      kf::unpack16<T>(rx, f[i]);
    }
#pragma unroll
    for (int j = 0; j < V; ++j) ss += f[i][j] * f[i][j];  // padding lanes loaded zeros
  }
  ss = kf::block_reduce<false>(ss, red);
  const float rstd = rsqrtf(ss / (float)N + eps);
  if (rstd_out && tid == 0) rstd_out[blockIdx.x] = rstd;

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int idx = tid + i * nt;
    if (idx < nvec) {
      float wv[V], o[V];
      if (w) kf::unpack16<T>(reinterpret_cast<const uint4*>(w)[idx], wv);
#pragma unroll
      for (int j = 0; j < V; ++j) {
        float v = f[i][j] * rstd;
        if (w) v *= wv[j];
        o[j] = v;
      }
      yr[idx] = kf::pack16<T>(o);
    }
  }
}

template <typename T>
using VecFn = void (*)(const T*, const T*, T*, T*, float*, const T*, int, float);

template <typename T, bool ADD>
VecFn<T> vec_kernel(int items) {
  switch (items) {
    case 1: return rmsnorm_vec_kernel<T, 1, ADD>;
    case 2: return rmsnorm_vec_kernel<T, 2, ADD>;
    case 4: return rmsnorm_vec_kernel<T, 4, ADD>;
    default: return rmsnorm_vec_kernel<T, 8, ADD>;
  }
}

template <typename T, bool ADD>
void launch_rmsnorm(const T* x, const T* res, T* h, T* y, float* rstd, const T* w, int64_t rows, int N, float eps,
                    cudaStream_t stream) {
  kf::RowPlan p;
  if (kf::vec_row_ok<T>(N, p, {x, res, h, y, w})) {
    auto k = vec_kernel<T, ADD>(p.items);
    k<<<(unsigned)rows, p.threads, 0, stream>>>(x, res, h, y, rstd, w, N, eps);
  } else {
    rmsnorm_kernel<T, ADD><<<(unsigned)rows, kf::norm_threads(N), 0, stream>>>(x, res, h, y, rstd, w, N, eps);
  }
}

template <typename T>
__global__ void rmsnorm_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x, const T* __restrict__ w,
                                   const float* __restrict__ rstd, T* __restrict__ dx,
                                   float* __restrict__ partial, int64_t rows, int N) {
  __shared__ float red[32];
  const int tid = threadIdx.x, nt = blockDim.x;
  float* pw = partial ? partial + (int64_t)blockIdx.x * N : nullptr;  // this block's private dw row
  for (int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const T* dyr = dy + row * N;
    const T* xr = x + row * N;
    T* dxr = dx + row * N;
    const float r = rstd[row];
    float c = 0.f;
    for (int i = tid; i < N; i += nt) {
      const float g = kf::to_float(dyr[i]), xv = kf::to_float(xr[i]);
      c += (w ? g * kf::to_float(w[i]) : g) * xv;
      if (pw) pw[i] += g * xv * r;  // column i is only ever touched by this thread within this block
    }
    c = kf::block_reduce<false>(c, red);  // also separates consecutive rows (smem reuse)
    const float k = c * r * r * r / (float)N;
    for (int i = tid; i < N; i += nt) {
      const float g = kf::to_float(dyr[i]), xv = kf::to_float(xr[i]);
      dxr[i] = kf::from_float<T>(r * (w ? g * kf::to_float(w[i]) : g) - xv * k);
    }
  }
}

template <typename T>
__global__ void rmsnorm_dw_reduce_kernel(const float* __restrict__ partial, T* __restrict__ dw, int G, int N) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= N) return;
  float s = 0.f, comp = 0.f;  // Neumaier compensated sum (nvcc does not reassociate fp math without fast-math)
  for (int g = 0; g < G; ++g) {  // coalesced across threads; fixed order
    const float v = partial[(int64_t)g * N + c];
    const float t = s + v;
    comp += fabsf(s) >= fabsf(v) ? (s - t) + v : (v - t) + s;
    s = t;
  }
  dw[c] = kf::from_float<T>(s + comp);
}

// Occupancy registry (forward: same selection logic as launch_rmsnorm; backward: fixed launch shapes).
template <typename T, bool ADD>
void occ_rmsnorm(kf::OccList& out, const char* tname) {
  for (int N : {768, 1000, 1024, 2048, 4096, 8192, 12345, 16384, 65536}) {
    kf::RowPlan p;
    const std::string op = ADD ? "add_rms_norm" : "rms_norm", cfg = std::string(tname) + " N=" + std::to_string(N);
    if (kf::vec_row_ok<T>(N, p, {})) {
      out.push_back({op, cfg + " vector", (const void*)vec_kernel<T, ADD>(p.items), p.threads, 0});
    } else {
      out.push_back({op, cfg + " scalar", (const void*)rmsnorm_kernel<T, ADD>, kf::norm_threads(N), 0});
    }
  }
}

template <typename T>
void occ_rmsnorm_bwd(kf::OccList& out, const char* tname) {
  for (int N : {768, 1024, 4096, 16384}) {
    const std::string cfg = std::string(tname) + " N=" + std::to_string(N);
    out.push_back({"rms_norm_backward", cfg, (const void*)rmsnorm_bwd_kernel<T>, kf::norm_threads(N), 0});
  }
  out.push_back({"rms_norm_backward", std::string(tname) + " dw reduce", (const void*)rmsnorm_dw_reduce_kernel<T>, 256, 0});
}

}  // namespace

namespace kf {
void occupancy_rmsnorm(OccList& out) {
  occ_rmsnorm<float, false>(out, "fp32");
  occ_rmsnorm<__half, false>(out, "fp16");
  occ_rmsnorm<__nv_bfloat16, false>(out, "bf16");
  occ_rmsnorm<float, true>(out, "fp32");
  occ_rmsnorm<__half, true>(out, "fp16");
  occ_rmsnorm<__nv_bfloat16, true>(out, "bf16");
  occ_rmsnorm_bwd<float>(out, "fp32");
  occ_rmsnorm_bwd<__half>(out, "fp16");
  occ_rmsnorm_bwd<__nv_bfloat16>(out, "bf16");
}
}  // namespace kf

std::tuple<at::Tensor, at::Tensor> rms_norm(const at::Tensor& x, const c10::optional<at::Tensor>& weight, double eps) {
  const auto r = kf::norm_rows(x, "rms_norm");
  kf::check_affine(weight, x, "rms_norm", "weight");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  auto rstd = at::empty({r.rows}, x.options().dtype(at::kFloat));
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(x.scalar_type(), "rms_norm", [&] {
    launch_rmsnorm<scalar_t, false>(kf::ptr<scalar_t>(x), nullptr, nullptr, kf::ptr<scalar_t>(y),
                                    kf::ptr<float>(rstd), kf::opt_ptr<scalar_t>(weight), r.rows, r.N, (float)eps,
                                    stream);
  });
  KF_LAUNCH_CHECK();
  return std::make_tuple(y, rstd.view(x.sizes().slice(0, x.dim() - 1)));
}

std::tuple<at::Tensor, at::Tensor> add_rms_norm(const at::Tensor& x, const at::Tensor& residual,
                                                const c10::optional<at::Tensor>& weight, double eps) {
  const auto r = kf::norm_rows(x, "add_rms_norm");
  kf::check_like(residual, x, "add_rms_norm", "residual");
  kf::check_affine(weight, x, "add_rms_norm", "weight");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto y = at::empty_like(x);
  auto h = at::empty_like(x);
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(x.scalar_type(), "add_rms_norm", [&] {
    launch_rmsnorm<scalar_t, true>(kf::ptr<scalar_t>(x), kf::ptr<scalar_t>(residual), kf::ptr<scalar_t>(h),
                                   kf::ptr<scalar_t>(y), nullptr, kf::opt_ptr<scalar_t>(weight), r.rows, r.N,
                                   (float)eps, stream);
  });
  KF_LAUNCH_CHECK();
  return std::make_tuple(y, h);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> rms_norm_backward(const at::Tensor& dy, const at::Tensor& x,
                                                                    const c10::optional<at::Tensor>& weight,
                                                                    const at::Tensor& rstd) {
  const auto r = kf::norm_rows(x, "rms_norm_backward");
  kf::check_like(dy, x, "rms_norm_backward", "dy");
  kf::check_affine(weight, x, "rms_norm_backward", "weight");
  KF_CHECK_INPUT(rstd);
  TORCH_CHECK(rstd.scalar_type() == at::kFloat && rstd.numel() == r.rows && rstd.get_device() == x.get_device(),
              "rms_norm_backward: rstd must be fp32 with one entry per row on x's device");
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto dx = at::empty_like(x);
  const int threads = kf::norm_threads(r.N);
  // Cap the grid at ~one wave of resident blocks: bounds the partial buffer to ~ SMs * 2048 / threads * N floats.
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t grid = std::min<int64_t>(r.rows, (int64_t)sms * std::max(1, 2048 / threads));
  at::Tensor partial;
  c10::optional<at::Tensor> dw;
  if (weight.has_value()) {
    partial = at::zeros({grid, (int64_t)r.N}, x.options().dtype(at::kFloat));
    dw = at::empty({(int64_t)r.N}, x.options());
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(x.scalar_type(), "rms_norm_backward", [&] {
    rmsnorm_bwd_kernel<scalar_t><<<(unsigned)grid, threads, 0, stream>>>(
        kf::ptr<scalar_t>(dy), kf::ptr<scalar_t>(x), kf::opt_ptr<scalar_t>(weight), kf::ptr<float>(rstd),
        kf::ptr<scalar_t>(dx), partial.defined() ? kf::ptr<float>(partial) : nullptr, r.rows, r.N);
    KF_LAUNCH_CHECK();
    if (dw.has_value())
      rmsnorm_dw_reduce_kernel<scalar_t><<<kf::ceil_div(r.N, 256), 256, 0, stream>>>(
          kf::ptr<float>(partial), kf::ptr<scalar_t>(*dw), (int)grid, r.N);
  });
  KF_LAUNCH_CHECK();
  return std::make_tuple(dx, dw);
}
