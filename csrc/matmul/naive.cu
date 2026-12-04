// Version A: naive GEMM. One thread computes one C element, reading a full row of A and column of B
// straight from global memory (no reuse beyond what L1/L2 happen to catch). FP32 accumulation.
//
// Mapping: threadIdx.x -> column n so that a warp's B loads (b[k*N + n]) and C stores are coalesced;
// A loads (a[m*K + k]) are a broadcast within the warp (same address for all lanes of a row).
#include "../common/common.cuh"
#include "../occupancy.h"
#include "matmul.h"

namespace {

template <typename T>
__global__ void matmul_naive_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c,
                                    int M, int N, int K) {
  const int bz = blockIdx.z;
  a += (size_t)bz * M * K;
  b += (size_t)bz * K * N;
  c += (size_t)bz * M * N;
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y * blockDim.y + threadIdx.y;
  if (m >= M || n >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k) acc += kf::to_float(a[(size_t)m * K + k]) * kf::to_float(b[(size_t)k * N + n]);
  c[(size_t)m * N + n] = kf::from_float<T>(acc);
}

}  // namespace

at::Tensor matmul_naive(const at::Tensor& a, const at::Tensor& b) {
  const c10::cuda::OptionalCUDAGuard guard(a.device());
  auto g = kf::matmul_prepare(a, b);
  if (kf::matmul_degenerate(g)) return g.C.view(kf::matmul_out_shape(a, b));
  dim3 block(32, 8);
  dim3 grid(kf::ceil_div(g.N, 32), kf::ceil_div(g.M, 8), g.batch);
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(a.scalar_type(), "matmul_naive", [&] {
    matmul_naive_kernel<scalar_t><<<grid, block, 0, stream>>>(kf::ptr<scalar_t>(g.A), kf::ptr<scalar_t>(g.B),
                                                               kf::ptr<scalar_t>(g.C), g.M, g.N, g.K);
  });
  KF_LAUNCH_CHECK();
  return g.C.view(kf::matmul_out_shape(a, b));
}

namespace kf {
void occupancy_matmul_naive(OccList& out) {
  out.push_back({"matmul:naive", "fp32", (const void*)matmul_naive_kernel<float>, 256, 0});
  out.push_back({"matmul:naive", "fp16", (const void*)matmul_naive_kernel<__half>, 256, 0});
  out.push_back({"matmul:naive", "bf16", (const void*)matmul_naive_kernel<__nv_bfloat16>, 256, 0});
}
}  // namespace kf
