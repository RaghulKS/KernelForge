#pragma once

#include "../common/common.cuh"
#include "../ops.h"

namespace kf {

// Validates (M,K)@(K,N) or (B,M,K)@(B,K,N) inputs and allocates C. Returns 3D views (batch, ...) so
// kernels always see a batch dimension on gridDim.z. Callers must hold a device guard for a.device().
struct GemmArgs {
  at::Tensor A, B, C;  // 3D views
  int batch, M, N, K;
};

inline GemmArgs matmul_prepare(const at::Tensor& a, const at::Tensor& b) {
  KF_CHECK_INPUT(a);
  KF_CHECK_INPUT(b);
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "matmul: dtype mismatch");
  TORCH_CHECK(a.get_device() == b.get_device(), "matmul: device mismatch");
  TORCH_CHECK(a.dim() == b.dim() && (a.dim() == 2 || a.dim() == 3), "matmul: expected 2D or 3D inputs");
  auto A = a.dim() == 2 ? a.unsqueeze(0) : a;
  auto B = b.dim() == 2 ? b.unsqueeze(0) : b;
  TORCH_CHECK(A.size(0) == B.size(0), "matmul: batch mismatch");
  TORCH_CHECK(A.size(2) == B.size(1), "matmul: inner dimension mismatch");
  const int64_t batch = A.size(0), M = A.size(1), K = A.size(2), N = B.size(2);
  TORCH_CHECK(batch <= 65535, "matmul: batch > 65535 exceeds gridDim.z");
  TORCH_CHECK(M * K < (1ll << 31) && K * N < (1ll << 31) && M * N < (1ll << 31),
              "matmul: per-matrix size must fit int32 indexing");
  auto C = at::empty({batch, M, N}, a.options());
  return {A, B, C, (int)batch, (int)M, (int)N, (int)K};
}

// Empty output -> nothing to launch (a grid dimension of 0 is an invalid launch); K == 0 -> C = 0.
// Returns true when the result is already complete and the caller must not launch.
inline bool matmul_degenerate(GemmArgs& g) {
  if (g.C.numel() == 0) return true;
  if (g.K == 0) {
    g.C.zero_();
    return true;
  }
  return false;
}

inline std::vector<int64_t> matmul_out_shape(const at::Tensor& a, const at::Tensor& b) {
  if (a.dim() == 2) return {a.size(0), b.size(1)};
  return {a.size(0), a.size(1), b.size(2)};
}

}  // namespace kf
