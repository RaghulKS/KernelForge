// Shared host-side helpers for the row-wise normalization kernels (LayerNorm / RMSNorm).
#pragma once

#include "../common/common.cuh"
#include "../ops.h"

namespace kf {

struct Rows {
  int64_t rows;
  int N;
};

// Validates x (contiguous CUDA tensor, >= 1 dim, non-empty) and splits it into (rows, N = last dim).
inline Rows norm_rows(const at::Tensor& x, const char* op) {
  KF_CHECK_INPUT(x);
  TORCH_CHECK(x.dim() >= 1 && x.numel() > 0, op, ": expected a non-empty tensor with >= 1 dim");
  TORCH_CHECK(x.size(-1) <= INT_MAX, op, ": last dim too large");
  const int N = (int)x.size(-1);
  const int64_t rows = x.numel() / N;
  TORCH_CHECK(rows <= INT_MAX, op, ": too many rows for a 1-D grid");
  return {rows, N};
}

// Optional affine parameter (weight / bias): same device and dtype as x, contiguous, shape (N,).
inline void check_affine(const c10::optional<at::Tensor>& t, const at::Tensor& x, const char* op, const char* name) {
  if (!t.has_value()) return;
  KF_CHECK_INPUT(*t);
  TORCH_CHECK(t->scalar_type() == x.scalar_type(), op, ": ", name, " dtype must match x");
  TORCH_CHECK(t->get_device() == x.get_device(), op, ": ", name, " device must match x");
  TORCH_CHECK(t->dim() == 1 && t->size(0) == x.size(-1), op, ": ", name, " must have shape (", x.size(-1), ",)");
}

inline void check_like(const at::Tensor& t, const at::Tensor& x, const char* op, const char* name) {
  KF_CHECK_INPUT(t);
  TORCH_CHECK(t.scalar_type() == x.scalar_type() && t.sizes() == x.sizes() && t.get_device() == x.get_device(),
              op, ": ", name, " must match x in shape, dtype and device");
}

template <typename T>
inline const T* opt_ptr(const c10::optional<at::Tensor>& t) {
  return t.has_value() ? kf::ptr<T>(*t) : nullptr;
}

// One block per row; each thread handles ~4 elements. Power of two in [32, 1024] (block_reduce needs a
// multiple of 32).
inline int norm_threads(int N) {
  int t = next_pow2(ceil_div(N, 4));
  return t < 32 ? 32 : (t > 1024 ? 1024 : t);
}

}  // namespace kf
