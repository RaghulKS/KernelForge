// Shared helpers for KernelForge CUDA kernels: input checks, dtype dispatch, scalar conversion,
// warp/block reductions.
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <climits>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include "../config.h"

#define KF_CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define KF_CHECK_CONTIG(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define KF_CHECK_INPUT(x) \
  KF_CHECK_CUDA(x);       \
  KF_CHECK_CONTIG(x)

// Launch check: surfaces invalid-configuration / resource errors at the launch site.
#define KF_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()

// Dispatch over the three supported floating types. Inside the body `scalar_t` is the storage type
// (float / __half / __nv_bfloat16) -- we deliberately use the CUDA native types, not c10::Half,
// so device code can use cuda_fp16/cuda_bf16 intrinsics directly.
#define KF_DISPATCH_FLOAT(DTYPE, NAME, ...)                                      \
  [&] {                                                                          \
    switch (DTYPE) {                                                             \
      case at::kFloat: {                                                         \
        using scalar_t = float;                                                  \
        return __VA_ARGS__();                                                    \
      }                                                                          \
      case at::kHalf: {                                                          \
        using scalar_t = __half;                                                 \
        return __VA_ARGS__();                                                    \
      }                                                                          \
      case at::kBFloat16: {                                                      \
        using scalar_t = __nv_bfloat16;                                          \
        return __VA_ARGS__();                                                    \
      }                                                                          \
      default:                                                                   \
        TORCH_CHECK(false, NAME, ": unsupported dtype ", DTYPE);                 \
    }                                                                            \
  }()

namespace kf {

template <typename T>
__device__ __forceinline__ float to_float(T v);
template <>
__device__ __forceinline__ float to_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_float<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_float(float v);
template <>
__device__ __forceinline__ float from_float<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_float<__half>(float v) { return __float2half_rn(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

template <typename T>
inline T* ptr(const at::Tensor& t) {  // host-only: data_ptr() is not callable from device code
  return reinterpret_cast<T*>(t.data_ptr());
}

// Butterfly reductions: every lane ends with the full warp result.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Block-wide reduction via warp shuffles + one shared-memory round. All threads get the result.
// `smem` must hold >= 32 floats. blockDim.x must be a multiple of 32.
template <bool IsMax>
__device__ __forceinline__ float block_reduce(float v, float* smem) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
  v = IsMax ? warp_max(v) : warp_sum(v);
  __syncthreads();  // protect smem reuse across consecutive calls
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  v = lane < nwarps ? smem[lane] : (IsMax ? -INFINITY : 0.f);
  v = IsMax ? warp_max(v) : warp_sum(v);
  return v;
}

// Two block-wide sums in one shuffle + smem round (same per-sum arithmetic as two block_reduce<false> calls).
// `smem` must hold >= 64 floats.
__device__ __forceinline__ void block_sum2(float& a, float& b, float* smem) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nwarps = blockDim.x >> 5;
  a = warp_sum(a);
  b = warp_sum(b);
  __syncthreads();
  if (lane == 0) {
    smem[warp] = a;
    smem[32 + warp] = b;
  }
  __syncthreads();
  a = warp_sum(lane < nwarps ? smem[lane] : 0.f);
  b = warp_sum(lane < nwarps ? smem[32 + lane] : 0.f);
}

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

inline int next_pow2(int v) {
  int p = 1;
  while (p < v) p <<= 1;
  return p;
}

// 4-element vector load/store (converted to/from fp32). The pointer must be aligned to
// 4 * sizeof(T) bytes (16 B for fp32, 8 B for fp16/bf16).
template <typename T>
__device__ __forceinline__ float4 load4(const T* p);
template <>
__device__ __forceinline__ float4 load4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <>
__device__ __forceinline__ float4 load4<__half>(const __half* p) {
  const __half2* q = reinterpret_cast<const __half2*>(p);
  const float2 a = __half22float2(q[0]), b = __half22float2(q[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}
template <>
__device__ __forceinline__ float4 load4<__nv_bfloat16>(const __nv_bfloat16* p) {
  const __nv_bfloat162* q = reinterpret_cast<const __nv_bfloat162*>(p);
  const float2 a = __bfloat1622float2(q[0]), b = __bfloat1622float2(q[1]);
  return make_float4(a.x, a.y, b.x, b.y);
}

template <typename T>
__device__ __forceinline__ void store4(T* p, float4 v);
template <>
__device__ __forceinline__ void store4<float>(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
template <>
__device__ __forceinline__ void store4<__half>(__half* p, float4 v) {
  __half2* q = reinterpret_cast<__half2*>(p);
  q[0] = __floats2half2_rn(v.x, v.y);
  q[1] = __floats2half2_rn(v.z, v.w);
}
template <>
__device__ __forceinline__ void store4<__nv_bfloat16>(__nv_bfloat16* p, float4 v) {
  __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(p);
  q[0] = __floats2bfloat162_rn(v.x, v.y);
  q[1] = __floats2bfloat162_rn(v.z, v.w);
}

// ---- 128-bit vector helpers: one uint4 = 16 / sizeof(T) elements (8 x fp16/bf16, 4 x fp32) -------------------
template <typename T>
inline constexpr int kVec = 16 / (int)sizeof(T);

template <typename T>
__device__ __forceinline__ void unpack16(const uint4& r, float* f);
template <>
__device__ __forceinline__ void unpack16<float>(const uint4& r, float* f) {
  f[0] = __uint_as_float(r.x);
  f[1] = __uint_as_float(r.y);
  f[2] = __uint_as_float(r.z);
  f[3] = __uint_as_float(r.w);
}
template <>
__device__ __forceinline__ void unpack16<__half>(const uint4& r, float* f) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    union { uint32_t u; __half2 h; } c;
    c.u = w[i];
    const float2 p = __half22float2(c.h);
    f[2 * i] = p.x;
    f[2 * i + 1] = p.y;
  }
}
template <>
__device__ __forceinline__ void unpack16<__nv_bfloat16>(const uint4& r, float* f) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {  // bf16 -> fp32 is exact: the 16 bits become the high half of the fp32 word
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

// Round-to-nearest-even conversion of kVec<T> floats back to the storage type.
template <typename T>
__device__ __forceinline__ uint4 pack16(const float* f);
template <>
__device__ __forceinline__ uint4 pack16<float>(const float* f) {
  return make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]), __float_as_uint(f[2]), __float_as_uint(f[3]));
}
template <>
__device__ __forceinline__ uint4 pack16<__half>(const float* f) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    union { uint32_t u; __half2 h; } c;
    c.h = __floats2half2_rn(f[2 * i], f[2 * i + 1]);
    w[i] = c.u;
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
template <>
__device__ __forceinline__ uint4 pack16<__nv_bfloat16>(const float* f) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    union { uint32_t u; __nv_bfloat162 h; } c;
    c.h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = c.u;
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// Block shape for a row of `nvec` 16-byte vectors cached in registers: `items` vectors per thread (1, 2, 4 or 8,
// at least g_norm_vec_min_items) and the smallest multiple of 32 threads that covers the row with at most
// kRowMaxThreads threads. Returns false when the row is too wide (or the vector path is disabled) -> scalar kernel.
constexpr int kRowMaxThreads = 512;
struct RowPlan {
  int items, threads;
};
inline bool plan_row(int nvec, RowPlan& p) {
  if (g_norm_vec_min_items <= 0) return false;
  int first = 1;
  while (first < g_norm_vec_min_items) first <<= 1;  // template instances exist for 1, 2, 4, 8 only
  for (int items = first; items <= 8; items <<= 1) {
    const int t = ceil_div(nvec, items);
    if (t <= kRowMaxThreads) {
      p.items = items;
      p.threads = t < 32 ? 32 : (t + 31) / 32 * 32;
      return true;
    }
  }
  return false;
}

// Vector-path applicability for a (rows, N) kernel: N a multiple of the vector width, every non-null pointer
// 16-byte aligned (then every row start is too), and the row fits in registers.
template <typename T>
inline bool vec_row_ok(int N, RowPlan& p, std::initializer_list<const void*> ptrs) {
  if (N % kVec<T> != 0) return false;
  for (const void* q : ptrs)
    if (q && !aligned16(q)) return false;
  return plan_row(N / kVec<T>, p);
}

// 16-byte global store as one st.global.v4.u32. A uint4 store through `reinterpret_cast<uint4*>(T* + offset)` was lowered to
// four 32-bit STG.E in the GEMM epilogues (the compiler cannot prove the alignment of the computed address), so the
// vector width is stated explicitly. `p` must be 16-byte aligned.
__device__ __forceinline__ void st_global16(void* p, const uint4& v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// ---- cp.async (sm_80+): 16-byte global->shared copies that bypass the register file (LDGSTS in SASS) ------------
// The bodies compile to nothing below sm_80; callers must not launch such kernels on older devices.
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gsrc, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  const unsigned dst = (unsigned)__cvta_generic_to_shared(smem_dst);
  const int src_bytes = pred ? 16 : 0;  // 0 -> nothing is read, all 16 destination bytes are zero-filled
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gsrc), "r"(src_bytes) : "memory");
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

}  // namespace kf
