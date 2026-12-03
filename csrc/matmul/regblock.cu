// Version C: register-blocked GEMM (block tile 128x128x8, thread tile 8x8).
//
// 256 threads (16x16) cooperatively compute a 128x128 tile of C. Each thread owns an 8x8 patch of
// accumulators held in registers, so every value read from shared memory feeds 8 FMAs (outer-product
// formulation: per k, load 8 A values + 8 B values, do 64 FMAs).
//
// Thread-tile layout: a thread (ty, tx) owns rows {ty*4 + i, 64 + ty*4 + i} and cols {tx*4 + j, 64 + tx*4 + j}
// for i, j in [0,4) -- two 4-wide groups 64 apart so every fragment read is a conflict-free float4 LDS.128
// (the 16 distinct tx values of a warp read 256 contiguous bytes; threads with equal ty broadcast).
//
// Shared memory: A tile is stored TRANSPOSED (As[k][m]) so that the per-k fragment of one thread is
// contiguous in m. Both tiles are double-buffered: the global loads for tile t+1 are issued into
// registers *before* computing on tile t and stored to the other buffer afterwards, which overlaps
// global latency with FMA work and needs a single __syncthreads() per K step.
//
// Loads: when K%4==0 (A) / N%4==0 (B), the tensor is fp32 and the pointers are 16B-aligned, tiles are read
// with float4 (LDG.128). Otherwise (odd shapes, fp16, bf16, unaligned views) a scalar path with
// per-element bounds checks is used. Out-of-range elements are zero-filled. Correct for any M, N, K.
#include <type_traits>

#include "../common/common.cuh"
#include "../occupancy.h"
#include "matmul.h"

namespace {

constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8, NTHREADS = 256;

// A tile: BM rows x BK cols; thread t loads 4 consecutive k of row (t>>1).
template <typename T, bool VEC>
__device__ __forceinline__ void load_a(const T* a, int M, int K, int bm0, int k0, int row, int k4, float (&r)[4]) {
  const int gr = bm0 + row, gk = k0 + k4;
  if constexpr (VEC) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (gr < M && gk < K) v = *reinterpret_cast<const float4*>(a + (size_t)gr * K + gk);  // K%4==0: all 4 in range
    r[0] = v.x, r[1] = v.y, r[2] = v.z, r[3] = v.w;
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i)
      r[i] = (gr < M && gk + i < K) ? kf::to_float(a[(size_t)gr * K + gk + i]) : 0.f;
  }
}

// B tile: BK rows x BN cols; thread t loads 4 consecutive n of k-row (t>>5).
template <typename T, bool VEC>
__device__ __forceinline__ void load_b(const T* b, int K, int N, int bn0, int k0, int krow, int n4, float (&r)[4]) {
  const int gk = k0 + krow, gn = bn0 + n4;
  if constexpr (VEC) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (gk < K && gn < N) v = *reinterpret_cast<const float4*>(b + (size_t)gk * N + gn);  // N%4==0
    r[0] = v.x, r[1] = v.y, r[2] = v.z, r[3] = v.w;
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      r[j] = (gk < K && gn + j < N) ? kf::to_float(b[(size_t)gk * N + gn + j]) : 0.f;
  }
}

// VA: A is read with float4 (fp32, K%4==0, aligned).  VB: B is read and C written with float4
// (fp32, N%4==0, aligned).  The vector flags are independent so e.g. K odd / N%4==0 still vectorizes B.
template <typename T, bool VA, bool VB>
__global__ void __launch_bounds__(NTHREADS)
    matmul_regblock_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c, int M, int N, int K) {
  static_assert(!(VA || VB) || std::is_same<T, float>::value, "vector paths are fp32 only");
  __shared__ __align__(16) float As[2][BK][BM];  // transposed: As[k][m]
  __shared__ __align__(16) float Bs[2][BK][BN];

  const int bz = blockIdx.z;
  a += (size_t)bz * M * K;
  b += (size_t)bz * K * N;
  c += (size_t)bz * M * N;

  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int bm0 = blockIdx.y * BM, bn0 = blockIdx.x * BN;
  const int a_row = tid >> 1, a_k4 = (tid & 1) * 4;
  const int b_krow = tid >> 5, b_n4 = (tid & 31) * 4;

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;

  float ra[4], rb[4];
  load_a<T, VA>(a, M, K, bm0, 0, a_row, a_k4, ra);
  load_b<T, VB>(b, K, N, bn0, 0, b_krow, b_n4, rb);
#pragma unroll
  for (int i = 0; i < 4; ++i) As[0][a_k4 + i][a_row] = ra[i];
  *reinterpret_cast<float4*>(&Bs[0][b_krow][b_n4]) = make_float4(rb[0], rb[1], rb[2], rb[3]);
  __syncthreads();

  int buf = 0;
  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool has_next = k0 + BK < K;
    if (has_next) {  // issue next tile's global loads first; they land in registers while we compute
      load_a<T, VA>(a, M, K, bm0, k0 + BK, a_row, a_k4, ra);
      load_b<T, VB>(b, K, N, bn0, k0 + BK, b_krow, b_n4, rb);
    }
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      const float4 a0 = *reinterpret_cast<const float4*>(&As[buf][kk][ty * 4]);
      const float4 a1 = *reinterpret_cast<const float4*>(&As[buf][kk][ty * 4 + 64]);
      const float4 b0 = *reinterpret_cast<const float4*>(&Bs[buf][kk][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4*>(&Bs[buf][kk][tx * 4 + 64]);
      const float af[TM] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float bf[TN] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += af[i] * bf[j];
    }
    if (has_next) {
#pragma unroll
      for (int i = 0; i < 4; ++i) As[buf ^ 1][a_k4 + i][a_row] = ra[i];
      *reinterpret_cast<float4*>(&Bs[buf ^ 1][b_krow][b_n4]) = make_float4(rb[0], rb[1], rb[2], rb[3]);
    }
    // One barrier per step: (1) all reads of buf are done before it is overwritten two steps later,
    // (2) writes to buf^1 are visible before the next step reads them.
    __syncthreads();
    buf ^= 1;
  }

  // Epilogue: acc[i][jg*4 + j] -> C[bm0 + ty*4 + (i>>2)*64 + (i&3)][bn0 + tx*4 + jg*64 + j]
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = bm0 + ty * 4 + (i >> 2) * 64 + (i & 3);
    if (row >= M) continue;
#pragma unroll
    for (int jg = 0; jg < 2; ++jg) {
      const int col = bn0 + tx * 4 + jg * 64;
      T* cp = c + (size_t)row * N + col;
      if constexpr (VB) {
        if (col < N)  // N%4==0: the whole float4 is in range
          *reinterpret_cast<float4*>(cp) =
              make_float4(acc[i][jg * 4], acc[i][jg * 4 + 1], acc[i][jg * 4 + 2], acc[i][jg * 4 + 3]);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (col + j < N) cp[j] = kf::from_float<T>(acc[i][jg * 4 + j]);
      }
    }
  }
}

template <typename T>
void launch_regblock(const kf::GemmArgs& g, bool va, bool vb, cudaStream_t stream) {
  dim3 block(NTHREADS);
  dim3 grid(kf::ceil_div(g.N, BN), kf::ceil_div(g.M, BM), g.batch);
  const T *A = kf::ptr<T>(g.A), *B = kf::ptr<T>(g.B);
  T* C = kf::ptr<T>(g.C);
  if constexpr (std::is_same<T, float>::value) {
    if (va && vb)
      matmul_regblock_kernel<T, true, true><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
    else if (va)
      matmul_regblock_kernel<T, true, false><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
    else if (vb)
      matmul_regblock_kernel<T, false, true><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
    else
      matmul_regblock_kernel<T, false, false><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
  } else {
    matmul_regblock_kernel<T, false, false><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
  }
}

}  // namespace

at::Tensor matmul_regblock(const at::Tensor& a, const at::Tensor& b) {
  const c10::cuda::OptionalCUDAGuard guard(a.device());
  auto g = kf::matmul_prepare(a, b);
  if (kf::matmul_degenerate(g)) return g.C.view(kf::matmul_out_shape(a, b));
  const bool fp32 = a.scalar_type() == at::kFloat;
  const bool va = fp32 && g.K % 4 == 0 && kf::aligned16(g.A.data_ptr());
  const bool vb = fp32 && g.N % 4 == 0 && kf::aligned16(g.B.data_ptr()) && kf::aligned16(g.C.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  KF_DISPATCH_FLOAT(a.scalar_type(), "matmul_regblock", [&] { launch_regblock<scalar_t>(g, va, vb, stream); });
  KF_LAUNCH_CHECK();
  return g.C.view(kf::matmul_out_shape(a, b));
}

namespace kf {
void occupancy_matmul_regblock(OccList& out) {
  out.push_back({"matmul:regblock", "fp32 scalar loads", (const void*)matmul_regblock_kernel<float, false, false>, NTHREADS, 0});
  out.push_back({"matmul:regblock", "fp32 float4 B/C", (const void*)matmul_regblock_kernel<float, false, true>, NTHREADS, 0});
  out.push_back({"matmul:regblock", "fp32 float4 A", (const void*)matmul_regblock_kernel<float, true, false>, NTHREADS, 0});
  out.push_back({"matmul:regblock", "fp32 float4 A,B/C", (const void*)matmul_regblock_kernel<float, true, true>, NTHREADS, 0});
  out.push_back({"matmul:regblock", "fp16", (const void*)matmul_regblock_kernel<__half, false, false>, NTHREADS, 0});
  out.push_back({"matmul:regblock", "bf16", (const void*)matmul_regblock_kernel<__nv_bfloat16, false, false>, NTHREADS, 0});
}
}  // namespace kf
