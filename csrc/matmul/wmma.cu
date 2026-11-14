// Version D: Tensor Core GEMM via nvcuda::wmma (16x16x16 fragments), fp16 / bf16 inputs, fp32 accumulate.
//
// Block tile 128x128x32, 256 threads = 8 warps arranged 2 (M) x 4 (N); each warp owns a 64x32 sub-tile
// = 4x2 accumulator fragments (64 fp32 registers/thread). Per BK=32 step the block stages A (128x32) and
// B (32x128) in shared memory, then each warp runs 2 k-substeps of 16: load 4 A fragments + 2 B
// fragments from smem, 8 mma_sync.
//
// Shared memory: A tile [128][32+8], B tile [32][128+8] (halves). The +8-element (16 B) row padding
// skews rows across banks (ldm = 40 / 136 elements) while keeping every fragment pointer 32-byte aligned,
// which load_matrix_sync requires (row offsets are multiples of 16 rows -> 16*80 B and 16*272 B).
// Global->smem tile copies are cooperative and coalesced; with K%8==0 (A) / N%8==0 (B) and 16B-aligned
// pointers they use 16-byte vector loads, otherwise scalar loads. Out-of-range elements are zero-filled
// so partial tiles along M, N and K contribute nothing -- correct for any M, N, K.
//
// Epilogue: each warp stages one 16x16 fp32 fragment at a time in a private smem tile, then its lanes
// convert to T and store only in-bounds elements (so no padding is needed in C).
//
// bf16 fragments require sm_80+; for sm < 80 the bf16 instantiation compiles to a trap (the Python wrapper
// rejects bf16 on such devices with UnsupportedError before launch).
#include <mma.h>

#include <type_traits>

#include "../common/common.cuh"
#include "matmul.h"

using namespace nvcuda;

namespace {

constexpr int BM = 128, BN = 128, BK = 32, WM = 64, WN = 32, NTHREADS = 256;
constexpr int LDA = BK + 8, LDB = BN + 8, LDS = 16 + 4;  // smem leading dimensions (elements)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
constexpr bool kNoBf16Arch = true;
#else
constexpr bool kNoBf16Arch = false;
#endif

// Copy a ROWS x COLS tile of the row-major matrix g (nrows x ncols, leading dim ldg) starting at
// (row0, col0) into smem (leading dim LDS_), zero-filling outside the matrix.
template <typename T, int ROWS, int COLS, int LDS_, bool VEC>
__device__ __forceinline__ void load_tile(T* smem, const T* g, int ldg, int row0, int col0, int nrows, int ncols) {
  if constexpr (VEC) {  // 8 elements (16 B) per access; ncols % 8 == 0 and ldg % 8 == 0 guaranteed by the host
    constexpr int CV = COLS / 8;
    for (int i = threadIdx.x; i < ROWS * CV; i += NTHREADS) {
      const int r = i / CV, c = (i % CV) * 8;
      const int gr = row0 + r, gc = col0 + c;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (gr < nrows && gc < ncols) v = *reinterpret_cast<const uint4*>(g + (size_t)gr * ldg + gc);
      *reinterpret_cast<uint4*>(smem + r * LDS_ + c) = v;
    }
  } else {
    const T zero = kf::from_float<T>(0.f);
    for (int i = threadIdx.x; i < ROWS * COLS; i += NTHREADS) {
      const int r = i / COLS, c = i % COLS;
      const int gr = row0 + r, gc = col0 + c;
      smem[r * LDS_ + c] = (gr < nrows && gc < ncols) ? g[(size_t)gr * ldg + gc] : zero;
    }
  }
}

template <typename T, bool VA, bool VB>
__global__ void __launch_bounds__(NTHREADS)
    matmul_wmma_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c, int M, int N, int K) {
  if constexpr (kNoBf16Arch && std::is_same<T, __nv_bfloat16>::value) {
    __trap();
  } else {
    // Raw byte buffers: avoids static-init concerns for the fp16/bf16 class types in __shared__.
    __shared__ __align__(128) unsigned char smA[BM * LDA * sizeof(T)];
    __shared__ __align__(128) unsigned char smB[BK * LDB * sizeof(T)];
    __shared__ __align__(128) float stage[(NTHREADS / 32) * 16 * LDS];
    T* As = reinterpret_cast<T*>(smA);
    T* Bs = reinterpret_cast<T*>(smB);

    const int bz = blockIdx.z;
    a += (size_t)bz * M * K;
    b += (size_t)bz * K * N;
    c += (size_t)bz * M * N;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp >> 2, wc = warp & 3;  // warp row (0..1) / col (0..3) within the block tile
    const int bm0 = blockIdx.y * BM, bn0 = blockIdx.x * BN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WM / 16][WN / 16];
#pragma unroll
    for (int i = 0; i < WM / 16; ++i)
#pragma unroll
      for (int j = 0; j < WN / 16; ++j) wmma::fill_fragment(acc[i][j], 0.f);

    for (int k0 = 0; k0 < K; k0 += BK) {
      load_tile<T, BM, BK, LDA, VA>(As, a, K, bm0, k0, M, K);
      load_tile<T, BK, BN, LDB, VB>(Bs, b, N, k0, bn0, K, N);
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> fa[WM / 16];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> fb[WN / 16];
#pragma unroll
        for (int i = 0; i < WM / 16; ++i) wmma::load_matrix_sync(fa[i], As + (wr * WM + i * 16) * LDA + kk, LDA);
#pragma unroll
        for (int j = 0; j < WN / 16; ++j) wmma::load_matrix_sync(fb[j], Bs + kk * LDB + wc * WN + j * 16, LDB);
#pragma unroll
        for (int i = 0; i < WM / 16; ++i)
#pragma unroll
          for (int j = 0; j < WN / 16; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
      }
      __syncthreads();  // smem tiles are overwritten next iteration
    }

    // Epilogue: per-warp private staging tile -> bounds-checked, converting stores.
    float* st = stage + warp * 16 * LDS;
#pragma unroll
    for (int i = 0; i < WM / 16; ++i) {
#pragma unroll
      for (int j = 0; j < WN / 16; ++j) {
        wmma::store_matrix_sync(st, acc[i][j], LDS, wmma::mem_row_major);
        __syncwarp();
        const int r0 = bm0 + wr * WM + i * 16, c0 = bn0 + wc * WN + j * 16;
#pragma unroll
        for (int e = lane; e < 256; e += 32) {
          const int r = e >> 4, cc = e & 15;
          if (r0 + r < M && c0 + cc < N) c[(size_t)(r0 + r) * N + c0 + cc] = kf::from_float<T>(st[r * LDS + cc]);
        }
        __syncwarp();  // st is reused by the next fragment
      }
    }
  }
}

template <typename T>
void launch_wmma(const kf::GemmArgs& g, bool va, bool vb, cudaStream_t stream) {
  dim3 block(NTHREADS);
  dim3 grid(kf::ceil_div(g.N, BN), kf::ceil_div(g.M, BM), g.batch);
  const T *A = kf::ptr<T>(g.A), *B = kf::ptr<T>(g.B);
  T* C = kf::ptr<T>(g.C);
  if (va && vb)
    matmul_wmma_kernel<T, true, true><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
  else if (va)
    matmul_wmma_kernel<T, true, false><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
  else if (vb)
    matmul_wmma_kernel<T, false, true><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
  else
    matmul_wmma_kernel<T, false, false><<<grid, block, 0, stream>>>(A, B, C, g.M, g.N, g.K);
}

}  // namespace

at::Tensor matmul_wmma(const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16,
              "matmul_wmma: only fp16 and bf16 inputs are supported (got ", a.scalar_type(), ")");
  const c10::cuda::OptionalCUDAGuard guard(a.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major >= 7, "matmul_wmma requires compute capability >= 7.0");
  TORCH_CHECK(a.scalar_type() != at::kBFloat16 || prop->major >= 8, "matmul_wmma: bf16 requires compute capability >= 8.0");
  auto g = kf::matmul_prepare(a, b);
  if (kf::matmul_degenerate(g)) return g.C.view(kf::matmul_out_shape(a, b));
  const bool va = g.K % 8 == 0 && kf::aligned16(g.A.data_ptr());
  const bool vb = g.N % 8 == 0 && kf::aligned16(g.B.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (a.scalar_type() == at::kHalf)
    launch_wmma<__half>(g, va, vb, stream);
  else
    launch_wmma<__nv_bfloat16>(g, va, vb, stream);
  KF_LAUNCH_CHECK();
  return g.C.view(kf::matmul_out_shape(a, b));
}
