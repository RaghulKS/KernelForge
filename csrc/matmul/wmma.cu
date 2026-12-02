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
//
// This file also holds `wmma_pipe` (second half of the file): the same Tensor Core math with a multi-stage
// cp.async global->shared pipeline. `wmma` above is kept unchanged as the progression baseline.
#include <mma.h>

#include <type_traits>

#include "../common/common.cuh"
#include "../occupancy.h"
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

// =====================================================================================================
// wmma_pipe: pipelined Tensor Core GEMM (sm_80+).
//
// Same 128x128x32 block tile, 8 warps (2 x 4), warp tile 64x32 = 4x2 wmma fragments and the same smem padding as
// `wmma`, but the global->shared copies of tile k+STAGES-1 are asynchronous (cp.async.cg, 16 B each, LDGSTS in SASS)
// and overlap with the HMMA work on tile k:
//
//     prologue : issue tiles 0 .. STAGES-2                              (one commit group per tile)
//     iteration: cp.async.wait_group(STAGES-2)  -> tile k has landed (this thread's copies)
//                __syncthreads()                -> everyone's copies visible AND everyone is done reading the
//                                                  stage that is about to be overwritten (tile k-1)
//                issue tile k+STAGES-1 into stage (k-1) % STAGES, commit
//                16x16x16 mma over stage k % STAGES
//
// i.e. one barrier per BK=32 step (the wmma kernel needs two and has no copy/compute overlap at all). Shared memory is
// dynamic: STAGES * (128*40 + 32*136) * 2 B = 18944 B per stage (56832 B for 3 stages, opt-in above 48 KB).
//
// Boundaries / alignment. VA (K % 8 == 0 and A 16-byte aligned) and VB (N % 8 == 0 and B aligned) select the
// cp.async path for that operand: each 16-byte chunk is either entirely inside the matrix or entirely outside, and
// outside chunks are zero-filled by cp.async itself (src-size 0), so partial tiles along M, N and K add exact
// zeros. Operands that do not satisfy this (odd K / N, misaligned views) use element-wise predicated loads with
// zero fill into the same stage buffers (synchronous, ordered by the same barriers) -- correct for any M, N, K.
//
// Epilogue: accumulators go through a per-warp smem staging tile (the pipeline buffers are reused after a full
// cp.async drain), then each lane converts 8 consecutive columns and writes them with one 16-byte store when
// N % 8 == 0 (C is a fresh allocation, hence aligned), otherwise element-wise with bounds checks.
//
// Pre-sm_80 builds compile the kernel body to a trap (cp.async does not exist there); the Python wrapper and the host
// function reject such devices before launch.
// =====================================================================================================
namespace {

constexpr int PBM = 128, PBN = 128, PBK = 32, PTHREADS = 256;
constexpr int PLDA = PBK + 8, PLDB = PBN + 8, PLDS = 32 + 4;  // smem leading dims (A, B in elements; staging in floats)
constexpr int PA_ELEMS = PBM * PLDA, PB_ELEMS = PBK * PLDB;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
constexpr bool kNoPipeArch = true;
#else
constexpr bool kNoPipeArch = false;
#endif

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

// Issue the copies of K tile `k0` (A: 128x32, B: 32x128) into one pipeline stage.
template <typename T, bool VA, bool VB>
__device__ __forceinline__ void pipe_load_stage(T* As, T* Bs, const T* __restrict__ a, const T* __restrict__ b, int M,
                                                int N, int K, int bm0, int bn0, int k0) {
  const int tid = threadIdx.x;
  if constexpr (VA) {  // 128 rows x 4 chunks of 8 halves = 512 chunks, 2 per thread
#pragma unroll
    for (int n = 0; n < PBM * PBK / 8 / PTHREADS; ++n) {
      const int q = tid + n * PTHREADS, r = q >> 2, c = (q & 3) * 8;
      const int gr = bm0 + r, gc = k0 + c;
      const bool ok = gr < M && gc < K;  // K % 8 == 0: the chunk is entirely in or entirely out
      cp_async16(As + r * PLDA + c, ok ? a + (size_t)gr * K + gc : a, ok);
    }
  } else {
    const T zero = kf::from_float<T>(0.f);
    for (int i = tid; i < PBM * PBK; i += PTHREADS) {
      const int r = i / PBK, c = i % PBK;
      const int gr = bm0 + r, gc = k0 + c;
      As[r * PLDA + c] = (gr < M && gc < K) ? a[(size_t)gr * K + gc] : zero;
    }
  }
  if constexpr (VB) {  // 32 rows x 16 chunks = 512 chunks, 2 per thread
#pragma unroll
    for (int n = 0; n < PBK * PBN / 8 / PTHREADS; ++n) {
      const int q = tid + n * PTHREADS, r = q >> 4, c = (q & 15) * 8;
      const int gr = k0 + r, gc = bn0 + c;
      const bool ok = gr < K && gc < N;  // N % 8 == 0
      cp_async16(Bs + r * PLDB + c, ok ? b + (size_t)gr * N + gc : b, ok);
    }
  } else {
    const T zero = kf::from_float<T>(0.f);
    for (int i = tid; i < PBK * PBN; i += PTHREADS) {
      const int r = i / PBN, c = i % PBN;
      const int gr = k0 + r, gc = bn0 + c;
      Bs[r * PLDB + c] = (gr < K && gc < N) ? b[(size_t)gr * N + gc] : zero;
    }
  }
}

template <typename T, bool VA, bool VB, int STAGES>
__global__ void __launch_bounds__(PTHREADS, (STAGES <= 2 ? 2 : 1))
    matmul_wmma_pipe_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c, int M, int N, int K) {
  if constexpr (kNoPipeArch) {
    __trap();
  } else {
    extern __shared__ __align__(128) unsigned char pipe_smem[];
    T* smem = reinterpret_cast<T*>(pipe_smem);

    const int bz = blockIdx.z;
    a += (size_t)bz * M * K;
    b += (size_t)bz * K * N;
    c += (size_t)bz * M * N;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp >> 2, wc = warp & 3;  // warp row (0..1) / col (0..3) in the 2 x 4 warp grid
    const int bm0 = blockIdx.y * PBM, bn0 = blockIdx.x * PBN;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);

    const int KT = (K + PBK - 1) / PBK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < KT) pipe_load_stage<T, VA, VB>(smem + s * (PA_ELEMS + PB_ELEMS), smem + s * (PA_ELEMS + PB_ELEMS) + PA_ELEMS,
                                             a, b, M, N, K, bm0, bn0, s * PBK);
      cp_async_commit();  // empty groups keep the wait_group arithmetic uniform
    }

    for (int kt = 0; kt < KT; ++kt) {
      cp_async_wait<STAGES - 2>();
      __syncthreads();
      const int nk = kt + STAGES - 1;
      if (nk < KT) {
        T* st = smem + (nk % STAGES) * (PA_ELEMS + PB_ELEMS);
        pipe_load_stage<T, VA, VB>(st, st + PA_ELEMS, a, b, M, N, K, bm0, bn0, nk * PBK);
      }
      cp_async_commit();

      const T* As = smem + (kt % STAGES) * (PA_ELEMS + PB_ELEMS);
      const T* Bs = As + PA_ELEMS;
#pragma unroll
      for (int kk = 0; kk < PBK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> fa[4];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> fb[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(fa[i], As + (wr * 64 + i * 16) * PLDA + kk, PLDA);
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], Bs + kk * PLDB + wc * 32 + j * 16, PLDB);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
      }
    }
    cp_async_wait<0>();
    __syncthreads();  // pipeline buffers are reused as epilogue staging

    float* stage = reinterpret_cast<float*>(pipe_smem) + warp * 16 * PLDS;  // 16 x 36 floats per warp, 32 B aligned
    const bool vec_c = (N & 7) == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wmma::store_matrix_sync(stage, acc[i][0], PLDS, wmma::mem_row_major);
      wmma::store_matrix_sync(stage + 16, acc[i][1], PLDS, wmma::mem_row_major);
      __syncwarp();
      const int r0 = bm0 + wr * 64 + i * 16, c0 = bn0 + wc * 32;
      if (vec_c) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int e = lane + t * 32, r = e >> 2, cv = (e & 3) * 8;
          if (r0 + r < M && c0 + cv < N) {  // N % 8 == 0: the 8 columns are all in range
            const float4 lo = *reinterpret_cast<const float4*>(stage + r * PLDS + cv);
            const float4 hi = *reinterpret_cast<const float4*>(stage + r * PLDS + cv + 4);
            const float o[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            *reinterpret_cast<uint4*>(c + (size_t)(r0 + r) * N + c0 + cv) = kf::pack16<T>(o);
          }
        }
      } else {
#pragma unroll
        for (int e = lane; e < 16 * 32; e += 32) {
          const int r = e >> 5, cc = e & 31;
          if (r0 + r < M && c0 + cc < N) c[(size_t)(r0 + r) * N + c0 + cc] = kf::from_float<T>(stage[r * PLDS + cc]);
        }
      }
      __syncwarp();  // stage is reused by the next fragment row
    }
  }
}

template <typename T, bool VA, bool VB, int STAGES>
void launch_pipe_k(const kf::GemmArgs& g, cudaStream_t stream) {
  constexpr size_t kSmem = (size_t)STAGES * (PA_ELEMS + PB_ELEMS) * sizeof(T);
  static bool configured[64] = {};  // one-time (per device) opt-in for > 48 KB dynamic shared memory
  const int dev = at::cuda::current_device();
  if (!configured[dev & 63]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(matmul_wmma_pipe_kernel<T, VA, VB, STAGES>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
    configured[dev & 63] = true;
  }
  dim3 grid(kf::ceil_div(g.N, PBN), kf::ceil_div(g.M, PBM), g.batch);
  matmul_wmma_pipe_kernel<T, VA, VB, STAGES><<<grid, PTHREADS, kSmem, stream>>>(
      kf::ptr<T>(g.A), kf::ptr<T>(g.B), kf::ptr<T>(g.C), g.M, g.N, g.K);
}

constexpr int kPipeDefaultStages = 3;

template <typename T>
void launch_pipe(const kf::GemmArgs& g, bool va, bool vb, int stages, cudaStream_t stream) {
  if (stages == 0) stages = kPipeDefaultStages;
  if (stages == 3) {
    if (va && vb) launch_pipe_k<T, true, true, 3>(g, stream);
    else if (va) launch_pipe_k<T, true, false, 3>(g, stream);
    else if (vb) launch_pipe_k<T, false, true, 3>(g, stream);
    else launch_pipe_k<T, false, false, 3>(g, stream);
    return;
  }
  // Tuning instances (see docs/optimization-log.md): only built for the aligned fast path.
  TORCH_CHECK((stages == 2 || stages == 4) && va && vb,
              "matmul_wmma_pipe: stages must be 0 (default), 3, or 2/4 with K % 8 == 0, N % 8 == 0 and aligned inputs");
  if (stages == 2) launch_pipe_k<T, true, true, 2>(g, stream);
  else launch_pipe_k<T, true, true, 4>(g, stream);
}

template <typename T>
void occ_pipe(kf::OccList& out, const char* tn) {
  auto add = [&](const char* what, const void* f, size_t smem) {
    out.push_back({"matmul:wmma_pipe", std::string(tn) + " " + what, f, PTHREADS, smem});
  };
  constexpr size_t unit = (size_t)(PA_ELEMS + PB_ELEMS) * sizeof(T);
  add("3-stage aligned", (const void*)matmul_wmma_pipe_kernel<T, true, true, 3>, 3 * unit);
  add("3-stage A scalar", (const void*)matmul_wmma_pipe_kernel<T, false, true, 3>, 3 * unit);
  add("3-stage B scalar", (const void*)matmul_wmma_pipe_kernel<T, true, false, 3>, 3 * unit);
  add("3-stage A,B scalar", (const void*)matmul_wmma_pipe_kernel<T, false, false, 3>, 3 * unit);
  add("2-stage aligned (tuning)", (const void*)matmul_wmma_pipe_kernel<T, true, true, 2>, 2 * unit);
  add("4-stage aligned (tuning)", (const void*)matmul_wmma_pipe_kernel<T, true, true, 4>, 4 * unit);
}

template <typename T>
void occ_wmma(kf::OccList& out, const char* tn) {
  auto add = [&](const char* what, const void* f) {
    out.push_back({"matmul:wmma", std::string(tn) + " " + what, f, NTHREADS, 0});
  };
  add("aligned", (const void*)matmul_wmma_kernel<T, true, true>);
  add("A scalar", (const void*)matmul_wmma_kernel<T, false, true>);
  add("B scalar", (const void*)matmul_wmma_kernel<T, true, false>);
  add("A,B scalar", (const void*)matmul_wmma_kernel<T, false, false>);
}

}  // namespace

namespace kf {
void occupancy_matmul_wmma(OccList& out) {
  occ_wmma<__half>(out, "fp16");
  occ_wmma<__nv_bfloat16>(out, "bf16");
  occ_pipe<__half>(out, "fp16");
  occ_pipe<__nv_bfloat16>(out, "bf16");
}
}  // namespace kf

at::Tensor matmul_wmma_pipe(const at::Tensor& a, const at::Tensor& b, int64_t stages) {
  TORCH_CHECK(a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16,
              "matmul_wmma_pipe: only fp16 and bf16 inputs are supported (got ", a.scalar_type(), ")");
  const c10::cuda::OptionalCUDAGuard guard(a.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major >= 8, "matmul_wmma_pipe requires compute capability >= 8.0 (cp.async)");
  auto g = kf::matmul_prepare(a, b);
  if (kf::matmul_degenerate(g)) return g.C.view(kf::matmul_out_shape(a, b));
  const bool va = g.K % 8 == 0 && kf::aligned16(g.A.data_ptr());
  const bool vb = g.N % 8 == 0 && kf::aligned16(g.B.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (a.scalar_type() == at::kHalf)
    launch_pipe<__half>(g, va, vb, (int)stages, stream);
  else
    launch_pipe<__nv_bfloat16>(g, va, vb, (int)stages, stream);
  KF_LAUNCH_CHECK();
  return g.C.view(kf::matmul_out_shape(a, b));
}
