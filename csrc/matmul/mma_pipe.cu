// Version F: mma_pipe -- the Tensor Core GEMM written directly against the PTX instructions (ldmatrix + mma.sync) with a
// cp.async multi-stage pipeline and an XOR-swizzled, padding-free shared-memory layout. fp16 / bf16 in, fp32 accumulate.
// sm_80+ only.
//
// Why a third Tensor Core kernel after `wmma` and `wmma_pipe`? SASS of the wmma-API kernels showed that
// wmma::load_matrix_sync of bf16 fragments lowers to ~73 scalar LDS + MOVM.16.MT88 per K tile instead of the 12 LDSM
// (ldmatrix) that fp16 gets, and the +8-element row padding that keeps ldmatrix conflict-free costs 13 % of the shared
// memory, which caps `wmma_pipe` at 1 block (8 warps) per SM with 3 stages. Here:
//
//  * Block tile 128x128x32, 256 threads = 8 warps (2 x 4), warp tile 64x32 = 4 (m16) x 4 (n8) mma.m16n8k16 tiles
//    (64 fp32 accumulators / thread). Per k16 step a warp issues 4 ldmatrix.x4 (A), 2 ldmatrix.x4.trans (B) and 16 mma.
//  * Shared tiles carry NO padding: A is [128][32] halves (4 x 16-byte chunks per row), B is [32][128] halves (16 chunks per
//    row). The 16-byte chunk index is XOR-swizzled with a function of the row (A: (row>>1)&3, B: row&7), so every 8-row
//    ldmatrix phase touches 8 distinct 16-byte bank groups (conflict free) and so do the cp.async writes.
//  * One stage = 8 KB (A) + 8 KB (B) = 16 KB; 3 stages = 48 KB, so TWO blocks (16 warps) fit in an SM's 100 KB of shared
//    memory (launch bounds (256, 2) -> <= 128 registers), versus one block for `wmma_pipe`.
//  * Same pipeline protocol as `wmma_pipe` (wait_group, one barrier per BK step, refill the stage consumed last step),
//    same VA / VB split between cp.async (K%8==0 / N%8==0 and 16-byte-aligned operand) and predicated scalar loads with
//    zero fill, so any M, N, K and any contiguous view is handled. Partial tiles are zero-filled (cp.async src-size 0).
//  * Epilogue: accumulators -> per-warp fp32 staging tile in smem (pipeline buffers reused after a full drain) -> 16-byte
//    stores when N%8==0 (C is a fresh allocation, hence aligned), element-wise bounds-checked stores otherwise.
//
// Fragment layouts (PTX ISA, mma.m16n8k16 row.col): A (16x16, row-major in smem) comes from ldmatrix.x4 where lane l supplies
// the address of row (l&15), 16-byte column block (l>>4); B (k16 x n8, stored [k][n]) comes from ldmatrix.x4.trans where lane l
// supplies row k = (l&7) + 8*((l>>3)&1) and column block (l>>4), giving {b0,b1} / {b2,b3} of two adjacent n8 tiles.
//
// Below sm_80 the kernel body is a trap; the Python wrapper and the host function reject such devices before launch.
#include <type_traits>

#include "../common/common.cuh"
#include "../occupancy.h"
#include "matmul.h"

namespace {

constexpr int MBM = 128, MBN = 128, MBK = 32, MTHREADS = 256;
constexpr int MA_BYTES = MBM * MBK * 2, MB_BYTES = MBK * MBN * 2;  // 8192 each
constexpr int MSTAGE_BYTES = MA_BYTES + MB_BYTES;                   // 16384
constexpr int MLDS = 32 + 4;                                         // epilogue staging pitch (floats)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
constexpr bool kNoMmaArch = true;
#else
constexpr bool kNoMmaArch = false;
#endif

// Element offsets (in halves) of tile element (r, c) inside the swizzled A / B stage buffers.
__device__ __forceinline__ int a_off(int r, int c) { return r * MBK + ((((c >> 3) ^ ((r >> 1) & 3)) << 3) | (c & 7)); }
__device__ __forceinline__ int b_off(int r, int c) { return r * MBN + ((((c >> 3) ^ (r & 7)) << 3) | (c & 7)); }

template <typename T, bool VA, bool VB>
__device__ __forceinline__ void mma_load_stage(T* As, T* Bs, const T* __restrict__ a, const T* __restrict__ b, int M, int N,
                                               int K, int bm0, int bn0, int k0) {
  const int tid = threadIdx.x;
  if constexpr (VA) {  // 128 rows x 4 chunks = 512 chunks, 2 per thread
#pragma unroll
    for (int n = 0; n < MBM * MBK / 8 / MTHREADS; ++n) {
      const int q = tid + n * MTHREADS, r = q >> 2, c = (q & 3) * 8;
      const int gr = bm0 + r, gc = k0 + c;
      const bool ok = gr < M && gc < K;  // K % 8 == 0: the chunk is entirely in or entirely out
      kf::cp_async16(As + a_off(r, c), ok ? a + (size_t)gr * K + gc : a, ok);
    }
  } else {
    const T zero = kf::from_float<T>(0.f);
    for (int i = tid; i < MBM * MBK; i += MTHREADS) {
      const int r = i / MBK, c = i % MBK;
      const int gr = bm0 + r, gc = k0 + c;
      As[a_off(r, c)] = (gr < M && gc < K) ? a[(size_t)gr * K + gc] : zero;
    }
  }
  if constexpr (VB) {  // 32 rows x 16 chunks = 512 chunks, 2 per thread
#pragma unroll
    for (int n = 0; n < MBK * MBN / 8 / MTHREADS; ++n) {
      const int q = tid + n * MTHREADS, r = q >> 4, c = (q & 15) * 8;
      const int gr = k0 + r, gc = bn0 + c;
      const bool ok = gr < K && gc < N;  // N % 8 == 0
      kf::cp_async16(Bs + b_off(r, c), ok ? b + (size_t)gr * N + gc : b, ok);
    }
  } else {
    const T zero = kf::from_float<T>(0.f);
    for (int i = tid; i < MBK * MBN; i += MTHREADS) {
      const int r = i / MBN, c = i % MBN;
      const int gr = k0 + r, gc = bn0 + c;
      Bs[b_off(r, c)] = (gr < K && gc < N) ? b[(size_t)gr * N + gc] : zero;
    }
  }
}

// The PTX below needs sm_80 (ldmatrix: sm_75, mma.m16n8k16 / bf16: sm_80); older builds compile these to nothing and
// the kernel body is a trap there.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define KF_MMA_PTX 1
#endif

__device__ __forceinline__ void ldsm_x4(unsigned addr, unsigned (&r)[4]) {
#ifdef KF_MMA_PTX
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#endif
}
__device__ __forceinline__ void ldsm_x4_trans(unsigned addr, unsigned (&r)[4]) {
#ifdef KF_MMA_PTX
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
#endif
}

template <typename T>
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#ifdef KF_MMA_PTX
  if constexpr (std::is_same<T, __half>::value) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  } else {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  }
#endif
}

template <typename T, bool VA, bool VB, int STAGES>
__global__ void __launch_bounds__(MTHREADS, (STAGES <= 3 ? 2 : 1))
    matmul_mma_pipe_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c, int M, int N, int K) {
  if constexpr (kNoMmaArch) {
    __trap();
  } else {
    extern __shared__ __align__(128) unsigned char mma_smem[];
    const unsigned smem_base = (unsigned)__cvta_generic_to_shared(mma_smem);

    const int bz = blockIdx.z;
    a += (size_t)bz * M * K;
    b += (size_t)bz * K * N;
    c += (size_t)bz * M * N;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp >> 2, wc = warp & 3;  // warp row (0..1) / col (0..3) in the 2 x 4 warp grid
    const int bm0 = blockIdx.y * MBM, bn0 = blockIdx.x * MBN;

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    // Per-lane ldmatrix address pieces (bytes inside a stage). A: row (l&15) of the warp's 16-row block, chunk (l>>4);
    // the swizzle key ((row>>1)&3) is the same for all four m16 blocks. B: k row (l&7)+8*((l>>3)&1), n chunk
    // wc*4 + 2*jp + (l>>4), key (k&7) = l&7.
    const unsigned a_row_off = (unsigned)((wr * 64 + (lane & 15)) * (MBK * 2));
    const int a_key = (lane >> 1) & 3, a_chunk0 = lane >> 4;
    const unsigned b_row_off = (unsigned)(((lane & 7) + ((lane >> 3) & 1) * 8) * (MBN * 2));
    const int b_key = lane & 7;

    const int KT = (K + MBK - 1) / MBK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < KT) {
        T* st = reinterpret_cast<T*>(mma_smem + s * MSTAGE_BYTES);
        mma_load_stage<T, VA, VB>(st, st + MA_BYTES / 2, a, b, M, N, K, bm0, bn0, s * MBK);
      }
      kf::cp_async_commit();  // empty groups keep the wait_group arithmetic uniform
    }

    for (int kt = 0; kt < KT; ++kt) {
      kf::cp_async_wait<STAGES - 2>();
      __syncthreads();
      const int nk = kt + STAGES - 1;
      if (nk < KT) {
        T* st = reinterpret_cast<T*>(mma_smem + (nk % STAGES) * MSTAGE_BYTES);
        mma_load_stage<T, VA, VB>(st, st + MA_BYTES / 2, a, b, M, N, K, bm0, bn0, nk * MBK);
      }
      kf::cp_async_commit();

      const unsigned a_base = smem_base + (kt % STAGES) * MSTAGE_BYTES;
      const unsigned b_base = a_base + MA_BYTES;
#pragma unroll
      for (int ks = 0; ks < MBK / 16; ++ks) {
        unsigned fa[4][4], fb[2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          ldsm_x4(a_base + a_row_off + i * (16 * MBK * 2) + (((ks * 2 + a_chunk0) ^ a_key) << 4), fa[i]);
#pragma unroll
        for (int jp = 0; jp < 2; ++jp)
          ldsm_x4_trans(b_base + b_row_off + ks * (16 * MBN * 2) + ((((wc * 4 + jp * 2 + (lane >> 4)) ^ b_key)) << 4), fb[jp]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int jp = 0; jp < 2; ++jp) {
            mma16816<T>(acc[i][2 * jp], fa[i], fb[jp][0], fb[jp][1]);
            mma16816<T>(acc[i][2 * jp + 1], fa[i], fb[jp][2], fb[jp][3]);
          }
      }
    }
    kf::cp_async_wait<0>();
    __syncthreads();  // pipeline buffers are reused as epilogue staging

    float* stage = reinterpret_cast<float*>(mma_smem) + warp * 16 * MLDS;  // 16 x 36 floats per warp
    const bool vec_c = (N & 7) == 0;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {  // accumulator layout: c0,c1 -> (row g, cols t2,t2+1); c2,c3 -> (row g+8, same cols)
        *reinterpret_cast<float2*>(stage + g * MLDS + j * 8 + t2) = make_float2(acc[i][j][0], acc[i][j][1]);
        *reinterpret_cast<float2*>(stage + (g + 8) * MLDS + j * 8 + t2) = make_float2(acc[i][j][2], acc[i][j][3]);
      }
      __syncwarp();
      const int r0 = bm0 + wr * 64 + i * 16, c0 = bn0 + wc * 32;
      if (vec_c) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const int e = lane + t * 32, r = e >> 2, cv = (e & 3) * 8;
          if (r0 + r < M && c0 + cv < N) {  // N % 8 == 0: the 8 columns are all in range
            const float4 lo = *reinterpret_cast<const float4*>(stage + r * MLDS + cv);
            const float4 hi = *reinterpret_cast<const float4*>(stage + r * MLDS + cv + 4);
            const float o[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            kf::st_global16(c + (size_t)(r0 + r) * N + c0 + cv, kf::pack16<T>(o));
          }
        }
      } else {
#pragma unroll
        for (int e = lane; e < 16 * 32; e += 32) {
          const int r = e >> 5, cc = e & 31;
          if (r0 + r < M && c0 + cc < N) c[(size_t)(r0 + r) * N + c0 + cc] = kf::from_float<T>(stage[r * MLDS + cc]);
        }
      }
      __syncwarp();  // stage is reused by the next m16 block
    }
  }
}

template <typename T, bool VA, bool VB, int STAGES>
void launch_mma_k(const kf::GemmArgs& g, cudaStream_t stream) {
  constexpr size_t kSmem = (size_t)STAGES * MSTAGE_BYTES;
  static bool configured[64] = {};  // one-time (per device) attribute setup
  const int dev = at::cuda::current_device();
  if (!configured[dev & 63]) {
    auto k = matmul_mma_pipe_kernel<T, VA, VB, STAGES>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmem));
    // Two 48 KB blocks need almost the whole 100 KB unified L1 / shared array: ask for the maximum shared carve-out.
    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    configured[dev & 63] = true;
  }
  dim3 grid(kf::ceil_div(g.N, MBN), kf::ceil_div(g.M, MBM), g.batch);
  matmul_mma_pipe_kernel<T, VA, VB, STAGES><<<grid, MTHREADS, kSmem, stream>>>(
      kf::ptr<T>(g.A), kf::ptr<T>(g.B), kf::ptr<T>(g.C), g.M, g.N, g.K);
}

constexpr int kMmaDefaultStages = 3;

template <typename T>
void launch_mma(const kf::GemmArgs& g, bool va, bool vb, int stages, cudaStream_t stream) {
  if (stages == 0) stages = kMmaDefaultStages;
  if (stages == 3) {
    if (va && vb) launch_mma_k<T, true, true, 3>(g, stream);
    else if (va) launch_mma_k<T, true, false, 3>(g, stream);
    else if (vb) launch_mma_k<T, false, true, 3>(g, stream);
    else launch_mma_k<T, false, false, 3>(g, stream);
    return;
  }
  TORCH_CHECK((stages == 2 || stages == 4) && va && vb,
              "matmul_mma_pipe: stages must be 0 (default), 3, or 2/4 with K % 8 == 0, N % 8 == 0 and aligned inputs");
  if (stages == 2) launch_mma_k<T, true, true, 2>(g, stream);
  else launch_mma_k<T, true, true, 4>(g, stream);
}

template <typename T>
void occ_mma(kf::OccList& out, const char* tn) {
  auto add = [&](const char* what, const void* f, int stages) {
    out.push_back({"matmul:mma_pipe", std::string(tn) + " " + what, f, MTHREADS, (size_t)stages * MSTAGE_BYTES});
  };
  add("3-stage aligned", (const void*)matmul_mma_pipe_kernel<T, true, true, 3>, 3);
  add("3-stage A scalar", (const void*)matmul_mma_pipe_kernel<T, false, true, 3>, 3);
  add("3-stage B scalar", (const void*)matmul_mma_pipe_kernel<T, true, false, 3>, 3);
  add("3-stage A,B scalar", (const void*)matmul_mma_pipe_kernel<T, false, false, 3>, 3);
  add("2-stage aligned (tuning)", (const void*)matmul_mma_pipe_kernel<T, true, true, 2>, 2);
  add("4-stage aligned (tuning)", (const void*)matmul_mma_pipe_kernel<T, true, true, 4>, 4);
}

}  // namespace

namespace kf {
void occupancy_matmul_mma(OccList& out) {
  occ_mma<__half>(out, "fp16");
  occ_mma<__nv_bfloat16>(out, "bf16");
}
}  // namespace kf

at::Tensor matmul_mma_pipe(const at::Tensor& a, const at::Tensor& b, int64_t stages) {
  TORCH_CHECK(a.scalar_type() == at::kHalf || a.scalar_type() == at::kBFloat16,
              "matmul_mma_pipe: only fp16 and bf16 inputs are supported (got ", a.scalar_type(), ")");
  const c10::cuda::OptionalCUDAGuard guard(a.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major >= 8, "matmul_mma_pipe requires compute capability >= 8.0 (cp.async, bf16 mma)");
  auto g = kf::matmul_prepare(a, b);
  if (kf::matmul_degenerate(g)) return g.C.view(kf::matmul_out_shape(a, b));
  const bool va = g.K % 8 == 0 && kf::aligned16(g.A.data_ptr());
  const bool vb = g.N % 8 == 0 && kf::aligned16(g.B.data_ptr());
  auto stream = at::cuda::getCurrentCUDAStream();
  if (a.scalar_type() == at::kHalf)
    launch_mma<__half>(g, va, vb, (int)stages, stream);
  else
    launch_mma<__nv_bfloat16>(g, va, vb, (int)stages, stream);
  KF_LAUNCH_CHECK();
  return g.C.view(kf::matmul_out_shape(a, b));
}
