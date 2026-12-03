// Tensor Core attention forward (variant="wmma"): QK^T and PV on nvcuda::wmma 16x16x16 fragments, fp16/bf16
// inputs, fp32 accumulation and fp32 online-softmax statistics. Same online-softmax tiling idea as
// attention.cu (Dao et al. 2022, narrow scope: forward only, three head dims, fixed tiling); NOT FlashAttention.
//
// Block = 128 threads = 4 warps, BLOCK_M = 64 query rows: warp w owns query rows [16w, 16w+16) of the block.
// Per KV tile of BLOCK_N keys (64; 32 for D=128 to fit shared memory):
//   1. S = Q K^T : 16 x BLOCK_N fp32 accumulators per warp (Q and K tiles staged in smem as T; K is read
//      as a col_major B operand, i.e. K^T for free). S is written to a per-warp fp32 smem tile.
//   2. online softmax on that tile: lane = (row = lane/2, half = lane%2); each lane scans half of the row,
//      the pair combines via one xor-shuffle; running m, l live in registers; P = exp(S*scale - m) is
//      written as T (rounded) to a per-warp smem tile; l accumulates the *rounded* P so that the weights
//      used by P V sum exactly to l.
//   3. PV: per 16-column slice of D one accumulator fragment: sum over the BLOCK_N/16 key slices of
//      mma(P slice, V slice); the slice is stored to a per-warp fp32 smem scratch tile.
//   4. each lane updates its half row of the running output: o = o * exp(m_old - m_new) + PV.
// Final: O = o / l. Causal: KV tiles past the block's last query row are skipped; masked scores = -inf.
// Dynamic shared memory (opt-in above 48 KB): Q, K, V tiles ([rows][D+8], +8 halves padding) + per-warp
// scratch (fp32 [16][D+4], also used as the S tile) + per-warp P tile ([16][BLOCK_N+8]).
#include <mma.h>

#include <type_traits>

#include "../common/common.cuh"
#include "../occupancy.h"

using namespace nvcuda;

namespace {

constexpr int BM = 64, NWARPS = 4, NTHREADS = NWARPS * 32;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
constexpr bool kNoBf16Arch = true;
#else
constexpr bool kNoBf16Arch = false;
#endif

template <int D>
struct WCfg {
  static constexpr int BN = D >= 128 ? 32 : 64;
  static constexpr int LDT = D + 8;                           // Q/K/V smem leading dim (elements of T)
  static constexpr int LDP = BN + 8;                          // P tile leading dim (elements of T)
  static constexpr int LDS = BN + 4;                          // S tile leading dim (floats)
  static constexpr int LDO = D + 4;                           // PV scratch leading dim (floats)
  static constexpr int SCR = (16 * LDS > 16 * LDO) ? 16 * LDS : 16 * LDO;  // per-warp scratch floats
};

template <typename T, int D>
constexpr size_t wmma_smem_bytes() {
  using C = WCfg<D>;
  return (size_t)(BM + 2 * C::BN) * C::LDT * sizeof(T) + (size_t)NWARPS * C::SCR * sizeof(float) +
         (size_t)NWARPS * 16 * C::LDP * sizeof(T);
}

// Copy ROWS x D elements (row-major, leading dim D) starting at row0 into smem (leading dim LDT),
// zero-filling rows >= nrows. 16-byte vector accesses (D*sizeof(T) is a multiple of 16).
template <typename T, int D, int ROWS>
__device__ __forceinline__ void load_rows(T* smem, const T* g, int row0, int nrows) {
  constexpr int CV = D / 8;  // uint4 chunks per row
  for (int i = threadIdx.x; i < ROWS * CV; i += NTHREADS) {
    const int r = i / CV, c = (i % CV) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (row0 + r < nrows) v = *reinterpret_cast<const uint4*>(g + (size_t)(row0 + r) * D + c);
    *reinterpret_cast<uint4*>(smem + r * WCfg<D>::LDT + c) = v;
  }
}

template <typename T, int D>
__global__ void __launch_bounds__(NTHREADS)
    attention_wmma_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                          T* __restrict__ o, int N, float scale, bool causal) {
  if constexpr (kNoBf16Arch && std::is_same<T, __nv_bfloat16>::value) {
    __trap();
  } else {
    using C = WCfg<D>;
    constexpr int BN = C::BN, LDT = C::LDT, LDP = C::LDP, LDS = C::LDS, LDO = C::LDO;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    T* Qs = reinterpret_cast<T*>(smem_raw);
    T* Ks = Qs + BM * LDT;
    T* Vs = Ks + BN * LDT;
    float* scr_all = reinterpret_cast<float*>(Vs + BN * LDT);
    T* Ps_all = reinterpret_cast<T*>(scr_all + NWARPS * C::SCR);

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = lane >> 1, half = lane & 1;
    float* scr = scr_all + warp * C::SCR;
    T* Ps = Ps_all + warp * 16 * LDP;
    const int64_t bh = blockIdx.y;
    const int m0 = blockIdx.x * BM;
    const int qi = m0 + warp * 16 + row;  // this lane's query row
    const size_t base = (size_t)bh * N * D;
    q += base, k += base, v += base, o += base;

    load_rows<T, D, BM>(Qs, q, m0, N);

    constexpr int DH = D / 2;
    float orun[DH];
#pragma unroll
    for (int j = 0; j < DH; ++j) orun[j] = 0.f;
    float m = -INFINITY, l = 0.f;

    const int kv_end = causal ? min(N, m0 + BM) : N;
    for (int k0 = 0; k0 < kv_end; k0 += BN) {
      __syncthreads();  // previous tile fully consumed
      load_rows<T, D, BN>(Ks, k, k0, N);
      load_rows<T, D, BN>(Vs, v, k0, N);
      __syncthreads();

      // ---- 1. S = Q K^T
      {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc[BN / 16];
#pragma unroll
        for (int nt = 0; nt < BN / 16; ++nt) wmma::fill_fragment(sacc[nt], 0.f);
#pragma unroll
        for (int kt = 0; kt < D / 16; ++kt) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> fa;
          wmma::load_matrix_sync(fa, Qs + (warp * 16) * LDT + kt * 16, LDT);
#pragma unroll
          for (int nt = 0; nt < BN / 16; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> fb;  // B(d, key) = K[key][d]
            wmma::load_matrix_sync(fb, Ks + (nt * 16) * LDT + kt * 16, LDT);
            wmma::mma_sync(sacc[nt], fa, fb, sacc[nt]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < BN / 16; ++nt) wmma::store_matrix_sync(scr + nt * 16, sacc[nt], LDS, wmma::mem_row_major);
      }
      __syncwarp();

      // ---- 2. online softmax on the 16 x BN tile (lane handles columns c = 2j + half of its row)
      float sv[BN / 2];
      float mt = -INFINITY;
#pragma unroll
      for (int j = 0; j < BN / 2; ++j) {
        const int c = 2 * j + half, kj = k0 + c;
        const float s = (kj >= N || (causal && kj > qi)) ? -INFINITY : scr[row * LDS + c] * scale;
        sv[j] = s;
        mt = fmaxf(mt, s);
      }
      mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
      const float m_new = fmaxf(m, mt);
      const float m_safe = (m_new == -INFINITY) ? 0.f : m_new;
      const float alpha = (m == -INFINITY) ? 0.f : expf(m - m_safe);
      float ls = 0.f;
#pragma unroll
      for (int j = 0; j < BN / 2; ++j) {
        const T pr = kf::from_float<T>(expf(sv[j] - m_safe));
        ls += kf::to_float(pr);
        Ps[row * LDP + 2 * j + half] = pr;
      }
      ls += __shfl_xor_sync(0xffffffffu, ls, 1);
      l = l * alpha + ls;
      m = m_new;
      __syncwarp();  // P tile complete; S/scratch no longer needed

      // ---- 3./4. O += P V, one 16-column slice of D at a time
      wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> fp[BN / 16];
#pragma unroll
      for (int kt = 0; kt < BN / 16; ++kt) wmma::load_matrix_sync(fp[kt], Ps + kt * 16, LDP);
#pragma unroll
      for (int dt = 0; dt < D / 16; ++dt) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc;
        wmma::fill_fragment(oacc, 0.f);
#pragma unroll
        for (int kt = 0; kt < BN / 16; ++kt) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::row_major> fb;  // B(key, d) = V[key][d]
          wmma::load_matrix_sync(fb, Vs + (kt * 16) * LDT + dt * 16, LDT);
          wmma::mma_sync(oacc, fp[kt], fb, oacc);
        }
        wmma::store_matrix_sync(scr + dt * 16, oacc, LDO, wmma::mem_row_major);
      }
      __syncwarp();
#pragma unroll
      for (int j = 0; j < DH; ++j) orun[j] = orun[j] * alpha + scr[row * LDO + half * DH + j];
      __syncwarp();  // scratch is overwritten by the next tile's S
    }

    if (qi < N) {
      const float inv = 1.f / l;
#pragma unroll
      for (int j = 0; j < DH; j += 4)
        kf::store4<T>(o + (size_t)qi * D + half * DH + j,
                      make_float4(orun[j] * inv, orun[j + 1] * inv, orun[j + 2] * inv, orun[j + 3] * inv));
    }
  }
}

template <typename T, int D>
void launch_attention_wmma(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o, int N,
                           int64_t bh, float scale, bool causal, cudaStream_t stream) {
  constexpr size_t kSmem = wmma_smem_bytes<T, D>();
  static bool configured[64] = {};  // one-time (per device) opt-in for > 48 KB dynamic shared memory
  const int dev = at::cuda::current_device();
  if (!configured[dev & 63]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(attention_wmma_kernel<T, D>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)kSmem));
    configured[dev & 63] = true;
  }
  dim3 grid(kf::ceil_div(N, BM), (unsigned)bh);
  attention_wmma_kernel<T, D><<<grid, NTHREADS, kSmem, stream>>>(kf::ptr<T>(q), kf::ptr<T>(k), kf::ptr<T>(v),
                                                                  kf::ptr<T>(o), N, scale, causal);
}

}  // namespace

at::Tensor attention_wmma(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal, double scale) {
  KF_CHECK_INPUT(q);
  KF_CHECK_INPUT(k);
  KF_CHECK_INPUT(v);
  TORCH_CHECK(q.dim() == 4, "attention_wmma: expected (B,H,N,D) tensors");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "attention_wmma: q, k, v must have equal shapes");
  TORCH_CHECK(q.scalar_type() == at::kHalf || q.scalar_type() == at::kBFloat16,
              "attention_wmma: only fp16 and bf16 are supported (got ", q.scalar_type(), ")");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(), "attention_wmma: dtype mismatch");
  TORCH_CHECK(k.get_device() == q.get_device() && v.get_device() == q.get_device(), "attention_wmma: device mismatch");
  const int64_t B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3);
  TORCH_CHECK(D == 32 || D == 64 || D == 128, "attention_wmma: head dim must be 32, 64 or 128 (got ", D, ")");
  TORCH_CHECK(B > 0 && H > 0 && N > 0, "attention_wmma: empty tensors are not supported");
  TORCH_CHECK(B * H <= 65535, "attention_wmma: B*H > 65535 exceeds gridDim.y");
  TORCH_CHECK(N <= INT_MAX / 2, "attention_wmma: N too large");
  TORCH_CHECK(kf::aligned16(q.data_ptr()) && kf::aligned16(k.data_ptr()) && kf::aligned16(v.data_ptr()),
              "attention_wmma: q, k, v must be 16-byte aligned");
  const c10::cuda::OptionalCUDAGuard guard(q.device());
  const auto* prop = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(prop->major >= 7, "attention_wmma requires compute capability >= 7.0");
  TORCH_CHECK(q.scalar_type() != at::kBFloat16 || prop->major >= 8, "attention_wmma: bf16 requires compute capability >= 8.0");
  auto o = at::empty_like(q);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float sc = (float)scale;
  const bool half = q.scalar_type() == at::kHalf;
#define KF_WMMA_ATTN(DD)                                                                                   \
  if (D == DD) {                                                                                           \
    if (half)                                                                                              \
      launch_attention_wmma<__half, DD>(q, k, v, o, (int)N, B * H, sc, causal, stream);                    \
    else                                                                                                   \
      launch_attention_wmma<__nv_bfloat16, DD>(q, k, v, o, (int)N, B * H, sc, causal, stream);             \
  }
  KF_WMMA_ATTN(32)
  KF_WMMA_ATTN(64)
  KF_WMMA_ATTN(128)
#undef KF_WMMA_ATTN
  KF_LAUNCH_CHECK();
  return o;
}

namespace kf {
void occupancy_attention_wmma(OccList& out) {
#define KF_OCC_ATTW(T, TN, D)                                                                                out.push_back({"attention:wmma", TN " D=" #D, (const void*)attention_wmma_kernel<T, D>, NTHREADS,                        wmma_smem_bytes<T, D>()});
  KF_OCC_ATTW(__half, "fp16", 32)
  KF_OCC_ATTW(__half, "fp16", 64)
  KF_OCC_ATTW(__half, "fp16", 128)
  KF_OCC_ATTW(__nv_bfloat16, "bf16", 32)
  KF_OCC_ATTW(__nv_bfloat16, "bf16", 64)
  KF_OCC_ATTW(__nv_bfloat16, "bf16", 128)
#undef KF_OCC_ATTW
}
}  // namespace kf
