// Tiled forward attention with online softmax, on CUDA cores (forward only; q,k,v are (B,H,N,D), equal N).
//
// The algorithm follows the online-softmax tiling of Dao et al. 2022 (FlashAttention), in much narrower
// scope: forward only, no backward, no Tensor Cores in this variant, single fixed tiling, three head
// dims. It is NOT a reimplementation of FlashAttention. The N x N score matrix is never materialized.
//
// Work decomposition
//   grid  = (ceil(N / BLOCK_M), B*H); each block owns BLOCK_M = 64 query rows of one (b, h).
//   block = 256 threads = 64 "row groups" of G = 4 lanes (a group = 4 consecutive lanes of a warp).
//   A group owns one query row. D is split into D/4 float4 chunks, interleaved over the group:
//   lane g of the group owns chunks {g, g+4, g+8, ...}. Thus one LDS.128 of a K/V row by the 4 lanes of a
//   group reads 64 contiguous bytes (conflict-free), and all groups of a warp read the same address
//   (broadcast). Per thread registers: q chunk (D/4/G float4), O accumulator (same), scores s[BLOCK_N].
//   A partial dot product over the lane's chunks is completed with 2 xor-shuffles (lanes g^1, g^2).
//
// Loop over key/value tiles of BLOCK_N rows (K and V tiles staged in shared memory as fp32, loaded
// cooperatively with 128/64-bit global loads):
//   s_j  = scale * <q, k_j>  (masked to -inf for padded keys and, if causal, keys j > i)
//   m'   = max(m, max_j s_j);  alpha = exp(m - m');  p_j = exp(s_j - m')
//   l    = l * alpha + sum_j p_j;   acc = acc * alpha + sum_j p_j * v_j      (rescale only once per tile)
// and finally O = acc / l. Statistics m, l and acc are fp32 regardless of the input dtype.
// Causal: KV tiles entirely past the block's last query row are never visited (kv_end = min(N, m0+BM)).
// The first tile always contains key 0, which is valid for every query row, so m is finite after the
// first tile; the m == -inf guards below only protect fully-masked tiles against inf - inf.
//
// Shared memory: 2 * BLOCK_N * D floats = 32 KB (D=128: BLOCK_N=32; D=32/64: BLOCK_N=64 -> 16/32 KB).
#include "../common/common.cuh"
#include "../occupancy.h"

namespace {

constexpr int BM = 64, G = 4, NTHREADS = BM * G;

template <int D>
struct Cfg {
  static constexpr int BN = D >= 128 ? 32 : 64;
  static constexpr int CPT = D / 4 / G;  // float4 chunks per lane
};

template <typename T, int D>
__global__ void __launch_bounds__(NTHREADS)
    attention_fwd_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                         T* __restrict__ o, int N, float scale, bool causal) {
  constexpr int BN = Cfg<D>::BN, CPT = Cfg<D>::CPT, NCH = D / 4;
  __shared__ __align__(16) float Ks[BN * D];
  __shared__ __align__(16) float Vs[BN * D];

  const int tid = threadIdx.x;
  const int row = tid >> 2, g = tid & 3;  // row group, lane within group
  const int64_t bh = blockIdx.y;
  const int m0 = blockIdx.x * BM;
  const int qi = m0 + row;
  const size_t base = (size_t)bh * N * D;
  q += base, k += base, v += base, o += base;

  float4 qreg[CPT], acc[CPT];
#pragma unroll
  for (int c = 0; c < CPT; ++c) {
    qreg[c] = qi < N ? kf::load4<T>(q + (size_t)qi * D + (c * G + g) * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    acc[c] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float m = -INFINITY, l = 0.f;

  const int kv_end = causal ? min(N, m0 + BM) : N;
  for (int k0 = 0; k0 < kv_end; k0 += BN) {
    __syncthreads();  // everyone is done reading the previous tile
    for (int i = tid; i < BN * NCH; i += NTHREADS) {
      const int j = i / NCH, c = i % NCH, kj = k0 + j;
      float4 kk = make_float4(0.f, 0.f, 0.f, 0.f), vv = kk;
      if (kj < N) {
        kk = kf::load4<T>(k + (size_t)kj * D + c * 4);
        vv = kf::load4<T>(v + (size_t)kj * D + c * 4);
      }
      *reinterpret_cast<float4*>(&Ks[j * D + c * 4]) = kk;
      *reinterpret_cast<float4*>(&Vs[j * D + c * 4]) = vv;
    }
    __syncthreads();

    // scores for this tile (identical in the 4 lanes of a group after the shuffles)
    float s[BN];
    float mt = -INFINITY;
#pragma unroll
    for (int j = 0; j < BN; ++j) {
      float p = 0.f;
#pragma unroll
      for (int c = 0; c < CPT; ++c) {
        const float4 kk = *reinterpret_cast<const float4*>(&Ks[j * D + (c * G + g) * 4]);
        p += qreg[c].x * kk.x + qreg[c].y * kk.y + qreg[c].z * kk.z + qreg[c].w * kk.w;
      }
      p += __shfl_xor_sync(0xffffffffu, p, 1);
      p += __shfl_xor_sync(0xffffffffu, p, 2);
      const int kj = k0 + j;
      s[j] = (kj >= N || (causal && kj > qi)) ? -INFINITY : p * scale;
      mt = fmaxf(mt, s[j]);
    }

    // online softmax update
    const float m_new = fmaxf(m, mt);
    const float m_safe = (m_new == -INFINITY) ? 0.f : m_new;
    const float alpha = (m == -INFINITY) ? 0.f : expf(m - m_safe);
    float ls = 0.f;
#pragma unroll
    for (int j = 0; j < BN; ++j) {
      s[j] = expf(s[j] - m_safe);
      ls += s[j];
    }
    l = l * alpha + ls;
    m = m_new;
#pragma unroll
    for (int c = 0; c < CPT; ++c) {
      acc[c].x *= alpha, acc[c].y *= alpha, acc[c].z *= alpha, acc[c].w *= alpha;
    }

    // acc += P V
#pragma unroll
    for (int j = 0; j < BN; ++j) {
#pragma unroll
      for (int c = 0; c < CPT; ++c) {
        const float4 vv = *reinterpret_cast<const float4*>(&Vs[j * D + (c * G + g) * 4]);
        acc[c].x += s[j] * vv.x, acc[c].y += s[j] * vv.y, acc[c].z += s[j] * vv.z, acc[c].w += s[j] * vv.w;
      }
    }
  }

  if (qi < N) {
#pragma unroll
    for (int c = 0; c < CPT; ++c)
      kf::store4<T>(o + (size_t)qi * D + (c * G + g) * 4,
                    make_float4(acc[c].x / l, acc[c].y / l, acc[c].z / l, acc[c].w / l));
  }
}

template <typename T, int D>
void launch_attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, at::Tensor& o, int N,
                      int64_t bh, float scale, bool causal, cudaStream_t stream) {
  dim3 grid(kf::ceil_div(N, BM), (unsigned)bh);
  attention_fwd_kernel<T, D><<<grid, NTHREADS, 0, stream>>>(kf::ptr<T>(q), kf::ptr<T>(k), kf::ptr<T>(v),
                                                           kf::ptr<T>(o), N, scale, causal);
}

}  // namespace

at::Tensor attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal, double scale) {
  KF_CHECK_INPUT(q);
  KF_CHECK_INPUT(k);
  KF_CHECK_INPUT(v);
  TORCH_CHECK(q.dim() == 4, "attention: expected (B,H,N,D) tensors");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes(), "attention: q, k, v must have equal shapes");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type(), "attention: dtype mismatch");
  TORCH_CHECK(k.get_device() == q.get_device() && v.get_device() == q.get_device(), "attention: device mismatch");
  const int64_t B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(3);
  TORCH_CHECK(D == 32 || D == 64 || D == 128, "attention: head dim must be 32, 64 or 128 (got ", D, ")");
  TORCH_CHECK(B > 0 && H > 0 && N > 0, "attention: empty tensors are not supported");
  TORCH_CHECK(B * H <= 65535, "attention: B*H > 65535 exceeds gridDim.y");
  TORCH_CHECK(N <= INT_MAX / 2, "attention: N too large");
  TORCH_CHECK(kf::aligned16(q.data_ptr()) && kf::aligned16(k.data_ptr()) && kf::aligned16(v.data_ptr()),
              "attention: q, k, v must be 16-byte aligned");
  const c10::cuda::OptionalCUDAGuard guard(q.device());
  auto o = at::empty_like(q);
  auto stream = at::cuda::getCurrentCUDAStream();
  const float sc = (float)scale;
  KF_DISPATCH_FLOAT(q.scalar_type(), "attention", [&] {
    if (D == 32)
      launch_attention<scalar_t, 32>(q, k, v, o, (int)N, B * H, sc, causal, stream);
    else if (D == 64)
      launch_attention<scalar_t, 64>(q, k, v, o, (int)N, B * H, sc, causal, stream);
    else
      launch_attention<scalar_t, 128>(q, k, v, o, (int)N, B * H, sc, causal, stream);
  });
  KF_LAUNCH_CHECK();
  return o;
}

namespace kf {
void occupancy_attention(OccList& out) {
#define KF_OCC_ATT(T, TN)                                                                                    out.push_back({"attention:tiled", TN " D=32", (const void*)attention_fwd_kernel<T, 32>, NTHREADS, 0});     out.push_back({"attention:tiled", TN " D=64", (const void*)attention_fwd_kernel<T, 64>, NTHREADS, 0});     out.push_back({"attention:tiled", TN " D=128", (const void*)attention_fwd_kernel<T, 128>, NTHREADS, 0});
  KF_OCC_ATT(float, "fp32")
  KF_OCC_ATT(__half, "fp16")
  KF_OCC_ATT(__nv_bfloat16, "bf16")
#undef KF_OCC_ATT
}
}  // namespace kf
