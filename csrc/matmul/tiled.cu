// Version B: shared-memory tiled GEMM.
//
// A TILE x TILE block computes a TILE x TILE tile of C (one thread per output). For every step along K,
// the block cooperatively stages one TILE x TILE tile of A and of B in shared memory, so each global
// element is read once per block instead of once per output (TILE-fold reuse), then every thread
// accumulates TILE products out of shared memory.
//
// Mapping: threadIdx.x -> column (fast axis) so global loads of A/B tiles and C stores are coalesced.
//  * As[ty][tx] <- A[row][k0 + tx]   (row of 32 consecutive floats per warp when TILE == 32)
//  * Bs[ty][tx] <- B[k0 + ty][col]
//  * inner loop: As[ty][k] is a warp-wide broadcast, Bs[k][tx] is conflict-free (consecutive banks).
// Tiles are held in fp32 (converted at load time) so fp16/bf16 inputs share the same kernel.
// Boundary tiles: out-of-range loads are zero-filled (contribute 0 to the dot product); every thread
// still reaches both __syncthreads() of each iteration, only the global load/store is predicated.
#include "../common/common.cuh"
#include "../occupancy.h"
#include "matmul.h"

namespace {

template <typename T, int TILE>
__global__ void __launch_bounds__(TILE* TILE)
    matmul_tiled_kernel(const T* __restrict__ a, const T* __restrict__ b, T* __restrict__ c, int M, int N, int K) {
  __shared__ float As[TILE][TILE + 1];  // +1: pad so column accesses never share a bank
  __shared__ float Bs[TILE][TILE + 1];
  const int bz = blockIdx.z;
  a += (size_t)bz * M * K;
  b += (size_t)bz * K * N;
  c += (size_t)bz * M * N;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;

  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    const int ak = k0 + tx, bk = k0 + ty;
    As[ty][tx] = (row < M && ak < K) ? kf::to_float(a[(size_t)row * K + ak]) : 0.f;
    Bs[ty][tx] = (bk < K && col < N) ? kf::to_float(b[(size_t)bk * N + col]) : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();  // tile is overwritten next iteration
  }
  if (row < M && col < N) c[(size_t)row * N + col] = kf::from_float<T>(acc);
}

template <int TILE>
void launch_tiled(const kf::GemmArgs& g, at::ScalarType dt, cudaStream_t stream) {
  dim3 block(TILE, TILE);
  dim3 grid(kf::ceil_div(g.N, TILE), kf::ceil_div(g.M, TILE), g.batch);
  KF_DISPATCH_FLOAT(dt, "matmul_tiled", [&] {
    matmul_tiled_kernel<scalar_t, TILE><<<grid, block, 0, stream>>>(
        kf::ptr<scalar_t>(g.A), kf::ptr<scalar_t>(g.B), kf::ptr<scalar_t>(g.C), g.M, g.N, g.K);
  });
}

}  // namespace

at::Tensor matmul_tiled(const at::Tensor& a, const at::Tensor& b, int64_t tile) {
  TORCH_CHECK(tile == 16 || tile == 32, "matmul_tiled: tile must be 16 or 32, got ", tile);
  const c10::cuda::OptionalCUDAGuard guard(a.device());
  auto g = kf::matmul_prepare(a, b);
  if (kf::matmul_degenerate(g)) return g.C.view(kf::matmul_out_shape(a, b));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (tile == 16)
    launch_tiled<16>(g, a.scalar_type(), stream);
  else
    launch_tiled<32>(g, a.scalar_type(), stream);
  KF_LAUNCH_CHECK();
  return g.C.view(kf::matmul_out_shape(a, b));
}

namespace kf {
void occupancy_matmul_tiled(OccList& out) {
  out.push_back({"matmul:tiled16", "fp32", (const void*)matmul_tiled_kernel<float, 16>, 16 * 16, 0});
  out.push_back({"matmul:tiled16", "fp16", (const void*)matmul_tiled_kernel<__half, 16>, 16 * 16, 0});
  out.push_back({"matmul:tiled16", "bf16", (const void*)matmul_tiled_kernel<__nv_bfloat16, 16>, 16 * 16, 0});
  out.push_back({"matmul:tiled", "fp32", (const void*)matmul_tiled_kernel<float, 32>, 32 * 32, 0});
  out.push_back({"matmul:tiled", "fp16", (const void*)matmul_tiled_kernel<__half, 32>, 32 * 32, 0});
  out.push_back({"matmul:tiled", "bf16", (const void*)matmul_tiled_kernel<__nv_bfloat16, 32>, 32 * 32, 0});
}
}  // namespace kf
