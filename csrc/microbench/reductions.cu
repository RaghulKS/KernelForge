// reductions: sum of n fp32 values with three strategies. Logical bytes = 4 * n (the input read; the 4 B result is
// negligible).
//   naive_atomic  one atomicAdd(out, x[i]) per element, all on a single address (worst case: serialised in L2)
//   smem_tree     per-thread float4 grid-stride partial -> shared-memory tree (log2(BS) __syncthreads) -> 1 atomic/block
//   warp_shuffle  same float4 grid-stride partial -> __shfl_down_sync within warps -> one smem slot per warp -> 1 atomic/block
// smem_tree and warp_shuffle share the identical load loop so they differ only in the reduction tail.
// Input is 1.0f for a hashed 1/8 of the elements and 0.0f otherwise: every partial sum is an integer < 2^24, so fp32
// addition is exact in any order and the GPU result must equal the CPU integer count exactly (ok = exact match).
// Flags: --n <elems, multiple of 4>  --reps R  --warmup W  --quick  --no-flush  --naive-reps R (default 5)
#include "bench_common.cuh"

using namespace kf;

constexpr int BS = 256;

__host__ __device__ inline bool is_one(size_t i) { return (uint32_t)(i * 2654435761u) >> 29 == 0; }  // ~1/8 density

struct FillInput { __device__ float operator()(size_t i) const { return is_one(i) ? 1.0f : 0.0f; } };

__global__ void reduce_naive_atomic(const float* __restrict__ x, size_t n, float* out) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, x[i]);
}

__device__ inline float thread_partial(const float4* __restrict__ x4, size_t n4) {
  float v = 0.f;
  for (size_t i = blockIdx.x * (size_t)BS + threadIdx.x; i < n4; i += (size_t)gridDim.x * BS) {
    float4 t = x4[i];
    v += (t.x + t.y) + (t.z + t.w);
  }
  return v;
}

__global__ void reduce_smem_tree(const float4* __restrict__ x4, size_t n4, float* out) {
  __shared__ float s[BS];
  s[threadIdx.x] = thread_partial(x4, n4);
  __syncthreads();
  for (int stride = BS / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, s[0]);
}

__global__ void reduce_warp_shuffle(const float4* __restrict__ x4, size_t n4, float* out) {
  __shared__ float s[BS / 32];
  float v = thread_partial(x4, n4);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < BS / 32 ? s[threadIdx.x] : 0.f;
#pragma unroll
    for (int o = BS / 64; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) atomicAdd(out, v);
  }
}

int main(int argc, char** argv) {
  Args args(argc, argv);
  init_device(args);
  bool quick = args.quick(), flush = !args.flag("no-flush");
  int reps = (int)args.geti("reps", quick ? 15 : 40), warmup = (int)args.geti("warmup", quick ? 3 : 5);
  int naive_reps = (int)args.geti("naive-reps", 5);
  size_t n = (size_t)args.geti("n", quick ? (1 << 25) : (1 << 26));
  n &= ~(size_t)3;
  float *x, *out;
  CUDA_CHECK(cudaMalloc(&x, n * 4));
  CUDA_CHECK(cudaMalloc(&out, sizeof(float)));
  fill(x, n, FillInput{});
  CUDA_CHECK(cudaDeviceSynchronize());

  long long expect = 0;  // CPU reference: exact integer count of the ones
  for (size_t i = 0; i < n; i++) expect += is_one(i);
  int blocks = sm_count() * 8;

  auto pre = [&] {
    if (flush) flush_l2();
    CUDA_CHECK(cudaMemsetAsync(out, 0, sizeof(float), 0));
  };
  for (const char* variant : {"naive_atomic", "smem_tree", "warp_shuffle"}) {
    std::string v = variant;
    auto run = [&] {
      if (v == "naive_atomic") reduce_naive_atomic<<<grid_for(n, BS), BS>>>(x, n, out);
      else if (v == "smem_tree") reduce_smem_tree<<<blocks, BS>>>((const float4*)x, n / 4, out);
      else reduce_warp_shuffle<<<blocks, BS>>>((const float4*)x, n / 4, out);
      KERNEL_CHECK();
    };
    pre();
    run();
    float got = 0;
    CUDA_CHECK(cudaMemcpy(&got, out, sizeof got, cudaMemcpyDeviceToHost));
    bool ok = (long long)got == expect && (float)expect == got;
    if (!ok) std::fprintf(stderr, "[verify] %s: got %.1f expected %lld\n", variant, got, expect);
    Stats st = time_gpu(run, v == "naive_atomic" ? 1 : warmup, v == "naive_atomic" ? naive_reps : reps, pre);
    Json j = begin_record("reductions", variant, "f32");
    j.i("n", (long long)n).i("block_size", BS).i("grid", v == "naive_atomic" ? (long long)grid_for(n, BS) : blocks);
    j.num("result", got).num("expected", (double)expect).b("l2_flushed", flush).b("ok", ok);
    finish(j, st, 4.0 * (double)n);
  }
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(out));
  return 0;
}
