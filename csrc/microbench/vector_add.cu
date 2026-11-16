// vector_add: c = a + b over fp32, scalar vs float4 loads. Logical bytes = 12 * n (2 reads + 1 write).
// Flags: --n <elems> (single size)  --reps R  --warmup W  --quick  --no-flush
#include "bench_common.cuh"

using namespace kf;

__global__ void add_scalar(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
                           size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
__global__ void add_vec4(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ c,
                         size_t n4) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n4) {
    float4 x = a[i], y = b[i];
    c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
}

struct FillA { __device__ float operator()(size_t i) const { return (float)(i % 1024); } };
struct FillB { __device__ float operator()(size_t i) const { return 0.5f * (float)(i % 7); } };
// Closed-form expectation (independent of the kernel under test); all values are exactly representable.
struct CheckAdd {
  const float* c;
  __device__ bool operator()(size_t i) const { return c[i] == (float)(i % 1024) + 0.5f * (float)(i % 7); }
};

int main(int argc, char** argv) {
  Args args(argc, argv);
  init_device(args);
  bool quick = args.quick(), flush = !args.flag("no-flush");
  int reps = (int)args.geti("reps", quick ? 15 : 50), warmup = (int)args.geti("warmup", quick ? 3 : 5);
  std::vector<size_t> ns = quick ? std::vector<size_t>{1u << 20, 1u << 24, 1u << 26}
                                 : std::vector<size_t>{1u << 16, 1u << 18, 1u << 20, 1u << 22, 1u << 24, 1u << 26};
  if (args.has("n")) ns = {(size_t)args.geti("n", 1 << 24)};
  size_t maxn = *std::max_element(ns.begin(), ns.end());
  maxn = (maxn + 3) & ~(size_t)3;
  float *a, *b, *c;
  CUDA_CHECK(cudaMalloc(&a, maxn * 4));
  CUDA_CHECK(cudaMalloc(&b, maxn * 4));
  CUDA_CHECK(cudaMalloc(&c, maxn * 4));
  auto pre = [&] { if (flush) flush_l2(); };

  for (size_t n : ns) {
    n = (n + 3) & ~(size_t)3;
    fill(a, n, FillA{});
    fill(b, n, FillB{});
    for (const char* variant : {"scalar", "vec4"}) {
      bool v4 = std::string(variant) == "vec4";
      auto run = [&] {
        if (v4) add_vec4<<<grid_for(n / 4), 256>>>((const float4*)a, (const float4*)b, (float4*)c, n / 4);
        else add_scalar<<<grid_for(n), 256>>>(a, b, c, n);
        KERNEL_CHECK();
      };
      CUDA_CHECK(cudaMemset(c, 0xFF, n * 4));  // NaN pattern: an unwritten element fails verification
      run();
      bool ok = verify(n, CheckAdd{c});
      Stats st = time_gpu(run, warmup, reps, pre);
      Json j = begin_record("vector_add", variant, "f32");
      j.i("n", (long long)n).b("l2_flushed", flush).b("ok", ok);
      finish(j, st, 12.0 * (double)n);
    }
  }
  CUDA_CHECK(cudaFree(a));
  CUDA_CHECK(cudaFree(b));
  CUDA_CHECK(cudaFree(c));
  return 0;
}
