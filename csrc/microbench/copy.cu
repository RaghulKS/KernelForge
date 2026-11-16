// copy: contiguous device-to-device copy via a kernel (scalar / float4) and via cudaMemcpyAsync D2D.
// Logical bytes = 2 * size (read + write). Sizes >= 4x L2 are DRAM-bound (see bytes_over_4x_l2).
// Flags: --mb <size in MiB> (single size)  --reps R  --warmup W  --quick  --no-flush
#include "bench_common.cuh"

using namespace kf;

__global__ void copy_scalar(const float* __restrict__ src, float* __restrict__ dst, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) dst[i] = src[i];
}
__global__ void copy_vec4(const float4* __restrict__ src, float4* __restrict__ dst, size_t n4) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n4) dst[i] = src[i];
}

struct Pattern { __device__ float operator()(size_t i) const { return (float)(i % 1021); } };
struct CheckEq {
  const float* d;
  __device__ bool operator()(size_t i) const { return d[i] == (float)(i % 1021); }
};

int main(int argc, char** argv) {
  Args args(argc, argv);
  init_device(args);
  bool quick = args.quick(), flush = !args.flag("no-flush");
  int reps = (int)args.geti("reps", quick ? 15 : 50), warmup = (int)args.geti("warmup", quick ? 3 : 5);
  std::vector<size_t> mbs = quick ? std::vector<size_t>{16, 256, 512} : std::vector<size_t>{1, 4, 16, 64, 256, 512};
  if (args.has("mb")) mbs = {(size_t)args.geti("mb", 256)};
  size_t maxb = *std::max_element(mbs.begin(), mbs.end()) << 20;
  float *src, *dst;
  CUDA_CHECK(cudaMalloc(&src, maxb));
  CUDA_CHECK(cudaMalloc(&dst, maxb));
  auto pre = [&] { if (flush) flush_l2(); };

  for (size_t mb : mbs) {
    size_t bytes = mb << 20, n = bytes / 4;
    fill(src, n, Pattern{});
    for (const char* variant : {"kernel_f32", "kernel_f4", "memcpy_d2d"}) {
      std::string v = variant;
      auto run = [&] {
        if (v == "kernel_f32") copy_scalar<<<grid_for(n), 256>>>(src, dst, n);
        else if (v == "kernel_f4") copy_vec4<<<grid_for(n / 4), 256>>>((const float4*)src, (float4*)dst, n / 4);
        else CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0));
        KERNEL_CHECK();
      };
      CUDA_CHECK(cudaMemset(dst, 0xFF, bytes));
      run();
      bool ok = verify(n, CheckEq{dst});
      Stats st = time_gpu(run, warmup, reps, pre);
      Json j = begin_record("copy", variant, "f32");
      j.i("n", (long long)n).i("size_bytes", (long long)bytes).b("l2_flushed", flush).b("ok", ok);
      finish(j, st, 2.0 * (double)bytes);
    }
  }
  CUDA_CHECK(cudaFree(src));
  CUDA_CHECK(cudaFree(dst));
  return 0;
}
