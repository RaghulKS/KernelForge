// strided: thread i touches element i*stride (stride 1..32 floats) on the read side ("read_strided":
// out[i] = in[i*stride]) or the write side ("write_strided": out[i*stride] = in[i]); the other side is contiguous.
// Logical bytes = 8 * n (4 B read + 4 B written per element, independent of stride), so effective gbps drops as the
// stride grows. "est_sector_bytes" is an analytical model of 32 B-sector traffic (a warp touches min(32, 4*stride)
// sectors on the strided side; no L2 reuse assumed) and "est_sector_gbps" divides it by the median -- an estimate of
// DRAM-side throughput, NOT a counter measurement.
// Default n = 2^26 (logical bytes 512 MiB > 4x L2); halved automatically if two n*32-float arrays do not fit.
// Flags: --n <elems>  --reps R  --warmup W  --quick  --no-flush  --max-stride S (default 32)
#include "bench_common.cuh"

using namespace kf;

__global__ void read_strided(const float* __restrict__ in, float* __restrict__ out, size_t n, size_t stride) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i * stride];
}
__global__ void write_strided(const float* __restrict__ in, float* __restrict__ out, size_t n, size_t stride) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i * stride] = in[i];
}

struct Pattern { __device__ float operator()(size_t i) const { return (float)(i % 1021); } };
struct CheckRead {
  const float* out;
  size_t stride;
  __device__ bool operator()(size_t i) const { return out[i] == (float)((i * stride) % 1021); }
};
struct CheckWrite {
  const float* out;
  size_t stride;
  __device__ bool operator()(size_t i) const { return out[i * stride] == (float)(i % 1021); }
};

int main(int argc, char** argv) {
  Args args(argc, argv);
  init_device(args);
  bool quick = args.quick(), flush = !args.flag("no-flush");
  int reps = (int)args.geti("reps", quick ? 5 : 30), warmup = (int)args.geti("warmup", quick ? 2 : 3);
  int max_stride = (int)args.geti("max-stride", 32);
  size_t n = (size_t)args.geti("n", 1 << 26);
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  // Two arrays of n*max_stride floats must fit; halve n otherwise (the emitted "n" is the actual size used).
  while (n > (1u << 20) && 2.0 * (double)n * max_stride * 4 > 0.8 * (double)free_b) n >>= 1;
  float *A, *B;
  CUDA_CHECK(cudaMalloc(&A, n * max_stride * 4));
  CUDA_CHECK(cudaMalloc(&B, n * max_stride * 4));
  fill(A, n * max_stride, Pattern{});  // A[j] = j % 1021 everywhere; the contiguous input of write_strided is A[0..n)
  auto pre = [&] { if (flush) flush_l2(); };

  for (const char* variant : {"read_strided", "write_strided"}) {
    bool rd = std::string(variant) == "read_strided";
    for (int s = 1; s <= max_stride; s++) {
      auto run = [&] {
        if (rd) read_strided<<<grid_for(n), 256>>>(A, B, n, (size_t)s);
        else write_strided<<<grid_for(n), 256>>>(A, B, n, (size_t)s);
        KERNEL_CHECK();
      };
      CUDA_CHECK(cudaMemset(B, 0xFF, n * (rd ? 1 : s) * 4));
      run();
      bool ok = rd ? verify(n, CheckRead{B, (size_t)s}) : verify(n, CheckWrite{B, (size_t)s});
      Stats st = time_gpu(run, warmup, reps, pre);
      double est = (double)n / 32.0 * std::min(32, 4 * s) * 32.0 + 4.0 * (double)n;
      Json j = begin_record("strided", variant, "f32");
      j.i("n", (long long)n).i("stride", s).i("stride_bytes", 4 * s).b("l2_flushed", flush).b("ok", ok);
      j.num("est_sector_bytes", est).num("est_sector_gbps", est / (st.median * 1e6));
      finish(j, st, 8.0 * (double)n);
    }
  }
  CUDA_CHECK(cudaFree(A));
  CUDA_CHECK(cudaFree(B));
  return 0;
}
