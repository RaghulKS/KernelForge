// transfers: host<->device bandwidth for pageable (malloc) vs pinned (cudaMallocHost) memory, blocking cudaMemcpy
// ("sync") vs cudaMemcpyAsync + cudaStreamSynchronize on a non-blocking stream ("async"), across sizes.
// variant = "<memory>_<direction>_<mode>", e.g. pinned_h2d_async. bytes = size (one direction, logical).
// Primary timing (median_ms, gbps) is the HOST WALL CLOCK around call + completion, i.e. what an application waits;
// pageable copies include the driver's staging memcpy, which cudaEvents on the GPU timeline would not see cleanly.
// Also reported: event_median_ms (GPU-timeline cudaEvents around the call) and call_median_ms (host time spent inside
// the copy call alone -- for pinned async this is the cost of *enqueueing*, which returns before the DMA completes).
// Flags: --reps R (max reps, small sizes)  --max-mb M (cap size, default 1024; --quick caps at 256)  --quick
#include "bench_common.cuh"

using namespace kf;

__host__ __device__ inline unsigned char pat(size_t i) { return (unsigned char)(i * 131 + 7); }

__global__ void fill_bytes(unsigned char* p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = pat(i);
}
struct CheckBytes {
  const unsigned char* d;
  __device__ bool operator()(size_t i) const { return d[i] == pat(i); }
};

static void host_fill(unsigned char* p, size_t n) {
  for (size_t i = 0; i < n; i++) p[i] = pat(i);
}
static bool host_check(const unsigned char* p, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (p[i] != pat(i)) return false;
  return true;
}

int main(int argc, char** argv) {
  Args args(argc, argv);
  init_device(args);
  bool quick = args.quick();
  int max_reps = (int)args.geti("reps", quick ? 20 : 100);
  size_t max_mb = (size_t)args.geti("max-mb", quick ? 256 : 1024);
  std::vector<size_t> sizes = {4u << 10, 16u << 10, 64u << 10, 256u << 10, 1u << 20, 4u << 20, 16u << 20, 64u << 20,
                               256u << 20, 1u << 30};
  sizes.erase(std::remove_if(sizes.begin(), sizes.end(), [&](size_t s) { return s > (max_mb << 20); }), sizes.end());
  size_t maxb = sizes.back();

  unsigned char* pageable = (unsigned char*)std::malloc(maxb);
  unsigned char* pinned = nullptr;
  unsigned char* dev = nullptr;
  if (!pageable) {
    std::fprintf(stderr, "malloc(%zu) failed\n", maxb);
    return 1;
  }
  CUDA_CHECK(cudaMallocHost((void**)&pinned, maxb));
  CUDA_CHECK(cudaMalloc((void**)&dev, maxb));
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));

  for (size_t size : sizes) {
    int reps = (int)std::max<size_t>(5, std::min<size_t>((size_t)max_reps, (quick ? (1ull << 30) : (4ull << 30)) / size));
    for (const char* memory : {"pageable", "pinned"}) {
      unsigned char* host = std::string(memory) == "pinned" ? pinned : pageable;
      for (const char* dir : {"h2d", "d2h"}) {
        bool h2d = std::string(dir) == "h2d";
        for (const char* mode : {"sync", "async"}) {
          bool async = std::string(mode) == "async";
          cudaMemcpyKind kind = h2d ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
          cudaStream_t es = async ? s : 0;
          // Initial state: h2d -> host holds the pattern, device is poisoned; d2h -> device holds the pattern,
          // host is poisoned. Verification then proves the copy actually moved the data.
          if (h2d) {
            host_fill(host, size);
            CUDA_CHECK(cudaMemset(dev, 0xFF, size));
          } else {
            fill_bytes<<<grid_for(size), 256>>>(dev, size);
            KERNEL_CHECK();
            std::memset(host, 0xFF, size);
          }
          CUDA_CHECK(cudaDeviceSynchronize());
          std::vector<double> wall, ev, call;
          for (int r = -2; r < reps; r++) {  // two warmup reps
            CUDA_CHECK(cudaEventRecord(e0, es));
            double t0 = wall_ms();
            if (async) CUDA_CHECK(cudaMemcpyAsync(h2d ? (void*)dev : (void*)host, h2d ? (void*)host : (void*)dev, size, kind, s));
            else CUDA_CHECK(cudaMemcpy(h2d ? (void*)dev : (void*)host, h2d ? (void*)host : (void*)dev, size, kind));
            double t1 = wall_ms();
            if (async) CUDA_CHECK(cudaStreamSynchronize(s));
            double t2 = wall_ms();
            CUDA_CHECK(cudaEventRecord(e1, es));
            CUDA_CHECK(cudaEventSynchronize(e1));
            float t = 0;
            CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
            if (r >= 0) {
              wall.push_back(t2 - t0);
              call.push_back(t1 - t0);
              ev.push_back(t);
            }
          }
          bool ok = h2d ? verify(size, CheckBytes{dev}) : host_check(host, size);
          Stats st = stats_of(wall);
          Json j = begin_record("transfers", std::string(memory) + "_" + dir + "_" + mode, "u8");
          j.str("memory", memory).str("direction", dir).str("mode", mode);
          j.i("n", (long long)size).i("size_bytes", (long long)size).b("ok", ok);
          j.num("event_median_ms", median_of(ev)).num("call_median_ms", median_of(call));
          j.num("event_gbps", (double)size / (median_of(ev) * 1e6));
          finish(j, st, (double)size);
        }
      }
    }
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaStreamDestroy(s));
  CUDA_CHECK(cudaFree(dev));
  CUDA_CHECK(cudaFreeHost(pinned));
  std::free(pageable);
  return 0;
}
