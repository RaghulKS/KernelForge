// launch_overhead: cost of launching an empty kernel <<<1, 32>>>, measured with the host wall clock.
//   sync_per_launch  N x (launch; cudaStreamSynchronize)            -> launch + completion round trip per kernel
//   back_to_back     N launches, one cudaStreamSynchronize at the end -> host-side enqueue throughput
//   graph_launch     one cudaGraphLaunch of a pre-captured graph with N kernel nodes (capture/instantiate reported
//                    separately as capture_ms / instantiate_ms, not part of the per-launch figure)
// One "rep" = one batch of N launches. median_ms etc. are per batch; us_per_launch_{median,min,p95} are per launch.
// No bytes/gbps for this bench. Flags: --reps R  --warmup W  --quick  --max-n N (default 1000)
#include "bench_common.cuh"

using namespace kf;

__global__ void empty_kernel() {}

int main(int argc, char** argv) {
  Args args(argc, argv);
  init_device(args);
  bool quick = args.quick();
  int reps = (int)args.geti("reps", quick ? 8 : 30), warmup = (int)args.geti("warmup", 3);
  int max_n = (int)args.geti("max-n", 1000);
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  empty_kernel<<<1, 32, 0, s>>>();  // module load / lazy init outside timing
  KERNEL_CHECK();
  CUDA_CHECK(cudaStreamSynchronize(s));

  auto emit = [&](const char* variant, int N, const std::vector<double>& ms, double cap_ms, double inst_ms) {
    Stats st = stats_of(ms);
    Json j = begin_record("launch_overhead", variant, "none");
    j.i("n", N).i("launches", N).i("blocks", 1).i("threads", 32);
    j.num("us_per_launch", st.median * 1e3 / N).num("us_per_launch_min", st.min * 1e3 / N);
    j.num("us_per_launch_p95", st.p95 * 1e3 / N);
    if (cap_ms >= 0) j.num("capture_ms", cap_ms).num("instantiate_ms", inst_ms);
    finish(j, st, 0);
  };

  for (int N : {1, 10, 100, 1000}) {
    if (N > max_n) break;
    std::vector<double> ms;
    for (int r = 0; r < warmup + reps; r++) {  // sync_per_launch
      double t0 = wall_ms();
      for (int i = 0; i < N; i++) {
        empty_kernel<<<1, 32, 0, s>>>();
        KERNEL_CHECK();
        CUDA_CHECK(cudaStreamSynchronize(s));
      }
      if (r >= warmup) ms.push_back(wall_ms() - t0);
    }
    emit("sync_per_launch", N, ms, -1, -1);

    ms.clear();
    for (int r = 0; r < warmup + reps; r++) {  // back_to_back
      double t0 = wall_ms();
      for (int i = 0; i < N; i++) {
        empty_kernel<<<1, 32, 0, s>>>();
        KERNEL_CHECK();
      }
      CUDA_CHECK(cudaStreamSynchronize(s));
      if (r >= warmup) ms.push_back(wall_ms() - t0);
    }
    emit("back_to_back", N, ms, -1, -1);

    cudaGraph_t g;
    cudaGraphExec_t ge;
    double c0 = wall_ms();
    CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < N; i++) {
      empty_kernel<<<1, 32, 0, s>>>();
      KERNEL_CHECK();
    }
    CUDA_CHECK(cudaStreamEndCapture(s, &g));
    double c1 = wall_ms();
    CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
    double c2 = wall_ms();
    ms.clear();
    for (int r = 0; r < warmup + reps; r++) {  // graph_launch
      double t0 = wall_ms();
      CUDA_CHECK(cudaGraphLaunch(ge, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      if (r >= warmup) ms.push_back(wall_ms() - t0);
    }
    emit("graph_launch", N, ms, c1 - c0, c2 - c1);
    CUDA_CHECK(cudaGraphExecDestroy(ge));
    CUDA_CHECK(cudaGraphDestroy(g));
  }
  CUDA_CHECK(cudaStreamDestroy(s));
  return 0;
}
