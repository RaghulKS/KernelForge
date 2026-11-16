// pipeline: chunked H2D -> compute -> D2H pipeline in five execution modes, to study copy/compute overlap.
//
//   sync_pageable        blocking cudaMemcpy on pageable memory, default stream: strictly serial
//   sync_pinned          blocking cudaMemcpy on pinned memory: serial, but DMA straight from user memory
//   async_single_stream  cudaMemcpyAsync + kernel on ONE stream (pinned): in-order, no overlap, async API only
//   multi_stream         3 stage streams (H2D, compute, D2H) + a ring of --streams N buffer slots. Cross-stream
//                        ordering and buffer reuse are guarded explicitly with events + cudaStreamWaitEvent:
//                          kernel(c)  waits h2d_done[c%N]  (input landed) and d2h_done[c%N] of chunk c-N (out slot free)
//                          h2d(c)     waits k_done[c%N]    of chunk c-N (input slot consumed)
//                          d2h(c)     waits k_done[c%N]    (output ready)
//   cuda_graph           the same N-slot dependency structure, stream-captured once (fork/join with events),
//                        instantiated, and replayed with a single cudaGraphLaunch
//
// Per chunk the kernel computes y = chain_k(x) with k dependent FMAs per element (--k sets compute intensity).
// Timing: wall_ms = host wall clock for the whole run (enqueue + completion), median over --reps. Phase times
// (h2d_ms, kernel_ms, d2h_ms) are SUMS over chunks of per-op durations measured with cudaEvents that bracket each op
// on its own stream (median over reps). sum_phase_ms = h2d + kernel + d2h and
//   overlap = (sum_phase_ms - wall_ms) / sum_phase_ms
// (0 = fully serial; larger = more overlap; slightly negative when host/launch gaps exceed overlap). cuda_graph cannot
// be bracketed with events inside the graph, so its phase times are taken from the multi_stream run with the same N
// (phase_source = "multi_stream_events"). Outputs are verified against a CPU std::fmaf reference on a deterministic
// sample of elements (every mode, after its last rep; output buffer pre-poisoned with NaN).
// NVTX ranges (nvtx3 header-only) wrap each mode, rep, and the host-side issue of every h2d/kernel/d2h phase; stream
// names are registered when nvtx3's CUDA runtime header is available. Run under `nsys profile --trace=cuda,nvtx`.
// bytes/gbps = total INPUT bytes (H2D) / wall; throughput_inout_gbps counts H2D + D2H.
// Flags: --mode all|<name>  --chunk-mb F  --chunks C  --k K  --streams N  --reps R  --warmup W  --quick
#include "bench_common.cuh"

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define KF_NVTX 1
#if __has_include(<nvtx3/nvToolsExtCudaRt.h>)
#include <nvtx3/nvToolsExtCudaRt.h>
#define KF_NVTX_RT 1
#endif
#endif
#endif

using namespace kf;

struct Nvtx {
  explicit Nvtx(const char* name, int c = -1) {
#ifdef KF_NVTX
    char b[64];
    if (c >= 0) std::snprintf(b, sizeof b, "%s[%d]", name, c);
    else std::snprintf(b, sizeof b, "%s", name);
    nvtxRangePushA(b);
#else
    (void)name;
    (void)c;
#endif
  }
  ~Nvtx() {
#ifdef KF_NVTX
    nvtxRangePop();
#endif
  }
};

constexpr float KA = 0.999f, KB = 0.001f;  // fixed point at 1.0, so values stay bounded for any k
__host__ __device__ inline float chain(float x, int k) {
  for (int j = 0; j < k; j++) x = fmaf(x, KA, KB);
  return x;
}
__host__ __device__ inline float inval(size_t i) { return (float)(i % 1000) * 0.001f; }

__global__ void pipe_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n, int k) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = chain(in[i], k);
}

constexpr int MAXS = 8;
enum { T_HS, T_HE, T_KS, T_KE, T_DS, T_DE };
struct Phase { double h2d = 0, kern = 0, d2h = 0; };
struct RunResult { double wall = 0; Phase ph; };

struct Ctx {
  size_t E = 0, B = 0;
  int C = 0, k = 0, S = 2;
  float* hin[2] = {nullptr, nullptr};   // [0] pageable, [1] pinned
  float* hout[2] = {nullptr, nullptr};
  float* din[MAXS] = {};
  float* dout[MAXS] = {};
  cudaStream_t sH, sK, sD;
  // dependency events (no timing). Set 0 = eager runs, set 1 = graph capture (kept apart so a captured event is
  // never waited on by an eager run).
  cudaEvent_t h2d_done[2][MAXS], k_done[2][MAXS], d2h_done[2][MAXS];
  cudaEvent_t fork_ev, join_k, join_d;
  std::vector<cudaEvent_t> t[6];  // per-chunk timing events
};

static void rec(Ctx& x, int ph, int c, cudaStream_t st, bool timing) {
  if (timing) CUDA_CHECK(cudaEventRecord(x.t[ph][c], st));
}
static void launch_kernel(Ctx& x, int slot, cudaStream_t st) {
  pipe_kernel<<<grid_for(x.E), 256, 0, st>>>(x.din[slot], x.dout[slot], x.E, x.k);
  KERNEL_CHECK();
}
static Phase read_phases(Ctx& x) {
  Phase p;
  for (int c = 0; c < x.C; c++) {
    float a, b, d;
    CUDA_CHECK(cudaEventElapsedTime(&a, x.t[T_HS][c], x.t[T_HE][c]));
    CUDA_CHECK(cudaEventElapsedTime(&b, x.t[T_KS][c], x.t[T_KE][c]));
    CUDA_CHECK(cudaEventElapsedTime(&d, x.t[T_DS][c], x.t[T_DE][c]));
    p.h2d += a;
    p.kern += b;
    p.d2h += d;
  }
  return p;
}

// ---- mode 1/2: blocking copies on the legacy default stream
static RunResult run_sync(Ctx& x, bool pinned) {
  float *hin = x.hin[pinned], *hout = x.hout[pinned];
  double t0 = wall_ms();
  for (int c = 0; c < x.C; c++) {
    {
      Nvtx r("h2d", c);
      rec(x, T_HS, c, 0, true);
      CUDA_CHECK(cudaMemcpy(x.din[0], hin + c * x.E, x.B, cudaMemcpyHostToDevice));
      rec(x, T_HE, c, 0, true);
    }
    {
      Nvtx r("kernel", c);
      rec(x, T_KS, c, 0, true);
      launch_kernel(x, 0, 0);
      rec(x, T_KE, c, 0, true);
    }
    {
      Nvtx r("d2h", c);
      rec(x, T_DS, c, 0, true);
      CUDA_CHECK(cudaMemcpy(hout + c * x.E, x.dout[0], x.B, cudaMemcpyDeviceToHost));
      rec(x, T_DE, c, 0, true);
    }
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  RunResult r;
  r.wall = wall_ms() - t0;
  r.ph = read_phases(x);
  return r;
}

// ---- mode 3: one stream, async API (pinned)
static RunResult run_async_single(Ctx& x) {
  float *hin = x.hin[1], *hout = x.hout[1];
  cudaStream_t s = x.sH;
  double t0 = wall_ms();
  for (int c = 0; c < x.C; c++) {
    {
      Nvtx r("h2d", c);
      rec(x, T_HS, c, s, true);
      CUDA_CHECK(cudaMemcpyAsync(x.din[0], hin + c * x.E, x.B, cudaMemcpyHostToDevice, s));
      rec(x, T_HE, c, s, true);
    }
    {
      Nvtx r("kernel", c);
      rec(x, T_KS, c, s, true);
      launch_kernel(x, 0, s);
      rec(x, T_KE, c, s, true);
    }
    {
      Nvtx r("d2h", c);
      rec(x, T_DS, c, s, true);
      CUDA_CHECK(cudaMemcpyAsync(hout + c * x.E, x.dout[0], x.B, cudaMemcpyDeviceToHost, s));
      rec(x, T_DE, c, s, true);
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  RunResult r;
  r.wall = wall_ms() - t0;
  r.ph = read_phases(x);
  return r;
}

// ---- mode 4/5 body: N-slot ring over three stage streams; also the body that is captured into the graph
static void enqueue_pipeline(Ctx& x, bool timing, int set) {
  float *hin = x.hin[1], *hout = x.hout[1];
  for (int c = 0; c < x.C; c++) {
    int s = c % x.S;
    if (c >= x.S) CUDA_CHECK(cudaStreamWaitEvent(x.sH, x.k_done[set][s], 0));  // din[s] consumed by kernel(c-N)
    {
      Nvtx r("h2d", c);
      rec(x, T_HS, c, x.sH, timing);
      CUDA_CHECK(cudaMemcpyAsync(x.din[s], hin + c * x.E, x.B, cudaMemcpyHostToDevice, x.sH));
      rec(x, T_HE, c, x.sH, timing);
      CUDA_CHECK(cudaEventRecord(x.h2d_done[set][s], x.sH));
    }
    CUDA_CHECK(cudaStreamWaitEvent(x.sK, x.h2d_done[set][s], 0));  // input landed
    if (c >= x.S) CUDA_CHECK(cudaStreamWaitEvent(x.sK, x.d2h_done[set][s], 0));  // dout[s] drained by d2h(c-N)
    {
      Nvtx r("kernel", c);
      rec(x, T_KS, c, x.sK, timing);
      launch_kernel(x, s, x.sK);
      rec(x, T_KE, c, x.sK, timing);
      CUDA_CHECK(cudaEventRecord(x.k_done[set][s], x.sK));
    }
    CUDA_CHECK(cudaStreamWaitEvent(x.sD, x.k_done[set][s], 0));  // output ready
    {
      Nvtx r("d2h", c);
      rec(x, T_DS, c, x.sD, timing);
      CUDA_CHECK(cudaMemcpyAsync(hout + c * x.E, x.dout[s], x.B, cudaMemcpyDeviceToHost, x.sD));
      rec(x, T_DE, c, x.sD, timing);
      CUDA_CHECK(cudaEventRecord(x.d2h_done[set][s], x.sD));
    }
  }
}

static RunResult run_multi(Ctx& x) {
  double t0 = wall_ms();
  enqueue_pipeline(x, true, 0);
  CUDA_CHECK(cudaStreamSynchronize(x.sH));
  CUDA_CHECK(cudaStreamSynchronize(x.sK));
  CUDA_CHECK(cudaStreamSynchronize(x.sD));
  RunResult r;
  r.wall = wall_ms() - t0;
  r.ph = read_phases(x);
  return r;
}

struct GraphInfo {
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ge = nullptr;
  double capture_ms = 0, instantiate_ms = 0;
  size_t nodes = 0;
};
static GraphInfo build_graph(Ctx& x) {
  GraphInfo gi;
  double c0 = wall_ms();
  CUDA_CHECK(cudaStreamBeginCapture(x.sH, cudaStreamCaptureModeGlobal));
  CUDA_CHECK(cudaEventRecord(x.fork_ev, x.sH));  // fork: bring the other stage streams into the capture
  CUDA_CHECK(cudaStreamWaitEvent(x.sK, x.fork_ev, 0));
  CUDA_CHECK(cudaStreamWaitEvent(x.sD, x.fork_ev, 0));
  enqueue_pipeline(x, false, 1);
  CUDA_CHECK(cudaEventRecord(x.join_k, x.sK));  // join back into the origin stream
  CUDA_CHECK(cudaStreamWaitEvent(x.sH, x.join_k, 0));
  CUDA_CHECK(cudaEventRecord(x.join_d, x.sD));
  CUDA_CHECK(cudaStreamWaitEvent(x.sH, x.join_d, 0));
  CUDA_CHECK(cudaStreamEndCapture(x.sH, &gi.g));
  double c1 = wall_ms();
  CUDA_CHECK(cudaGraphInstantiate(&gi.ge, gi.g, 0));
  double c2 = wall_ms();
  gi.capture_ms = c1 - c0;
  gi.instantiate_ms = c2 - c1;
  CUDA_CHECK(cudaGraphGetNodes(gi.g, nullptr, &gi.nodes));
  return gi;
}
static RunResult run_graph(Ctx& x, const GraphInfo& gi) {
  double t0 = wall_ms();
  {
    Nvtx r("graph_launch");
    CUDA_CHECK(cudaGraphLaunch(gi.ge, x.sH));
    CUDA_CHECK(cudaStreamSynchronize(x.sH));
  }
  RunResult r;
  r.wall = wall_ms() - t0;
  return r;
}

// ---- CPU verification on a deterministic sample (expected values computed once, reused for every mode)
struct Verifier {
  std::vector<size_t> idx;
  std::vector<float> expect;
  Verifier(size_t total, int k, double fma_budget = 3e7) {
    size_t ns = std::min(total, std::max<size_t>(1024, (size_t)(fma_budget / std::max(1, k))));
    size_t stride = std::max<size_t>(1, total / ns);
    for (size_t i = 0; i < total; i += stride) idx.push_back(i);
    idx.push_back(total - 1);
    for (size_t i : idx) expect.push_back(chain(inval(i), k));
  }
  bool check(const float* out, double* max_abs) const {
    bool ok = true;
    double worst = 0;
    for (size_t j = 0; j < idx.size(); j++) {
      double d = std::fabs((double)out[idx[j]] - (double)expect[j]);
      if (!(d <= 1e-6 * std::fabs((double)expect[j]))) ok = false;  // NaN (unwritten) also fails
      if (!(d <= worst)) worst = d;
    }
    *max_abs = worst;
    return ok;
  }
};

struct Series { std::vector<double> wall, h2d, kern, d2h; };

template <class F>
static Series measure(const char* name, int warmup, int reps, F run) {
  Nvtx outer(name);
  Series s;
  for (int r = -warmup; r < reps; r++) {
    Nvtx rr("rep", r);
    RunResult res = run();
    if (r >= 0) {
      s.wall.push_back(res.wall);
      s.h2d.push_back(res.ph.h2d);
      s.kern.push_back(res.ph.kern);
      s.d2h.push_back(res.ph.d2h);
    }
  }
  return s;
}

int main(int argc, char** argv) {
  Args args(argc, argv);
  int dev = init_device(args);
  bool quick = args.quick();
  double chunk_mb = args.getd("chunk-mb", quick ? 8 : 16);
  int chunks = (int)args.geti("chunks", quick ? 8 : 16);
  int k = (int)args.geti("k", 4096);
  int reps = (int)args.geti("reps", quick ? 3 : 5), warmup = (int)args.geti("warmup", 1);
  std::string mode = args.gets("mode", "all");
  std::vector<int> Ss = args.has("streams") ? std::vector<int>{(int)args.geti("streams", 2)}
                                            : (quick ? std::vector<int>{2} : std::vector<int>{2, 3, 4});
  for (int s : Ss)
    if (s < 1 || s > MAXS) {
      std::fprintf(stderr, "--streams must be in 1..%d\n", MAXS);
      return 2;
    }
  const char* known[] = {"all", "sync_pageable", "sync_pinned", "async_single_stream", "multi_stream", "cuda_graph"};
  bool valid = false;
  for (const char* m : known) valid |= mode == m;
  if (!valid || chunks < 1 || chunk_mb <= 0 || k < 1) {
    std::fprintf(stderr, "bad arguments (mode=%s chunks=%d chunk-mb=%g k=%d)\n", mode.c_str(), chunks, chunk_mb, k);
    return 2;
  }
  auto want = [&](const char* m) { return mode == "all" || mode == m; };

  Ctx x;
  x.E = (size_t)(chunk_mb * 1048576.0 / 4.0);
  x.E = std::max<size_t>(x.E & ~(size_t)3, 4);
  x.B = x.E * 4;
  x.C = chunks;
  x.k = k;
  size_t total = x.E * chunks, total_bytes = x.B * chunks;
  int max_s = *std::max_element(Ss.begin(), Ss.end());
  int engines = dev_attr(cudaDevAttrAsyncEngineCount, dev);

  for (int p = 0; p < 2; p++) {
    x.hin[p] = nullptr;
    if (p == 0) {
      x.hin[0] = (float*)std::malloc(total_bytes);
      x.hout[0] = (float*)std::malloc(total_bytes);
      if (!x.hin[0] || !x.hout[0]) {
        std::fprintf(stderr, "host malloc failed\n");
        return 1;
      }
    } else {
      CUDA_CHECK(cudaMallocHost((void**)&x.hin[1], total_bytes));
      CUDA_CHECK(cudaMallocHost((void**)&x.hout[1], total_bytes));
    }
  }
  for (size_t i = 0; i < total; i++) x.hin[0][i] = x.hin[1][i] = inval(i);
  for (int s = 0; s < max_s; s++) {
    CUDA_CHECK(cudaMalloc((void**)&x.din[s], x.B));
    CUDA_CHECK(cudaMalloc((void**)&x.dout[s], x.B));
  }
  CUDA_CHECK(cudaStreamCreateWithFlags(&x.sH, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&x.sK, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&x.sD, cudaStreamNonBlocking));
#ifdef KF_NVTX_RT
  nvtxNameCudaStreamA(x.sH, "pipeline:h2d");
  nvtxNameCudaStreamA(x.sK, "pipeline:compute");
  nvtxNameCudaStreamA(x.sD, "pipeline:d2h");
#endif
  for (int set = 0; set < 2; set++)
    for (int s = 0; s < MAXS; s++) {
      CUDA_CHECK(cudaEventCreateWithFlags(&x.h2d_done[set][s], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&x.k_done[set][s], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&x.d2h_done[set][s], cudaEventDisableTiming));
    }
  CUDA_CHECK(cudaEventCreateWithFlags(&x.fork_ev, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&x.join_k, cudaEventDisableTiming));
  CUDA_CHECK(cudaEventCreateWithFlags(&x.join_d, cudaEventDisableTiming));
  for (int p = 0; p < 6; p++) {
    x.t[p].resize(chunks);
    for (int c = 0; c < chunks; c++) CUDA_CHECK(cudaEventCreate(&x.t[p][c]));
  }

  Verifier ver(total, k);
  std::fprintf(stderr, "[pipeline] chunks=%d x %.2f MiB (total %.1f MiB in), k=%d, %zu verification samples, async engines=%d\n",
               chunks, (double)x.B / 1048576.0, (double)total_bytes / 1048576.0, k, ver.idx.size(), engines);

  std::map<int, Phase> multi_phase;  // median phases of multi_stream per N (used for cuda_graph)
  auto med_phase = [](const Series& s) {
    Phase p;
    p.h2d = median_of(s.h2d);
    p.kern = median_of(s.kern);
    p.d2h = median_of(s.d2h);
    return p;
  };

  auto report = [&](const char* name, int streams, int cuda_streams, bool pinned, const Series& s, Phase ph,
                    const char* phase_source, const GraphInfo* gi) {
    double maxerr = 0;
    bool ok = ver.check(x.hout[pinned], &maxerr);
    Stats st = stats_of(s.wall);
    double sum_phase = ph.h2d + ph.kern + ph.d2h;
    Json j = begin_record("pipeline", name, "f32");
    j.str("mode", name).i("streams", streams).i("cuda_streams", cuda_streams).b("pinned", pinned);
    j.i("n", (long long)total).i("chunks", chunks).i("chunk_bytes", (long long)x.B).i("total_bytes", (long long)total_bytes);
    j.i("k", k).num("wall_ms", st.median).num("h2d_ms", ph.h2d).num("kernel_ms", ph.kern).num("d2h_ms", ph.d2h);
    j.num("sum_phase_ms", sum_phase).num("overlap", sum_phase > 0 ? (sum_phase - st.median) / sum_phase : 0.0);
    j.num("throughput_gbps", (double)total_bytes / (st.median * 1e6));
    j.num("throughput_inout_gbps", 2.0 * (double)total_bytes / (st.median * 1e6));
    j.str("phase_source", phase_source).b("verified", ok).b("ok", ok).num("max_abs_err", maxerr);
    j.i("verified_samples", (long long)ver.idx.size()).i("async_engine_count", engines);
    if (gi) j.num("graph_capture_ms", gi->capture_ms).num("graph_instantiate_ms", gi->instantiate_ms).i("graph_nodes", (long long)gi->nodes);
    finish(j, st, (double)total_bytes);
    if (!ok) std::fprintf(stderr, "[verify] %s FAILED (max_abs_err=%g)\n", name, maxerr);
  };
  auto poison = [&](bool pinned) { std::memset(x.hout[pinned], 0xFF, total_bytes); };

  if (want("sync_pageable")) {
    poison(false);
    Series s = measure("sync_pageable", warmup, reps, [&] { return run_sync(x, false); });
    report("sync_pageable", 1, 1, false, s, med_phase(s), "events", nullptr);
  }
  if (want("sync_pinned")) {
    poison(true);
    Series s = measure("sync_pinned", warmup, reps, [&] { return run_sync(x, true); });
    report("sync_pinned", 1, 1, true, s, med_phase(s), "events", nullptr);
  }
  if (want("async_single_stream")) {
    poison(true);
    Series s = measure("async_single_stream", warmup, reps, [&] { return run_async_single(x); });
    report("async_single_stream", 1, 1, true, s, med_phase(s), "events", nullptr);
  }
  for (int N : Ss) {
    x.S = N;
    if (want("multi_stream")) {
      poison(true);
      Series s = measure("multi_stream", warmup, reps, [&] { return run_multi(x); });
      multi_phase[N] = med_phase(s);
      report("multi_stream", N, 3, true, s, multi_phase[N], "events", nullptr);
    }
    if (want("cuda_graph")) {
      if (!multi_phase.count(N)) {  // phase times for the graph come from an eager, event-instrumented run
        Series s = measure("cuda_graph_phase_probe", 1, 3, [&] { return run_multi(x); });
        multi_phase[N] = med_phase(s);
      }
      GraphInfo gi = build_graph(x);
      poison(true);
      Series s = measure("cuda_graph", warmup, reps, [&] { return run_graph(x, gi); });
      report("cuda_graph", N, 3, true, s, multi_phase[N], "multi_stream_events", &gi);
      CUDA_CHECK(cudaGraphExecDestroy(gi.ge));
      CUDA_CHECK(cudaGraphDestroy(gi.g));
    }
  }
  return 0;
}
