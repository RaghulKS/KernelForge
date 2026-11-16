// Shared helpers for the KernelForge standalone CUDA microbenchmarks (no PyTorch dependency).
//
// Output contract: exactly one JSON object per line on stdout; all human-readable logs go to stderr.
// Common keys: bench, variant, dtype, n, bytes, reps, median_ms, min_ms, p95_ms, mean_ms, gbps (= bytes / median),
// plus bench-specific flat scalar keys and "ok" where a result is verified against a closed-form / CPU reference.
//
// "bytes" is always LOGICAL bytes: what the algorithm must read + write, per repetition. Real hardware traffic can
// differ (32 B sector over-fetch for strided/misaligned access, write-allocate, L2 hits, ECC overhead), so gbps
// is an *effective* bandwidth, not a DRAM-counter measurement (use Nsight Compute dram__bytes for that).
// Unless --no-flush is given, L2 is flushed (read of a 2x-L2 buffer) before every timed repetition.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                                        \
  do {                                                                                                          \
    cudaError_t err_ = (call);                                                                                  \
    if (err_ != cudaSuccess) {                                                                                  \
      std::fprintf(stderr, "CUDA error %s (%s) at %s:%d: %s\n", cudaGetErrorName(err_), cudaGetErrorString(err_), \
                   __FILE__, __LINE__, #call);                                                                  \
      std::exit(1);                                                                                             \
    }                                                                                                           \
  } while (0)
#define KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

namespace kf {

// ---------------------------------------------------------------- CLI: `--key value` or bare `--flag`
struct Args {
  std::map<std::string, std::string> kv;
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a.rfind("--", 0) != 0) {
        std::fprintf(stderr, "unexpected argument '%s' (expected --key [value])\n", a.c_str());
        std::exit(2);
      }
      a = a.substr(2);
      std::string v = "1";
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) v = argv[++i];
      kv[a] = v;
    }
  }
  bool has(const char* k) const { return kv.count(k) > 0; }
  bool flag(const char* k) const { return has(k) && kv.at(k) != "0"; }
  long long geti(const char* k, long long d) const { return has(k) ? std::atoll(kv.at(k).c_str()) : d; }
  double getd(const char* k, double d) const { return has(k) ? std::atof(kv.at(k).c_str()) : d; }
  std::string gets(const char* k, const std::string& d) const { return has(k) ? kv.at(k) : d; }
  bool quick() const { return flag("quick"); }
};

// ---------------------------------------------------------------- statistics
struct Stats {
  int reps = 0;
  double median = 0, min = 0, p95 = 0, mean = 0;
};

inline Stats stats_of(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  s.reps = (int)n;
  s.min = v.front();
  s.median = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  size_t r = (size_t)std::ceil(0.95 * (double)n);  // nearest-rank percentile
  s.p95 = v[std::min(n - 1, r ? r - 1 : 0)];
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / (double)n;
  return s;
}

inline double median_of(std::vector<double> v) { return stats_of(std::move(v)).median; }

// ---------------------------------------------------------------- JSON line emitter (flat objects only)
struct Json {
  std::string s;
  void key(const char* k) {
    if (!s.empty()) s += ",";
    s += "\"";
    s += k;
    s += "\":";
  }
  Json& str(const char* k, const std::string& v) {
    key(k);
    s += "\"";
    for (char c : v) {
      if (c == '"' || c == '\\') {
        s += '\\';
        s += c;
      } else if ((unsigned char)c < 0x20) {
        s += ' ';
      } else {
        s += c;
      }
    }
    s += "\"";
    return *this;
  }
  Json& num(const char* k, double v) {
    key(k);
    if (!std::isfinite(v)) {
      s += "null";
    } else {
      char b[48];
      std::snprintf(b, sizeof b, "%.9g", v);
      s += b;
    }
    return *this;
  }
  Json& i(const char* k, long long v) {
    key(k);
    s += std::to_string(v);
    return *this;
  }
  Json& b(const char* k, bool v) {
    key(k);
    s += v ? "true" : "false";
    return *this;
  }
  void emit() const {
    std::printf("{%s}\n", s.c_str());
    std::fflush(stdout);
  }
};

inline Json begin_record(const char* bench, const std::string& variant, const char* dtype) {
  Json j;
  j.str("bench", bench).str("variant", variant).str("dtype", dtype);
  return j;
}

// ---------------------------------------------------------------- device helpers
inline int init_device(const Args& a) {
  int dev = (int)a.geti("device", 0);
  CUDA_CHECK(cudaSetDevice(dev));
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  std::fprintf(stderr, "[microbench] device %d: %s (sm_%d%d, %d SMs)\n", dev, p.name, p.major, p.minor,
               p.multiProcessorCount);
  return dev;
}
inline int dev_attr(cudaDeviceAttr a, int dev = 0) {
  int v = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&v, a, dev));
  return v;
}
inline size_t l2_bytes() {
  static size_t v = (size_t)dev_attr(cudaDevAttrL2CacheSize);
  return v;
}
inline int sm_count() {
  static int v = dev_attr(cudaDevAttrMultiProcessorCount);
  return v;
}
inline double wall_ms() {
  using C = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

// Read a 2x-L2 buffer so that later kernels start with a cold (clean) L2. A read keeps the evicted lines clean,
// so no dirty write-back pollutes the timed region.
__global__ void flush_kernel(const int4* p, size_t n, int* sink) {
  int acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    int4 v = p[i];
    acc += v.x + v.y + v.z + v.w;
  }
  if (acc == 0x7fffffff) *sink = acc;  // never true (buffer is zero); keeps the loads alive
}
inline void flush_l2(cudaStream_t s = 0) {
  static void* buf = nullptr;  // intentionally leaked: avoids teardown-order issues at process exit
  static int* sink = nullptr;
  static size_t bytes = 0;
  if (!buf) {
    bytes = 2 * l2_bytes();
    CUDA_CHECK(cudaMalloc(&buf, bytes));
    CUDA_CHECK(cudaMemset(buf, 0, bytes));
    CUDA_CHECK(cudaMalloc(&sink, sizeof(int)));
  }
  flush_kernel<<<sm_count() * 4, 256, 0, s>>>((const int4*)buf, bytes / 16, sink);
  KERNEL_CHECK();
}

// ---------------------------------------------------------------- GPU timing (cudaEvents)
// pre() runs before each repetition, outside the timed region (L2 flush, output reset, ...).
template <class F, class Pre>
Stats time_gpu(F&& f, int warmup, int reps, Pre&& pre, cudaStream_t s = 0) {
  cudaEvent_t e0, e1;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  for (int i = 0; i < warmup; i++) {
    pre();
    f();
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  std::vector<double> ms;
  for (int i = 0; i < reps; i++) {
    pre();
    CUDA_CHECK(cudaEventRecord(e0, s));
    f();
    CUDA_CHECK(cudaEventRecord(e1, s));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float t = 0;
    CUDA_CHECK(cudaEventElapsedTime(&t, e0, e1));
    ms.push_back(t);
  }
  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  return stats_of(ms);
}
template <class F>
Stats time_gpu(F&& f, int warmup, int reps, cudaStream_t s = 0) {
  return time_gpu(f, warmup, reps, [] {}, s);
}

// Emit a finished measurement. bytes <= 0 means "no bandwidth for this bench".
inline void finish(Json& j, const Stats& st, double bytes) {
  j.i("reps", st.reps).num("median_ms", st.median).num("min_ms", st.min).num("p95_ms", st.p95).num("mean_ms", st.mean);
  if (bytes > 0) {
    j.num("bytes", bytes).num("gbps", bytes / (st.median * 1e6));
    j.i("l2_bytes", (long long)l2_bytes()).b("bytes_over_4x_l2", bytes >= 4.0 * (double)l2_bytes());
  }
  j.emit();
}

// ---------------------------------------------------------------- generic fill / verify kernels
inline unsigned grid_for(size_t n, int bs = 256) { return (unsigned)std::min<size_t>((n + bs - 1) / bs, 1u << 30); }

template <class F>
__global__ void fill_kernel(float* p, size_t n, F f) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = f(i);
}
template <class F>
void fill(float* p, size_t n, F f) {
  fill_kernel<<<grid_for(n), 256>>>(p, n, f);
  KERNEL_CHECK();
}

template <class P>
__global__ void check_kernel(size_t n, P pred, unsigned long long* bad) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    if (!pred(i)) atomicAdd(bad, 1ull);
}
// True iff pred(i) holds for all i < n (pred is a device functor comparing memory to a closed-form value).
template <class P>
bool verify(size_t n, P pred) {
  unsigned long long* d = nullptr;
  unsigned long long h = 0;
  CUDA_CHECK(cudaMalloc(&d, sizeof h));
  CUDA_CHECK(cudaMemset(d, 0, sizeof h));
  check_kernel<<<grid_for(n), 256>>>(n, pred, d);
  KERNEL_CHECK();
  CUDA_CHECK(cudaMemcpy(&h, d, sizeof h, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d));
  if (h) std::fprintf(stderr, "[verify] %llu mismatching elements\n", h);
  return h == 0;
}

}  // namespace kf
