// coalescing: out[i] = in[src(i)] for different index maps over the same n elements.
//   coalesced           src(i) = i                                      (baseline: 4 sectors / warp / request)
//   lane_permuted       src(i) = permutation of lanes inside each warp  (still one 128 B line: stays coalesced)
//   uncoalesced_columns src(i) = (i%32)*(n/32) + i/32                   (lanes of a warp are n/32 elems apart:
//                                                                        32 separate lines per request; bijection)
//   random              src(i) = (i * 2654435761) mod n                 (pseudo-random bijection, n = 2^k)
//   misaligned          src(i) = i + offset, offset in {1,2,4,8,16,31}  (warp request straddles an extra 32 B sector /
//                                                                        128 B line; writes stay aligned)
// Logical bytes = 8 * n (4 B read + 4 B write per element); real traffic is larger for the non-coalesced variants.
// Note: when neighbouring warps consume the remaining sectors of each line soon after (columns, misaligned), L1/L2 absorb
// the extra requests and DRAM-bound gbps barely moves; the cost then shows up as more L1 sectors per request in Nsight
// Compute. Only the random map loses that reuse and drops sharply (measured: see results).
// Flags: --n <elems, power of two>  --reps R  --warmup W  --quick  --no-flush
#include "bench_common.cuh"

using namespace kf;

enum Mode { COALESCED = 0, LANE_PERM = 1, COLUMNS = 2, RANDOM = 3, MISALIGNED = 4 };

__host__ __device__ inline size_t src_index(int mode, size_t i, size_t n, int offset) {
  switch (mode) {
    case LANE_PERM: return (i & ~(size_t)31) | ((i * 7) & 31);  // 7 is odd -> bijection on 0..31
    case COLUMNS: return (i % 32) * (n / 32) + i / 32;
    case RANDOM: return (i * 2654435761ull) & (n - 1);
    case MISALIGNED: return i + offset;
    default: return i;
  }
}

__global__ void gather(const float* __restrict__ in, float* __restrict__ out, size_t n, int mode, int offset) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[src_index(mode, i, n, offset)];
}

struct Pattern { __device__ float operator()(size_t i) const { return (float)(i % 1021); } };
struct CheckGather {
  const float* out;
  size_t n;
  int mode, offset;
  __device__ bool operator()(size_t i) const { return out[i] == (float)(src_index(mode, i, n, offset) % 1021); }
};

int main(int argc, char** argv) {
  Args args(argc, argv);
  init_device(args);
  bool quick = args.quick(), flush = !args.flag("no-flush");
  int reps = (int)args.geti("reps", quick ? 15 : 40), warmup = (int)args.geti("warmup", quick ? 3 : 5);
  size_t n = (size_t)args.geti("n", 1 << 26);
  if (n & (n - 1)) {
    std::fprintf(stderr, "--n must be a power of two\n");
    return 2;
  }
  float *in, *out;
  CUDA_CHECK(cudaMalloc(&in, (n + 64) * 4));
  CUDA_CHECK(cudaMalloc(&out, n * 4));
  fill(in, n + 64, Pattern{});
  auto pre = [&] { if (flush) flush_l2(); };

  struct Cfg { const char* name; int mode; int offset; };
  std::vector<Cfg> cfgs = {{"coalesced", COALESCED, 0},
                           {"lane_permuted", LANE_PERM, 0},
                           {"uncoalesced_columns", COLUMNS, 0},
                           {"random", RANDOM, 0}};
  for (int off : {1, 2, 4, 8, 16, 31}) cfgs.push_back({"misaligned", MISALIGNED, off});
  for (const Cfg& c : cfgs) {
    auto run = [&] {
      gather<<<grid_for(n), 256>>>(in, out, n, c.mode, c.offset);
      KERNEL_CHECK();
    };
    CUDA_CHECK(cudaMemset(out, 0xFF, n * 4));
    run();
    bool ok = verify(n, CheckGather{out, n, c.mode, c.offset});
    Stats st = time_gpu(run, warmup, reps, pre);
    Json j = begin_record("coalescing", c.name, "f32");
    j.i("n", (long long)n).i("offset", c.offset).b("l2_flushed", flush).b("ok", ok);
    finish(j, st, 8.0 * (double)n);
  }
  CUDA_CHECK(cudaFree(in));
  CUDA_CHECK(cudaFree(out));
  return 0;
}
