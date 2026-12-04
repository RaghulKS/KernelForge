// occupancy_report(): theoretical occupancy of every kernel template instance the ops can launch.
//
// For each registered instance (see occupancy.h; every .cu file lists its own, with the block size and dynamic shared
// memory its host code really uses) this calls cudaFuncGetAttributes (registers, static smem, local/spill bytes) and
// cudaOccupancyMaxActiveBlocksPerMultiprocessor, and derives occupancy = active warps / max warps per SM.
// This is THEORETICAL occupancy from the occupancy calculator -- it says how many blocks *can* be resident given
// registers, shared memory and block size. It is not achieved occupancy (resident warps actually sampled while the
// kernel runs), which needs Nsight Compute counters.
#include <cxxabi.h>

#include <cstdlib>

#include <map>
#include <tuple>

#include "common/common.cuh"
#include "occupancy.h"

namespace {

std::string demangled_name(const void* func) {
  const char* mangled = nullptr;
  if (cudaFuncGetName(&mangled, func) != cudaSuccess || !mangled) {
    cudaGetLastError();
    return "?";
  }
  int status = 0;
  char* d = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
  std::string out = (status == 0 && d) ? d : mangled;
  free(d);
  return out;
}

}  // namespace

py::list occupancy_report() {
  kf::OccList all;
  kf::occupancy_matmul_naive(all);
  kf::occupancy_matmul_tiled(all);
  kf::occupancy_matmul_regblock(all);
  kf::occupancy_matmul_wmma(all);
  kf::occupancy_matmul_mma(all);
  kf::occupancy_softmax(all);
  kf::occupancy_layernorm(all);
  kf::occupancy_rmsnorm(all);
  kf::occupancy_attention(all);
  kf::occupancy_attention_wmma(all);

  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop;
  C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  const int max_warps = prop.maxThreadsPerMultiProcessor / prop.warpSize;

  // One row per distinct (kernel instance, block size, dynamic smem); `applies_to` merges every launch configuration
  // (dtype / hidden size / alignment path) that maps to it.
  std::map<std::tuple<const void*, int, size_t>, size_t> index;
  py::list rows;
  std::vector<std::string> applies;
  std::vector<py::dict> dicts;
  for (const auto& e : all) {
    const auto key = std::make_tuple(e.func, e.threads, e.dyn_smem);
    auto it = index.find(key);
    if (it != index.end()) {
      applies[it->second] += "; " + e.applies;
      continue;
    }
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, e.func));
    if (e.dyn_smem > 48 * 1024)  // the occupancy query needs the same opt-in the launch performs
      C10_CUDA_CHECK(cudaFuncSetAttribute(e.func, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)e.dyn_smem));
    int blocks = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, e.func, e.threads, e.dyn_smem));
    const int warps_per_block = (e.threads + prop.warpSize - 1) / prop.warpSize;
    py::dict d;
    d["kernel"] = demangled_name(e.func);
    d["op"] = e.op;
    d["block_threads"] = e.threads;
    d["regs_per_thread"] = attr.numRegs;
    d["static_smem_bytes"] = (long long)attr.sharedSizeBytes;
    d["dynamic_smem_bytes"] = (long long)e.dyn_smem;
    d["total_smem_bytes"] = (long long)(attr.sharedSizeBytes + e.dyn_smem);
    d["local_bytes_per_thread"] = (long long)attr.localSizeBytes;  // spills + stack frame
    d["max_threads_per_block"] = attr.maxThreadsPerBlock;
    d["active_blocks_per_sm"] = blocks;
    d["active_warps_per_sm"] = blocks * warps_per_block;
    d["max_warps_per_sm"] = max_warps;
    d["theoretical_occupancy"] = (double)(blocks * warps_per_block) / max_warps;
    index[key] = dicts.size();
    applies.push_back(e.applies);
    dicts.push_back(d);
  }
  for (size_t i = 0; i < dicts.size(); ++i) {
    dicts[i]["applies_to"] = applies[i];
    rows.append(dicts[i]);
  }
  return rows;
}
