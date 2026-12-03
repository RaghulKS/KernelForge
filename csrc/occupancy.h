// Registry used by occupancy_report(): every .cu file lists the kernel instances its host code can launch,
// together with the block size / dynamic shared memory the host code really uses. Plain C++ (no CUDA headers)
// so it can be included anywhere.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace kf {

struct OccEntry {
  std::string op;        // public op the kernel serves, e.g. "layer_norm"
  std::string applies;   // launch configuration it is used for, e.g. "bf16 N=4096"
  const void* func;      // kernel function pointer (template instance)
  int threads;           // block size used by the host launch
  size_t dyn_smem;       // dynamic shared memory used by the host launch
};
using OccList = std::vector<OccEntry>;

// One enumerator per translation unit (defined next to the kernels, outside the anonymous namespace).
void occupancy_matmul_naive(OccList& out);
void occupancy_matmul_tiled(OccList& out);
void occupancy_matmul_regblock(OccList& out);
void occupancy_matmul_wmma(OccList& out);  // wmma and wmma_pipe
void occupancy_matmul_mma(OccList& out);   // mma_pipe
void occupancy_softmax(OccList& out);
void occupancy_layernorm(OccList& out);
void occupancy_rmsnorm(OccList& out);
void occupancy_attention(OccList& out);
void occupancy_attention_wmma(OccList& out);

}  // namespace kf
