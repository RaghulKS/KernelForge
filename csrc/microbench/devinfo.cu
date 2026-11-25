// devinfo: one JSON line with device properties. Uses cudaDeviceGetAttribute for attributes that were removed
// from cudaDeviceProp in recent toolkits (clockRate, memoryClockRate, ...).
#include "bench_common.cuh"

int main(int argc, char** argv) {
  kf::Args args(argc, argv);
  int dev = kf::init_device(args);
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  auto at = [&](cudaDeviceAttr a) { return (long long)kf::dev_attr(a, dev); };
  int rt = 0, drv = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  CUDA_CHECK(cudaDriverGetVersion(&drv));
  long long memclk = at(cudaDevAttrMemoryClockRate), bus = at(cudaDevAttrGlobalMemoryBusWidth);
  kf::Json j;
  j.str("bench", "devinfo").str("variant", "device").str("dtype", "none");
  j.i("device", dev).str("name", p.name);
  j.i("cc_major", at(cudaDevAttrComputeCapabilityMajor)).i("cc_minor", at(cudaDevAttrComputeCapabilityMinor));
  j.i("sm_count", at(cudaDevAttrMultiProcessorCount)).i("total_global_mem", (long long)p.totalGlobalMem);
  j.i("l2_cache_size", at(cudaDevAttrL2CacheSize));
  j.i("shared_mem_per_block", at(cudaDevAttrMaxSharedMemoryPerBlock));
  j.i("shared_mem_per_sm", at(cudaDevAttrMaxSharedMemoryPerMultiprocessor));
  j.i("shared_mem_per_block_optin", at(cudaDevAttrMaxSharedMemoryPerBlockOptin));
  j.i("regs_per_block", at(cudaDevAttrMaxRegistersPerBlock));
  j.i("regs_per_sm", at(cudaDevAttrMaxRegistersPerMultiprocessor));
  j.i("warp_size", at(cudaDevAttrWarpSize));
  j.i("max_threads_per_sm", at(cudaDevAttrMaxThreadsPerMultiProcessor));
  j.i("max_threads_per_block", at(cudaDevAttrMaxThreadsPerBlock));
  j.i("max_blocks_per_sm", at(cudaDevAttrMaxBlocksPerMultiprocessor));
  j.i("clock_khz", at(cudaDevAttrClockRate)).i("mem_clock_khz", memclk).i("mem_bus_width", bus);
  // Theoretical DRAM bandwidth implied by the reported memory clock x bus width x 2 (DDR). Derived, not measured;
  // HBM/GDDR6X effective data rates can differ from this formula, so prefer the datasheet table in hardware.py.
  j.num("dram_gbps_from_clocks", 2.0 * (double)memclk * 1e3 * (double)bus / 8.0 / 1e9);
  j.i("async_engine_count", at(cudaDevAttrAsyncEngineCount));
  j.i("concurrent_kernels", at(cudaDevAttrConcurrentKernels));
  j.i("unified_addressing", at(cudaDevAttrUnifiedAddressing));
  j.i("ecc_enabled", p.ECCEnabled).i("integrated", at(cudaDevAttrIntegrated));
  j.i("max_persisting_l2_bytes", at(cudaDevAttrMaxPersistingL2CacheSize));
  j.i("runtime_version", rt).i("driver_version", drv);
  j.emit();
  return 0;
}
