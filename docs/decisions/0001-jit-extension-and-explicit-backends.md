# 0001: JIT-built torch extension, explicit backends, no silent fallback

- Native kernels build with `torch.utils.cpp_extension.load` (ninja) on first use, keyed by source hash,
  so one Python package serves both CPU-only installs (import works, CUDA ops raise) and GPU nodes
  without a separate wheel per arch. `TORCH_CUDA_ARCH_LIST` defaults to the running device.
- Standalone microbenchmarks (`csrc/microbench`) are plain CUDA executables built by CMake: they measure
  hardware behaviour without PyTorch's allocator/dispatcher in the way.
- Every op takes `backend=`; `last_backend()` exposes what ran. Unsupported inputs raise; nothing is
  rerouted to PyTorch under a custom-kernel label.
