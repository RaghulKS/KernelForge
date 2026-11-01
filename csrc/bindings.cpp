// Python bindings for the native CUDA operators. Every op validates its inputs, installs a device
// guard for the input's device, launches on PyTorch's *current* stream (no implicit device
// synchronization), and checks the launch.
#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "KernelForge native CUDA kernels";
  m.def("matmul_naive", &matmul_naive, "naive GEMM (one thread per output)");
}
