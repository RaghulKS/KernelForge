// Python bindings for the native CUDA operators. Every op validates its inputs, installs a device
// guard for the input's device, launches on PyTorch's *current* stream (no implicit device
// synchronization), and checks the launch.
#include "config.h"
#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "KernelForge native CUDA kernels";
  m.def("matmul_naive", &matmul_naive, "naive GEMM (one thread per output)");
  m.def("matmul_tiled", &matmul_tiled, "shared-memory tiled GEMM (tile 16 or 32)", py::arg("a"), py::arg("b"),
        py::arg("tile") = 32);
  m.def("matmul_regblock", &matmul_regblock, "register-blocked GEMM (128x128x8 block, 8x8 thread tile)");
  m.def("matmul_wmma", &matmul_wmma, "Tensor Core (wmma) GEMM, fp16/bf16 in, fp32 accumulate");

  m.def("matmul_wmma_pipe", &matmul_wmma_pipe,
        "pipelined Tensor Core GEMM (cp.async multi-stage, sm_80+), fp16/bf16 in, fp32 accumulate", py::arg("a"),
        py::arg("b"), py::arg("stages") = 0);

  m.def("matmul_mma_pipe", &matmul_mma_pipe,
        "ldmatrix + mma.sync Tensor Core GEMM (swizzled smem, cp.async pipeline, 2 blocks/SM; sm_80+), fp16/bf16",
        py::arg("a"), py::arg("b"), py::arg("stages") = 0);

  m.def("softmax", &softmax, "last-dim softmax (warp-per-row for N<=1024, block-per-row otherwise)");
  m.def("layer_norm", &layer_norm, "LayerNorm over the last dim", py::arg("x"), py::arg("weight") = py::none(),
        py::arg("bias") = py::none(), py::arg("eps") = 1e-5);
  m.def("add_layer_norm", &add_layer_norm, "fused (x + residual) -> LayerNorm; returns (y, h)", py::arg("x"),
        py::arg("residual"), py::arg("weight") = py::none(), py::arg("bias") = py::none(), py::arg("eps") = 1e-5);
  m.def("rms_norm", &rms_norm, "RMSNorm over the last dim; returns (y, rstd)", py::arg("x"),
        py::arg("weight") = py::none(), py::arg("eps") = 1e-6);
  m.def("add_rms_norm", &add_rms_norm, "fused (x + residual) -> RMSNorm; returns (y, h)", py::arg("x"),
        py::arg("residual"), py::arg("weight") = py::none(), py::arg("eps") = 1e-6);
  m.def("rms_norm_backward", &rms_norm_backward, "RMSNorm backward; returns (dx, dw), dw reduced in fp32",
        py::arg("dy"), py::arg("x"), py::arg("weight"), py::arg("rstd"));

  m.def("set_norm_vec", [](int min_items) { kf::g_norm_vec_min_items = min_items; },
        "diagnostic: 0 = scalar softmax/norm kernels only (pre-optimization baseline), n>0 = vectorized path with at "
        "least n 16-byte vectors per thread (default 1)",
        py::arg("min_items"));
  m.def("get_norm_vec", [] { return kf::g_norm_vec_min_items; });
  m.def("occupancy_report", &occupancy_report,
        "theoretical occupancy (CUDA occupancy API, not achieved occupancy) of every launchable kernel instance");

  m.def("attention", &attention, "tiled online-softmax attention forward (CUDA cores)", py::arg("q"), py::arg("k"),
        py::arg("v"), py::arg("causal"), py::arg("scale"));
  m.def("attention_wmma", &attention_wmma, "Tensor Core attention forward (fp16/bf16)", py::arg("q"), py::arg("k"),
        py::arg("v"), py::arg("causal"), py::arg("scale"));
}
