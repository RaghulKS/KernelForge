// Host-side declarations of every native op (implemented in the .cu files). Plain C++ so that
// bindings.cpp does not need the CUDA device headers.
#pragma once
#include <torch/extension.h>

#include <tuple>

// matmul/  -- A:(M,K) or (B,M,K), B:(K,N) or (B,K,N); fp32/fp16/bf16 in, same dtype out, fp32 accumulate
at::Tensor matmul_naive(const at::Tensor& a, const at::Tensor& b);
at::Tensor matmul_tiled(const at::Tensor& a, const at::Tensor& b, int64_t tile);  // tile in {16, 32}
at::Tensor matmul_regblock(const at::Tensor& a, const at::Tensor& b);
at::Tensor matmul_wmma(const at::Tensor& a, const at::Tensor& b);  // fp16/bf16 only (bf16: sm_80+)
// wmma + multi-stage cp.async pipeline (sm_80+, fp16/bf16). stages: 0 = default (3); 2/4 = tuning instances.
at::Tensor matmul_wmma_pipe(const at::Tensor& a, const at::Tensor& b, int64_t stages);
// ldmatrix + mma.sync PTX Tensor Core GEMM, swizzled padding-free smem, 3-stage cp.async, 2 blocks/SM (sm_80+, fp16/bf16)
at::Tensor matmul_mma_pipe(const at::Tensor& a, const at::Tensor& b, int64_t stages);

// normalization/  -- reduce over the last dim of a contiguous (..., N) tensor; fp32 statistics
at::Tensor softmax(const at::Tensor& x);
at::Tensor layer_norm(const at::Tensor& x, const c10::optional<at::Tensor>& weight,
                      const c10::optional<at::Tensor>& bias, double eps);
// returns (layer_norm(h), h) with h = x + residual stored in the input dtype
std::tuple<at::Tensor, at::Tensor> add_layer_norm(const at::Tensor& x, const at::Tensor& residual,
                                                  const c10::optional<at::Tensor>& weight,
                                                  const c10::optional<at::Tensor>& bias, double eps);
// returns (y, rstd) with rstd fp32 of shape x.shape[:-1]
std::tuple<at::Tensor, at::Tensor> rms_norm(const at::Tensor& x, const c10::optional<at::Tensor>& weight, double eps);
// returns (rms_norm(h), h) with h = x + residual stored in the input dtype
std::tuple<at::Tensor, at::Tensor> add_rms_norm(const at::Tensor& x, const at::Tensor& residual,
                                                const c10::optional<at::Tensor>& weight, double eps);
// returns (dx, dw); dw is None when weight is None. dw is reduced over rows in fp32 (no atomics).
std::tuple<at::Tensor, c10::optional<at::Tensor>> rms_norm_backward(const at::Tensor& dy, const at::Tensor& x,
                                                                    const c10::optional<at::Tensor>& weight,
                                                                    const at::Tensor& rstd);

// attention/  -- q,k,v:(B,H,N,D) contiguous, D in {32,64,128}; tiled online-softmax forward on CUDA cores
at::Tensor attention(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal, double scale);
// same contract, Tensor Core (wmma) QK^T and PV; fp16/bf16 only (bf16: sm_80+)
at::Tensor attention_wmma(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, bool causal, double scale);

// occupancy.cu -- theoretical occupancy (CUDA occupancy API) of every kernel instance the ops can launch
py::list occupancy_report();
