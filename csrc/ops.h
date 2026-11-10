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

// normalization/  -- reduce over the last dim of a contiguous (..., N) tensor; fp32 statistics
at::Tensor softmax(const at::Tensor& x);
