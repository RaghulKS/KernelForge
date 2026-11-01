// Host-side declarations of every native op (implemented in the .cu files). Plain C++ so that
// bindings.cpp does not need the CUDA device headers.
#pragma once
#include <torch/extension.h>

// matmul/  -- A:(M,K) or (B,M,K), B:(K,N) or (B,K,N); fp32/fp16/bf16 in, same dtype out, fp32 accumulate
at::Tensor matmul_naive(const at::Tensor& a, const at::Tensor& b);
