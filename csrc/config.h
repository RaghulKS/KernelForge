// Runtime knobs shared between bindings.cpp (host-only) and the .cu files. Plain C++ so both can include it.
#pragma once

namespace kf {

// Normalization / softmax vectorized path (128-bit loads, row cached in registers).
//   0  -> disabled: always use the scalar kernels (the pre-optimization baseline; also the fallback used for
//         unaligned pointers, hidden % (16/sizeof(T)) != 0, and rows too wide to cache in registers)
//   n>0 -> enabled, with at least n 16-byte vectors per thread (fewer, fatter threads as n grows).
// Default 1. Diagnostic knob (ext().set_norm_vec(n)): used by tests to cover the fallback on aligned inputs and
// by the benchmark to compare scalar vs vector in one process.
inline int g_norm_vec_min_items = 1;

}  // namespace kf
