# Standalone CUDA microbenchmarks (no PyTorch). Build:
#   cmake -S csrc/microbench -B build/microbench -DCMAKE_BUILD_TYPE=Release [-DCMAKE_CUDA_ARCHITECTURES=80]
#   cmake --build build/microbench -j8
# Every executable prints one JSON object per measurement line on stdout (logs on stderr); see bench_common.cuh.
cmake_minimum_required(VERSION 3.18)

# Default arch: Ada (sm_89, L40S). Override with -DCMAKE_CUDA_ARCHITECTURES=... or the CUDAARCHS env var
# (e.g. 70 for V100, 80 for A100). Must be decided before project() enables the CUDA language.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

project(kernelforge_microbench LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(KF_BENCHES devinfo vector_add copy strided coalescing reductions launch_overhead transfers pipeline)
foreach(b ${KF_BENCHES})
  add_executable(${b} ${b}.cu)
  # -O3 comes from CMAKE_CUDA_FLAGS_RELEASE; -lineinfo keeps source correlation for Nsight Compute.
  target_compile_options(${b} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  # nvtx3 is header-only (needs libdl at runtime for tool injection); no extra link library.
  target_link_libraries(${b} PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
endforeach()
