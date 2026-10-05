cmake_minimum_required(VERSION 3.24)
project(cuda_matmul LANGUAGES CXX CUDA)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(matmul_bench main.cu matmul.cu)
target_compile_features(matmul_bench PRIVATE cxx_std_14 cuda_std_14)
target_compile_options(matmul_bench PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;--ptxas-options=-v>)
target_link_libraries(matmul_bench PRIVATE CUDA::cublas)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME smoke
    COMMAND matmul_bench --m 256 --n 257 --k 259 --repeat 2 --warmup 1)
  set_tests_properties(smoke PROPERTIES LABELS "gpu")
endif()
