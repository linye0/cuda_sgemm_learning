#ifndef MATMUL_H
#define MATMUL_H

#include <vector>
#include <string>
#include <cublas_v2.h>

// 1. 定义统一的函数指针类型
typedef void (*MatmulFunc)(const float*, const float*, float*, int, int, int);

// 2. 定义结构体：包含函数指针 + 内核名称
struct KernelInfo {
    MatmulFunc func;
    std::string name;
};

// 3. 声明获取所有内核列表的函数
std::vector<KernelInfo> get_kernels();

// 4. 声明 cuBLAS 包装器 (作为基准)
void launch_cublas(cublasHandle_t handle, const float *A, const float *B, float *C, int M, int N, int K);

#endif