#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>
#include "matmul.h"

#define BLOCK_SIZE 16

// =========================================================
// Kernel 实现部分 (你的 Kernel 代码放在这里)
// =========================================================

// 1. Naive Kernel
__global__ void matmul_naive_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float val = 0.0f;
        for (int i = 0; i < K; ++i) {
            val += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = val;
    }
}

// 2. Shared Memory Kernel
__global__ void matmul_shared_mem_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float Ads[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bds[BLOCK_SIZE][BLOCK_SIZE];
    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int row = by * BLOCK_SIZE + ty;
    int col = bx * BLOCK_SIZE + tx;
    float val = 0;
    
    for (int p = 0; p < K; p += BLOCK_SIZE) {
        if (row < M && (p + tx) < K) Ads[ty][tx] = A[row * K + (p + tx)];
        else Ads[ty][tx] = 0.0f;

        if (col < N && (p + ty) < N) Bds[ty][tx] = B[(p + ty) * N + col];
        else Bds[ty][tx] = 0.0f;

        __syncthreads();
        for (int k = 0; k < BLOCK_SIZE; ++k) val += Ads[ty][k] * Bds[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = val;
}

// =========================================================
// Launcher 包装器部分 (分别实现)
// =========================================================

// Launcher for Naive
void launch_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_naive_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

// Launcher for Shared Memory
void launch_shared_mem(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_shared_mem_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

// Launcher for cuBLAS
void launch_cublas(const float *A, const float *B, float *C, int M, int N, int K) {
    cublasHandle_t handle;
    cublasCreate(&handle);

    cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);

    float alpha = 1.0f; float beta = 0.0f;
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
    cublasDestroy(handle);
}

// =========================================================
// 核心：注册列表
// =========================================================
std::vector<KernelInfo> get_kernels() {
    std::vector<KernelInfo> kernels;
    
    // 在这里添加你想要测试的 Kernel
    kernels.push_back({launch_naive,      "00_Naive"});
    kernels.push_back({launch_shared_mem, "01_Shared_Mem"});
    
    // 未来你可以加：
    // kernels.push_back({launch_register_tiling, "02_Reg_Tiling"});
    
    return kernels;
}