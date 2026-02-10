#include <cuda_runtime.h>
#include <stdio.h>
#include <vector>
#include "matmul.h"

#define SHARED_MEM_BLOCK_SIZE 32
#define BLOCK_SIZE 128
#define THREAD_TILE 8
#define BK 8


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
    __shared__ float Ads[SHARED_MEM_BLOCK_SIZE][SHARED_MEM_BLOCK_SIZE];
    __shared__ float Bds[SHARED_MEM_BLOCK_SIZE][SHARED_MEM_BLOCK_SIZE];
    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;
    int row = by * SHARED_MEM_BLOCK_SIZE + ty;
    int col = bx * SHARED_MEM_BLOCK_SIZE + tx;
    float val = 0;
    
    for (int p = 0; p < K; p += SHARED_MEM_BLOCK_SIZE) {
        if (row < M && (p + tx) < K) Ads[ty][tx] = A[row * K + (p + tx)];
        else Ads[ty][tx] = 0.0f;

        if (col < N && (p + ty) < K) Bds[ty][tx] = B[(p + ty) * N + col];
        else Bds[ty][tx] = 0.0f;

        __syncthreads();
        for (int k = 0; k < SHARED_MEM_BLOCK_SIZE; ++k) val += Ads[ty][k] * Bds[k][tx];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = val;
}

// 3. Thread_tile Kernel
__global__ void matmul_thread_tiling_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float Ads[BLOCK_SIZE][BK];
    __shared__ float Bds[BK][BLOCK_SIZE];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int bx = blockIdx.x; int by = blockIdx.y;
    int tid = ty * blockDim.x + tx;

    int load_a_row = tid / 2;
    int load_a_col = (tid % 2) * 4;

    int threads_per_row_B = BLOCK_SIZE / 4;
    int load_b_row = tid / threads_per_row_B;
    int load_b_col = (tid % threads_per_row_B) * 4;

    const float* A_ptr = A + (blockIdx.y * BLOCK_SIZE * K);
    const float* B_ptr = B + (BLOCK_SIZE * blockIdx.x);

    float val[THREAD_TILE][THREAD_TILE] = {0.0};
    float reg_a[THREAD_TILE] = {0.0};
    float reg_b[THREAD_TILE] = {0.0};

    for (int p = 0; p < K; p += 8) {
        // ==============================================================
        // 1. 加载 A 矩阵分块 (Load A Tile)
        // ==============================================================
        float4 val_a = {0.0f, 0.0f, 0.0f, 0.0f};
        
        int global_a_row = by * BLOCK_SIZE + load_a_row;
        int global_a_col = load_a_col + p;
        int a_index      = load_a_row * K + (load_a_col + p); // 相对 A_ptr 的索引

        if (global_a_row < M && global_a_col < K) {
            // [修复] 增加 (a_index % 4 == 0) 对齐检查
            // 只有当：1.不越界 2.地址是16字节对齐 时，才用 float4
            if (global_a_col + 4 <= K && (a_index % 4 == 0)) {
                val_a = *reinterpret_cast<const float4*>(&A_ptr[a_index]);
            } 
            else {
                // 退化为标量读取（标量读取没有16字节对齐要求，只要4字节对齐即可，float原生就是4字节）
                val_a.x = A_ptr[a_index];
                if (global_a_col + 1 < K) val_a.y = A_ptr[a_index + 1];
                if (global_a_col + 2 < K) val_a.z = A_ptr[a_index + 2];
                if (global_a_col + 3 < K) val_a.w = A_ptr[a_index + 3];
            }
        }

        // ==============================================================
        // 2. 加载 B 矩阵分块 (Load B Tile)
        // ==============================================================
        float4 val_b = {0.0f, 0.0f, 0.0f, 0.0f};

        int global_b_row = p + load_b_row;
        int global_b_col = bx * BLOCK_SIZE + load_b_col;
        int b_index      = (p + load_b_row) * N + load_b_col; // 相对 B_ptr 的索引

        if (global_b_row < K && global_b_col < N) {
            // [修复] 增加 (b_index % 4 == 0) 对齐检查
            // 当 N 为奇数时，跨行后的 b_index 很可能无法被 4 整除
            if (global_b_col + 4 <= N && (b_index % 4 == 0)) {
                val_b = *reinterpret_cast<const float4*>(&B_ptr[b_index]);
            } 
            else {
                // 退化为标量读取
                val_b.x = B_ptr[b_index];
                // 注意：这里手动偏移时，要重新计算索引，确保正确性
                // 简单起见，利用连续性直接 +1, +2, +3
                if (global_b_col + 1 < N) val_b.y = B_ptr[b_index + 1];
                if (global_b_col + 2 < N) val_b.z = B_ptr[b_index + 2];
                if (global_b_col + 3 < N) val_b.w = B_ptr[b_index + 3];
            }
        }

        // 把合并读取的float4重新拆分到Ads和Bds当中
        Ads[load_a_row][load_a_col] = val_a.x;
        Ads[load_a_row][load_a_col + 1] = val_a.y;
        Ads[load_a_row][load_a_col + 2] = val_a.z;
        Ads[load_a_row][load_a_col + 3] = val_a.w;

        Bds[load_b_row][load_b_col] = val_b.x;
        Bds[load_b_row][load_b_col + 1] = val_b.y;
        Bds[load_b_row][load_b_col + 2] = val_b.z;
        Bds[load_b_row][load_b_col + 3] = val_b.w;
        
        __syncthreads();

        // 用shared_mem里面的数据进行计算
        #pragma unroll
        for (int k = 0; k < THREAD_TILE; ++k) {
            for (int i = 0; i < THREAD_TILE; ++i) {
                reg_a[i] = Ads[ty * THREAD_TILE + i][k];
            }
            for (int j = 0; j < THREAD_TILE; ++j) {
                reg_b[j] = Bds[k][tx * THREAD_TILE + j];
            }
            for (int i = 0; i < THREAD_TILE; ++i) {
                for (int j = 0; j < THREAD_TILE; ++j) {
                    val[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }

        __syncthreads();
    }

    // 1. 计算当前线程负责的 C 子块的全局左上角坐标
    int global_c_row = by * BLOCK_SIZE + ty * THREAD_TILE; 
    int global_c_col = bx * BLOCK_SIZE + tx * THREAD_TILE;

    // 2. 将 8x8 的寄存器结果写回 C
    for (int i = 0; i < THREAD_TILE; ++i) {
        for (int j = 0; j < THREAD_TILE; ++j) {
            
            int current_row = global_c_row + i;
            int current_col = global_c_col + j;

            if (current_row < M && current_col < N) {
                C[current_row * N + current_col] = val[i][j]; 
            }
        }
    }
}

// =========================================================
// Launcher 包装器部分 (分别实现)
// =========================================================

// Launcher for Naive
void launch_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(32, 32);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_naive_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

// Launcher for Shared Memory
void launch_shared_mem(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(SHARED_MEM_BLOCK_SIZE, SHARED_MEM_BLOCK_SIZE);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_shared_mem_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

// Launcher for Tiled thread
void launch_thread_tiling(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BLOCK_SIZE / THREAD_TILE, BLOCK_SIZE / THREAD_TILE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);
    matmul_thread_tiling_kernel<<<grid, block>>>(A, B, C, M, N, K);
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
    kernels.push_back({launch_thread_tiling, "02_Thread_Tiling"});
    
    // 未来你可以加：
    // kernels.push_back({launch_register_tiling, "02_Reg_Tiling"});
    
    return kernels;
}