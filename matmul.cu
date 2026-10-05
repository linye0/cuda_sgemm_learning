#include <cuda_runtime.h>
#include <cuda_pipeline.h> // 必须包含这个头文件才能用 pipeline 原语
#include <cublas_v2.h> // [新增] 必须包含这个
#include <stdio.h>
#include <vector>
#include <mma.h>
#include "matmul.h"

#define SHARED_MEM_BLOCK_SIZE 32
#define BLOCK_SIZE 128
#define THREAD_TILE 8
#define BK 8 // BK的计算：BK = 4*BLOCK_SIZE / THREAD_TILE^2
// Tensor Core 形状 (Ampere TF32)
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 8
// Warp Tile 大小 (每个 Warp 负责的区域)
#define WARP_M 64
#define WARP_N 32

using namespace nvcuda;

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
    // Shared Memory Kernel就是先把一整块数据搬运到shared_mem里面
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
    // 第一步：把A矩阵的数据和B矩阵的数据从HBM联合搬运到shared_memory里面（使用float4和warp的特性）
    // 第二步：每个thread取用shared_memory里面的数据到register里面，然后使用register的数据（复用），计算自己负责的子块（通过分别取A的一列和B的一行进行外积，把结果相加起来得到）
    // 第三步: 回填结果
    __shared__ float Ads[BLOCK_SIZE][BK];
    __shared__ float Bds[BK][BLOCK_SIZE];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int bx = blockIdx.x; int by = blockIdx.y;
    int tid = ty * blockDim.x + tx;

    int threads_per_row_A = BK / 4;
    int load_a_row = tid / threads_per_row_A;
    int load_a_col = (tid % threads_per_row_A) * 4;

    int threads_per_row_B = BLOCK_SIZE / 4;
    int load_b_row = tid / threads_per_row_B;
    int load_b_col = (tid % threads_per_row_B) * 4;

    const float* A_ptr = A + (by * BLOCK_SIZE * K);
    const float* B_ptr = B + (bx * BLOCK_SIZE);

    float val[THREAD_TILE][THREAD_TILE] = {0.0};
    float reg_a[THREAD_TILE], reg_b[THREAD_TILE];

    for (int p = 0; p < K; p += BK) {
        // 直接读取 float4，不再检查对齐，因为 Padding 保证了对齐
        *reinterpret_cast<float4*>(&Ads[load_a_row][load_a_col]) = 
            *reinterpret_cast<const float4*>(&A_ptr[load_a_row * K + (load_a_col + p)]);

        *reinterpret_cast<float4*>(&Bds[load_b_row][load_b_col]) = 
            *reinterpret_cast<const float4*>(&B_ptr[(p + load_b_row) * N + load_b_col]);
        
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            for (int i = 0; i < THREAD_TILE; ++i) reg_a[i] = Ads[ty * THREAD_TILE + i][k];
            for (int j = 0; j < THREAD_TILE; ++j) reg_b[j] = Bds[k][tx * THREAD_TILE + j];
            for (int i = 0; i < THREAD_TILE; ++i) {
                for (int j = 0; j < THREAD_TILE; ++j) val[i][j] += reg_a[i] * reg_b[j];
            }
        }
        __syncthreads();
    }

    int global_c_row = by * BLOCK_SIZE + ty * THREAD_TILE; 
    int global_c_col = bx * BLOCK_SIZE + tx * THREAD_TILE;
    for (int i = 0; i < THREAD_TILE; ++i) {
        for (int j = 0; j < THREAD_TILE; ++j) {
            C[(global_c_row + i) * N + (global_c_col + j)] = val[i][j]; 
        }
    }
}

template<int BS, int DEPTH, int TT>
__device__ void load_tile_async(const float* A, const float* B, float Ads[2][BS][DEPTH], float Bds[2][DEPTH][BS],
                               int M, int N, int K, int stage, int offset_k, int tx, int ty, int bx, int by) {
    int tid = tx + ty * blockDim.x;

    // Load A: 直接 cp.async，Padding 保证了不会越界且地址对齐
    int load_row_a = tid / (DEPTH / 4);
    int load_col_a = (tid % (DEPTH / 4)) * 4;
    __pipeline_memcpy_async(&Ads[stage][load_row_a][load_col_a], &A[(by * BS + load_row_a) * K + (offset_k + load_col_a)], 16);

    // Load B: 同理
    int load_row_b = tid / (BS / 4);
    int load_col_b = (tid % (BS / 4)) * 4;
    __pipeline_memcpy_async(&Bds[stage][load_row_b][load_col_b], &B[(offset_k + load_row_b) * N + (bx * BS + load_col_b)], 16);
}

// 4. double buffer kernel
template<int BS, int DEPTH, int TT>
__global__ void matmul_double_buffer_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float Ads[2][BS][DEPTH];
    __shared__ float Bds[2][DEPTH][BS];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int bx = blockIdx.x; int by = blockIdx.y;

    float val[TT][TT] = {0.0};
    float reg_a[TT] = {0.0};
    float reg_b[TT] = {0.0};

    int write_stage = 0;
    int read_stage = 0;

    // 预取第 0 个 Tile

    load_tile_async<BS, DEPTH, TT>(A, B, Ads, Bds, M, N, K, write_stage, 0, tx, ty, bx, by);

    __pipeline_commit();

    write_stage ^= 1;

    // Main Loop
    // 因为第一批读取已经在上面提交了，所以k的循环少一次
    for (int k = 0; k < K - DEPTH; k += DEPTH) {
        load_tile_async<BS, DEPTH, TT>(A, B, Ads, Bds, M, N, K, write_stage, k + DEPTH, tx, ty, bx, by);

        __pipeline_commit();

        __pipeline_wait_prior(1);

        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < DEPTH; ++k_step) {
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                reg_a[i] = Ads[read_stage][ty * TT + i][k_step];
            }
            #pragma unroll
            for (int j = 0; j < TT; ++j) {
                reg_b[j] = Bds[read_stage][k_step][tx * TT + j];
            }
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                for (int j = 0; j < TT; ++j) {
                    val[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }

        __syncthreads();

        write_stage ^= 1;
        read_stage  ^= 1;
    }

    // 处理最后一块
    // 此时 global memory 的搬运已经全部发出了。
    // 我们只需要等待最后一批任务 (wait_prior 0) 完成
    __pipeline_wait_prior(0);
    __syncthreads();

    #pragma unroll
    for (int k_step = 0; k_step < DEPTH; ++k_step) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) {
            reg_a[i] = Ads[read_stage][ty * TT + i][k_step];
        }
        #pragma unroll
        for (int j = 0; j < TT; ++j) {
            reg_b[j] = Bds[read_stage][k_step][tx * TT + j];
        }
        #pragma unroll
        for (int i = 0; i < TT; ++i) {
            for (int j = 0; j < TT; ++j) {
                val[i][j] += reg_a[i] * reg_b[j];
            }
        }
    }

    // Write Back
    int global_c_row = by * BS + ty * TT;
    int global_c_col = bx * BS + tx * TT;

    #pragma unroll
    for (int i = 0; i < TT; ++i) {
        #pragma unroll
        for (int j = 0; j < TT; ++j) {
            int current_row = global_c_row + i;
            int current_col = global_c_col + j;
            if (current_row < M && current_col < N) {
                C[current_row * N + current_col] = val[i][j];
            }
        }
    }
}

// 5. Tensor Core WMMA Kernel (Padding 极简版)
// 前提：传入的 M, N, K 必须是 16 的倍数 (实际上我们会Pad到128)
// 且地址必须对齐。
__global__ void matmul_double_buffer_wmma_padding_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    // 1. Shared Memory
    __shared__ alignas(16) float Ads[2][BLOCK_SIZE][BK];
    __shared__ alignas(16) float Bds[2][BK][BLOCK_SIZE];

    int tx = threadIdx.x; 
    int ty = threadIdx.y;
    int bx = blockIdx.x; 
    int by = blockIdx.y;
    
    int tid = ty * blockDim.x + tx; 
    int warp_id = tid / 32;          
    int warp_row = warp_id / 4;      
    int warp_col = warp_id % 4;      

    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> frag_a[4];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> frag_b[2];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_acc[4][2];

    #pragma unroll
    for(int i=0; i<4; ++i) {
        #pragma unroll
        for(int j=0; j<2; ++j) wmma::fill_fragment(frag_acc[i][j], 0.0f);
    }

    int write_stage = 0;
    int read_stage = 0;
    
    auto load_tile_simple = [&](int stage, int k_offset) {
        // Load A (Row Major)
        int t_per_row_A = BK / 4;
        int row_a = tid / t_per_row_A;
        int col_a = (tid % t_per_row_A) * 4;
        
        int g_row_a = by * BLOCK_SIZE + row_a;
        int g_col_a = k_offset + col_a;
        
        // 既然 Pad 过了，这里只需要简单的边界检查，甚至如果 Grid 也是 Pad 好的，连边界检查都不用
        // 但为了保险，还是保留基础边界检查
        if (g_row_a < M && g_col_a < K) {
            __pipeline_memcpy_async(&Ads[stage][row_a][col_a], &A[g_row_a * K + g_col_a], 16);
        } else {
            // Padding 区域补0
            float4 zero = {0,0,0,0};
            *reinterpret_cast<float4*>(&Ads[stage][row_a][col_a]) = zero;
        }

        // Load B (Row Major)
        int t_per_row_B = BLOCK_SIZE / 4;
        int row_b = tid / t_per_row_B;
        int col_b = (tid % t_per_row_B) * 4;

        int g_row_b = k_offset + row_b;
        int g_col_b = bx * BLOCK_SIZE + col_b;

        if (g_row_b < K && g_col_b < N) {
            __pipeline_memcpy_async(&Bds[stage][row_b][col_b], &B[g_row_b * N + g_col_b], 16);
        } else {
            float4 zero = {0,0,0,0};
            *reinterpret_cast<float4*>(&Bds[stage][row_b][col_b]) = zero;
        }
    };

    // Prologue
    load_tile_simple(write_stage, 0);
    __pipeline_commit();
    write_stage ^= 1;

    // Main Loop
    for (int k = 0; k < K - BK; k += BK) {
        load_tile_simple(write_stage, k + BK);
        __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();

        #pragma unroll
        for(int i=0; i<4; ++i) {
            int row_a = warp_row * WARP_M + i * WMMA_M;
            wmma::load_matrix_sync(frag_a[i], &Ads[read_stage][row_a][0], BK);
        }
        #pragma unroll
        for(int j=0; j<2; ++j) {
            int col_b = warp_col * WARP_N + j * WMMA_N;
            wmma::load_matrix_sync(frag_b[j], &Bds[read_stage][0][col_b], BLOCK_SIZE);
        }
        #pragma unroll
        for(int i=0; i<4; ++i) {
            #pragma unroll
            for(int j=0; j<2; ++j) {
                wmma::mma_sync(frag_acc[i][j], frag_a[i], frag_b[j], frag_acc[i][j]);
            }
        }
        __syncthreads();
        write_stage ^= 1;
        read_stage  ^= 1;
    }

    // Epilogue
    __pipeline_wait_prior(0);
    __syncthreads();

    #pragma unroll
    for(int i=0; i<4; ++i) {
        int row_a = warp_row * WARP_M + i * WMMA_M;
        wmma::load_matrix_sync(frag_a[i], &Ads[read_stage][row_a][0], BK);
    }
    #pragma unroll
    for(int j=0; j<2; ++j) {
        int col_b = warp_col * WARP_N + j * WMMA_N;
        wmma::load_matrix_sync(frag_b[j], &Bds[read_stage][0][col_b], BLOCK_SIZE);
    }
    #pragma unroll
    for(int i=0; i<4; ++i) {
        #pragma unroll
        for(int j=0; j<2; ++j) {
            wmma::mma_sync(frag_acc[i][j], frag_a[i], frag_b[j], frag_acc[i][j]);
        }
    }

    int global_c_row = by * BLOCK_SIZE + warp_row * WARP_M;
    int global_c_col = bx * BLOCK_SIZE + warp_col * WARP_N;

    #pragma unroll
    for(int i=0; i<4; ++i) {
        #pragma unroll
        for(int j=0; j<2; ++j) {
            int current_row = global_c_row + i * WMMA_M;
            int current_col = global_c_col + j * WMMA_N;
            float* dst_ptr = C + current_row * N + current_col;

            // 因为 N 已经是对齐的，且地址是对齐的，这里只需要判断范围
            if (current_row < M && current_col < N) {
                wmma::store_matrix_sync(dst_ptr, frag_acc[i][j], N, wmma::mem_row_major);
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

// Compile-time variants retain the same loading and double-buffer algorithm.
// BS是一个Block负责的范围（block_size)，depth是每次读取到shared里面矩阵的深度（读取一个BS*DEPTH的矩阵），TT是一个thread负责的计算范围
template<int BS, int DEPTH, int TT>
void launch_double_buffer(const float* A, const float* B, float* C, int M, int N, int K) {
    static_assert(BS > 0 && DEPTH > 0 && TT > 0, "Tile sizes must be positive");
    static_assert(BS % TT == 0, "Thread tiles must cover the block exactly");
    static_assert(BS % 4 == 0 && DEPTH % 4 == 0, "float4 loads require multiples of four");
    static_assert(4 * (BS / TT) * (BS / TT) == BS * DEPTH,
                  "Each thread must load exactly one float4 per input tile");
    static_assert((BS / TT) * (BS / TT) <= 1024, "Too many threads per block");
    static_assert(128 % BS == 0 && 128 % DEPTH == 0,
                  "Tile sizes must divide the benchmark's 128-element padding");
    static_assert(16 * BS * DEPTH <= 48 * 1024,
                  "Variants use the default shared-memory limit");
    dim3 block(BS / TT, BS / TT);
    dim3 grid((N + BS - 1) / BS, (M + BS - 1) / BS);
    matmul_double_buffer_kernel<BS, DEPTH, TT><<<grid, block>>>(A, B, C, M, N, K);
}

void launch_double_buffer_wmma(const float* A, const float* B, float* C, int M, int N, int K) {
    // 此时 M, N 已经是 128 的倍数了，直接整除即可
    dim3 block(256); 
    dim3 grid(N / 128, M / 128);
    
    // 调用那个极简版 Kernel
    matmul_double_buffer_wmma_padding_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

// Launcher for cuBLAS
void launch_cublas(cublasHandle_t handle, const float *A, const float *B, float *C, int M, int N, int K) {
    float alpha = 1.0f; float beta = 0.0f;
    // 直接使用传入的 handle
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, N, A, K, &beta, C, N);
}

// =========================================================
// 核心：注册列表
// =========================================================
std::vector<KernelInfo> get_kernels() {
    std::vector<KernelInfo> kernels;
    
    // Keep the complete optimization ladder visible to the benchmark CLI.
    kernels.push_back({launch_naive, "00_Naive"});
    kernels.push_back({launch_shared_mem, "01_Shared_Memory"});
    kernels.push_back({launch_thread_tiling, "02_Thread_Tiling"});
    kernels.push_back({launch_double_buffer<128, 8, 8>, "DB_BS128_BK8_TT8"});
    kernels.push_back({launch_double_buffer<64, 16, 4>, "DB_BS64_BK16_TT4"});
    kernels.push_back({launch_double_buffer<64, 4, 8>, "DB_BS64_BK4_TT8"});
    kernels.push_back({launch_double_buffer<32, 8, 4>, "DB_BS32_BK8_TT4"});
    kernels.push_back({launch_double_buffer_wmma, "04_TensorCore_WMMA"});
    // kernels.push_back({launch_register_tiling, "02_Reg_Tiling"});
    
    return kernels;
}
