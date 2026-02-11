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

    int threads_per_row_A = BK / 4;
    int load_a_row = tid / threads_per_row_A;
    int load_a_col = (tid % threads_per_row_A) * 4;

    int threads_per_row_B = BLOCK_SIZE / 4;
    int load_b_row = tid / threads_per_row_B;
    int load_b_col = (tid % threads_per_row_B) * 4;

    const float* A_ptr = A + (blockIdx.y * BLOCK_SIZE * K);
    const float* B_ptr = B + (BLOCK_SIZE * blockIdx.x);

    float val[THREAD_TILE][THREAD_TILE] = {0.0};
    float reg_a[THREAD_TILE] = {0.0};
    float reg_b[THREAD_TILE] = {0.0};

    for (int p = 0; p < K; p += BK) {
        // ==============================================================
        // 1. 加载 A 矩阵分块 (Load A Tile)
        // ==============================================================
        float4 val_a = {0.0f, 0.0f, 0.0f, 0.0f};
        
        int global_a_row = by * BLOCK_SIZE + load_a_row;
        int global_a_col = load_a_col + p;
        int a_index      = load_a_row * K + (load_a_col + p); // 相对 A_ptr 的索引

        if (global_a_row < M && global_a_col < K) {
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
            // 当 N 为奇数时，跨行后的 b_index 很可能无法被 4 整除
            if (global_b_col + 4 <= N && (b_index % 4 == 0)) {
                val_b = *reinterpret_cast<const float4*>(&B_ptr[b_index]);
            } 
            else {
                // 退化为标量读取
                val_b.x = B_ptr[b_index];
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

__device__ void load_tile_async(
    const float* __restrict__ A, 
    const float* __restrict__ B,
    float Ads[2][BLOCK_SIZE][BK], 
    float Bds[2][BK][BLOCK_SIZE],
    int M, int N, int K,
    int stage,          // 当前写入的 buffer下标 (0 or 1)
    int offset_k,       // 当前加载的 K 维度偏移量 (p)
    int tx, int ty, int bx, int by
) {
    int tid = tx + ty * blockDim.x;

    // load_row_a 和 load_col_a 是Ads内部的索引，B同理
    int threads_per_row_A = BK / 4;
    int load_row_a = tid / threads_per_row_A;
    int load_col_a = (tid % threads_per_row_A) * 4;

    // 计算A（源矩阵）的索引
    int global_a_row = by * BLOCK_SIZE + load_row_a;
    int global_a_col = load_col_a + offset_k;

    const float *src_A = &A[global_a_row * K + global_a_col];
    float *dst_A = &Ads[stage][load_row_a][load_col_a];

    // 检查是否越界和是否四字节对齐
    bool valid_A = (global_a_row < M) && (global_a_col + 4 <= K);
    bool align_A = (reinterpret_cast<uintptr_t>(src_A) % 16 == 0);

    if (valid_A && align_A) {
        // 从src异步拷贝四字节到dst
        __pipeline_memcpy_async(dst_A, src_A, 16);
    } else {
        float4 tmp = {0.0f, 0.0f, 0.0f, 0.0f};
        if (global_a_row < M) {
            if (global_a_col < K) tmp.x = A[global_a_row * K + global_a_col];
            if (global_a_col + 1 < K) tmp.y = A[global_a_row * K + global_a_col + 1];
            if (global_a_col + 2 < K) tmp.z = A[global_a_row * K + global_a_col + 2];
            if (global_a_col + 3 < K) tmp.w = A[global_a_row * K + global_a_col + 3];
        }
        // 写入 Shared Mem (直接写，不走 pipeline)
        *reinterpret_cast<float4*>(dst_A) = tmp;
    }

    // 同A
    int threads_per_row_B = BLOCK_SIZE / 4; // 32
    int load_b_row = tid / threads_per_row_B; // 0~7
    int load_b_col = (tid % threads_per_row_B) * 4; // 0~124 (step 4)

    int global_b_row = offset_k + load_b_row;
    int global_b_col = bx * BLOCK_SIZE + load_b_col;

    const float* src_B = &B[global_b_row * N + global_b_col];
    float* dst_B = &Bds[stage][load_b_row][load_b_col];

    bool valid_B = (global_b_row < K) && (global_b_col + 4 <= N);
    bool aligned_B = (reinterpret_cast<uintptr_t>(src_B) % 16 == 0);

    if (valid_B && aligned_B) {
        __pipeline_memcpy_async(dst_B, src_B, 16);
    } else {
        float4 tmp = {0.0f, 0.0f, 0.0f, 0.0f};
        if (global_b_col < N && global_b_row < K) {
             tmp.x = B[global_b_row * N + global_b_col];
             if (global_b_col + 1 < N) tmp.y = B[global_b_row * N + global_b_col + 1];
             if (global_b_col + 2 < N) tmp.z = B[global_b_row * N + global_b_col + 2];
             if (global_b_col + 3 < N) tmp.w = B[global_b_row * N + global_b_col + 3];
        }
        *reinterpret_cast<float4*>(dst_B) = tmp;
    }
}

// 4. double buffer kernel
__global__ void matmul_double_buffer_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float Ads[2][BLOCK_SIZE][BK];
    __shared__ float Bds[2][BK][BLOCK_SIZE];

    int tx = threadIdx.x; int ty = threadIdx.y;
    int bx = blockIdx.x; int by = blockIdx.y;

    float val[THREAD_TILE][THREAD_TILE] = {0.0};
    float reg_a[THREAD_TILE] = {0.0};
    float reg_b[THREAD_TILE] = {0.0};

    int write_stage = 0;
    int read_stage = 0;

    // -------------------------------------------------------
    // Prologue (序幕): 预取第 0 个 Tile
    // -------------------------------------------------------

    load_tile_async(A, B, Ads, Bds, M, N, K, write_stage, 0, tx, ty, bx, by);

    __pipeline_commit();

    write_stage ^= 1;

    // -------------------------------------------------------
    // Main Loop (主循环): 遍历 k = 0 到 K-BK
    // -------------------------------------------------------
    // 因为第一批读取已经在上面提交了，所以k的循环少一次
    for (int k = 0; k < K - BK; k += BK) {
        load_tile_async(A, B, Ads, Bds, M, N, K, write_stage, k + BK, tx, ty, bx, by);

        __pipeline_commit();

        __pipeline_wait_prior(1);

        __syncthreads();

        #pragma unroll
        for (int k_step = 0; k_step < BK; ++k_step) {
            #pragma unroll
            for (int i = 0; i < THREAD_TILE; ++i) {
                reg_a[i] = Ads[read_stage][ty * THREAD_TILE + i][k_step];
            }
            #pragma unroll
            for (int j = 0; j < THREAD_TILE; ++j) {
                reg_b[j] = Bds[read_stage][k_step][tx * THREAD_TILE + j];
            }
            #pragma unroll
            for (int i = 0; i < THREAD_TILE; ++i) {
                for (int j = 0; j < THREAD_TILE; ++j) {
                    val[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }

        __syncthreads();

        write_stage ^= 1;
        read_stage  ^= 1;
    }

    // -------------------------------------------------------
    // Epilogue (尾声): 处理最后一块
    // -------------------------------------------------------
    // 此时 global memory 的搬运已经全部发出了。
    // 我们只需要等待最后一批任务 (wait_prior 0) 完成
    __pipeline_wait_prior(0);
    __syncthreads();

    // 计算最后一块
    #pragma unroll
    for (int k_step = 0; k_step < BK; ++k_step) {
        #pragma unroll
        for (int i = 0; i < THREAD_TILE; ++i) {
            reg_a[i] = Ads[read_stage][ty * THREAD_TILE + i][k_step];
        }
        #pragma unroll
        for (int j = 0; j < THREAD_TILE; ++j) {
            reg_b[j] = Bds[read_stage][k_step][tx * THREAD_TILE + j];
        }
        #pragma unroll
        for (int i = 0; i < THREAD_TILE; ++i) {
            for (int j = 0; j < THREAD_TILE; ++j) {
                val[i][j] += reg_a[i] * reg_b[j];
            }
        }
    }

    // -------------------------------------------------------
    // Write Back (写回): 逻辑保持不变
    // -------------------------------------------------------
    int global_c_row = by * BLOCK_SIZE + ty * THREAD_TILE;
    int global_c_col = bx * BLOCK_SIZE + tx * THREAD_TILE;

    #pragma unroll
    for (int i = 0; i < THREAD_TILE; ++i) {
        #pragma unroll
        for (int j = 0; j < THREAD_TILE; ++j) {
            int current_row = global_c_row + i;
            int current_col = global_c_col + j;
            if (current_row < M && current_col < N) {
                C[current_row * N + current_col] = val[i][j];
            }
        }
    }
}

__global__ void matmul_double_buffer_wmma_kernel(const float *A, const float *B, float *C, int M, int N, int K) {
    // 1. Shared Memory 保持不变 (依然是 Double Buffer)
    // 注意：A的行宽是BK(8)，B的行宽是BLOCK_SIZE(128)
    __shared__ float Ads[2][BLOCK_SIZE][BK];
    __shared__ float Bds[2][BK][BLOCK_SIZE];

    int tx = threadIdx.x; 
    int ty = threadIdx.y;
    int bx = blockIdx.x; 
    int by = blockIdx.y;
    
    // 2. 计算 Warp 信息
    int tid = ty * blockDim.x + tx; // 全局线程ID (0~255)
    int warp_id = tid / 32;          // 0~7
    
    // 我们把8个Warp排成 2(行) x 4(列) 的网格
    int warp_row = warp_id / 4;      // 0~1
    int warp_col = warp_id % 4;      // 0~3

    // 3. 声明 Fragments (寄存器)
    // 每个 Warp 负责 64x32 的区域。
    // 这意味着 M方向需要 64/16 = 4 个Fragment
    //        N方向需要 32/16 = 2 个Fragment
    // 128 * 128的block内部的排列:
    // [warp0][warp1][warp2][warp3]
    // [warp4][warp5][warp6][warp7]
    // 执行mma_sync指令的时候，会从A里面取得WMMA_M*WMMA_K即16*8个元素，从B里面取得WMMA_K*WMMA_N即8*16个元素，这就是frag的含义
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> frag_a[4];
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> frag_b[2];
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> frag_acc[4][2];

    // 初始化累加器
    #pragma unroll
    for(int i=0; i<4; ++i) {
        #pragma unroll
        for(int j=0; j<2; ++j) {
            wmma::fill_fragment(frag_acc[i][j], 0.0f);
        }
    }

    // 4. Double Buffer 管道控制 (与之前完全相同)
    int write_stage = 0;
    int read_stage = 0;
    
    // Prologue: 预加载
    load_tile_async(A, B, Ads, Bds, M, N, K, write_stage, 0, tx, ty, bx, by);
    __pipeline_commit();
    write_stage ^= 1;

    // 5. 主循环
    for (int k = 0; k < K - BK; k += BK) {
        // [Async Copy] 加载下一块
        load_tile_async(A, B, Ads, Bds, M, N, K, write_stage, k + BK, tx, ty, bx, by);
        __pipeline_commit();

        // [Wait] 等待当前块
        __pipeline_wait_prior(1);
        __syncthreads();

        // =========================================================
        // [关键修改] Tensor Core 计算逻辑
        // =========================================================
        // 我们要用当前 Shared Mem 里的数据 (Ads[read_stage], Bds[read_stage])
        // 来更新 Warp 负责的 64x32 区域
        
        // 计算当前 Warp 在 Shared Memory 中的读取偏移量
        // Warp 负责 C 的 (warp_row*64, warp_col*32)
        // 也就是 A 矩阵的行偏移 = warp_row * 64
        // 也就是 B 矩阵的列偏移 = warp_col * 32
        
        // --- 加载 A 的片段 ---
        #pragma unroll
        for(int i=0; i<4; ++i) {
            // A 的行坐标：基础偏移 + 当前Tile偏移 (i*16)
            int row_a = warp_row * WARP_M + i * WMMA_M;
            
            // 从 Shared Memory 加载 A
            // 地址：Ads[read_stage][row_a][0]
            // Stride: BK (因为 Shared Memory 中 A 是 [128][8])
            const float* src_a = &Ads[read_stage][row_a][0];
            wmma::load_matrix_sync(frag_a[i], src_a, BK);
        }

        // --- 加载 B 的片段 ---
        #pragma unroll
        for(int j=0; j<2; ++j) {
            // B 的列坐标：基础偏移 + 当前Tile偏移 (j*16)
            int col_b = warp_col * WARP_N + j * WMMA_N;
            
            // 从 Shared Memory 加载 B
            // 地址：Bds[read_stage][0][col_b]
            // Stride: BLOCK_SIZE (因为 B 是 [8][128])
            const float* src_b = &Bds[read_stage][0][col_b];
            wmma::load_matrix_sync(frag_b[j], src_b, BLOCK_SIZE);
        }

        // --- 执行矩阵乘法 ---
        // 外积形式：每个 A 片段都要和每个 B 片段相乘
        #pragma unroll
        for(int i=0; i<4; ++i) {
            #pragma unroll
            for(int j=0; j<2; ++j) {
                // D = A * B + C
                wmma::mma_sync(frag_acc[i][j], frag_a[i], frag_b[j], frag_acc[i][j]);
            }
        }

        // =========================================================

        __syncthreads();
        write_stage ^= 1;
        read_stage  ^= 1;
    }

    // Epilogue (处理最后一块)
    __pipeline_wait_prior(0);
    __syncthreads();

    // 最后一块的计算 (逻辑同上)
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

    // 6. 结果写回 (Register -> Global) 安全版
    int global_c_row = by * BLOCK_SIZE + warp_row * WARP_M;
    int global_c_col = bx * BLOCK_SIZE + warp_col * WARP_N;

    #pragma unroll
    for(int i=0; i<4; ++i) {
        #pragma unroll
        for(int j=0; j<2; ++j) {
            int current_row = global_c_row + i * WMMA_M; // 当前 Fragment 的起始行
            int current_col = global_c_col + j * WMMA_N; // 当前 Fragment 的起始列
            
            float* dst_ptr = C + current_row * N + current_col;

            // [判断1]: 整个 16x16 块是否都在矩阵范围内？
            if (current_row + WMMA_M <= M && current_col + WMMA_N <= N) {
                // Fast Path: 直接极速写回
                wmma::store_matrix_sync(dst_ptr, frag_acc[i][j], N, wmma::mem_row_major);
            }
            else {
                // [判断2]: 只要起始点在范围内，就是"部分越界"，需要处理
                if (current_row < M && current_col < N) {
                    // Slow Path: 先存到临时寄存器/本地数组
                    float temp_storage[WMMA_M * WMMA_N];
                    
                    // 1. 先把 Fragment 解压到 temp 数组 (它是连续的内存)
                    // 这里 stride 设为 16，方便变成紧凑的 16x16 数组
                    wmma::store_matrix_sync(temp_storage, frag_acc[i][j], WMMA_N, wmma::mem_row_major);
                    
                    // 2. 手动遍历 16x16，只写回有效的元素
                    for (int r = 0; r < WMMA_M; ++r) {
                        for (int c = 0; c < WMMA_N; ++c) {
                            if (current_row + r < M && current_col + c < N) {
                                C[(current_row + r) * N + (current_col + c)] = temp_storage[r * WMMA_N + c];
                            }
                        }
                    }
                }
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

// Launcher for Double Buffering
void launch_double_buffer(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BLOCK_SIZE / THREAD_TILE, BLOCK_SIZE / THREAD_TILE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);
    
    // Ampere 架构 kernel 必须保证 Shared Memory 大小够用
    // 2 * 128 * 8 * 4 bytes * 2 (Ads+Bds) = 16KB
    // 默认配置足够，不需要 cudaFuncSetAttribute
    matmul_double_buffer_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

// Launcher for Tensor Core Double Buffer
void launch_double_buffer_wmma(const float* A, const float* B, float* C, int M, int N, int K) {
    // 1. Block 配置
    // 每个 Block 负责 128x128 的输出
    // 内部有 8 个 Warp (2x4 排布)，总共 256 个线程
    dim3 block(256); 

    // 2. Grid 配置
    // 向上取整：(N + 128 - 1) / 128
    dim3 grid((N + 128 - 1) / 128, (M + 128 - 1) / 128);

    // 3. Shared Memory 大小
    // Ads: 2 * 128 * 8 * 4 bytes = 8KB
    // Bds: 2 * 8 * 128 * 4 bytes = 8KB
    // 总计 16KB，默认配置完全足够
    
    matmul_double_buffer_wmma_kernel<<<grid, block>>>(A, B, C, M, N, K);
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
    
    // 在这里添加你想要测试的 Kernel
    kernels.push_back({launch_naive,      "00_Naive"});
    kernels.push_back({launch_shared_mem, "01_Shared_Mem"});
    kernels.push_back({launch_thread_tiling, "02_Thread_Tiling"});
    kernels.push_back({launch_double_buffer, "03_Double_Buffer"});
    kernels.push_back({launch_double_buffer_wmma, "04_TensorCore_WMMA"});

    
    // 未来你可以加：
    // kernels.push_back({launch_register_tiling, "02_Reg_Tiling"});
    
    return kernels;
}