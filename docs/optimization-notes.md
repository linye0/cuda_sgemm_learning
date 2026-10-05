# 矩阵乘法优化过程记录
## 运行方式
```shell
# 运行全部kernel
make run 
# 运行全部kernel并且按照plot_benchmark.py里面的list包含的kernel画出performance对比图，当前也可以生成对应的data.csv之后直接执行plot_benchmark.py
make plot
# 运行全部kernel并且输出基本指标
make profile
# 运行全部kernel并且输出详细指标（精确到管线）
make profile_pipeline
# 上面两个指令当中，ncu监视的kernel要在makefile类里面的NCU_COMMON的-k参数里面修改（正则匹配）
```
## Naive算法
Naive算法就是朴素并行，在计算AB=C的时候，每个thread负责算出C上的一个点:
```cpp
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
```
Naive算法的效率很低，因为每次取得A和B的元素值都需要访问global_mem，访存开销远大于运算开销。
## Shared_mem算法
Shared_mem在这个基础上更进一步，利用了每个Block内的shared_mem，在访问A和B的数据之前，先将A和B的数据搬运到shared_mem内（即代码中的Ads和Bds），然后再利用Ads和Bds内的数据进行计算，在实现shared_mem算法的时候，在每个循环当中，所有线程都要先进行搬运，再利用搬运过来的数据进行计算，代码如下:
```cpp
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
```
## Naive算法和shared_mem算法的性能分析
衡量算法的标准是GFLOPS，即每秒执行 10 亿次浮点运算的能力。

我们采用的cublas库当中额矩阵乘法算法作为基准算法，分别在不同的矩阵规模下运行cublas算法，naive算法和shared_mem算法，可以得到下列GFLOPS数据：

![alt text](../fig/image.png)

可以看到shared_mem的算法相比于naive算法略有改善，但是相比标准实现的效率还是差的非常远，我们采用ncu对其运行的指标进行监视:

![alt text](../fig/image-2.png)

可以看到两个算法的主要开销都是LSU带来的，LSU用于从shared_mem当中取得数据，然后送给FMA进行计算，LSU负载太大是由于下列语句：

```cpp
for (int k = 0; k < BLOCK_SIZE; ++k) val += Ads[ty][k] * Bds[k][tx];
```

在这条语句当中，进行一次乘法（FMA负责），就要进行两次shared_mem的访问（LSU负责），而从shared_mem当中取数相比于SM的计算效率很低，所以造成了LSU很忙而FMA太闲的情况。我们可以算出这种算法实现下的计算次数/访存次数，标准叫法是计算密度：

$$Arithmetic\ Intensity = \frac{Floating\ point\ Operations(FLOPS)}{Memory\ Access(Bytes)}$$

一般来说这个Memory Access指的是对于DRAM的访存，但是这边我们可以观察到MEM_DRAM的负载其实并不大，所以把这个公式迁移到对于FMA和Shared_mem的分析上面。可以得到我们当前的计算密度值只有0.5，访存两次计算一次，远远还不够，这是当前最需要优化的地方。

## Thread_tiling算法

为了降低对于shared_mem的访问频率，我们采用thread_tiling策略和register_tiling策略，具体思路如下：

首先需要明确shared_mem的计算效率从根本上怎么算出来的，之前我们说shared_mem算法的计算效率是0.5，是因为在算法的每个phase当中，每个thread只负责C矩阵当中的一个元素（一个元素就对应一次乘法操作，这边是1的由来），但是这个元素需要A和B当中的各一个元素（也就是两次shared_mem的访存，这边是2的由来），1/2 = 0.5。但是我们实际上可以让一个thread不仅仅计算一个元素，而是计算出一整个矩阵块的数值，比如说我们要求thread计算8\*8的一个矩阵块，那么在每个phase当中，thread的计算次数就是8\*8=64，而需要的数据是A的8\*1个数据和B的1\*8个数据，也就是总共有16次访存，那么此时的计算效率就变成了64/16=4，相比于0.5有八倍的提升。

具体算法如下：

```cpp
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
```

因为此时一个thread对应的已经不是单个元素了，所以在分配kernel的grid大小的时候要注意，不能直接用block.x和block.y进行grid的计算了：

```cpp
// Launcher for Tiled thread
void launch_thread_tiling(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BLOCK_SIZE / THREAD_TILE, BLOCK_SIZE / THREAD_TILE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);
    matmul_thread_tiling_kernel<<<grid, block>>>(A, B, C, M, N, K);
}
```

![alt text](../fig/image-5.png)

用ncu进行瓶颈分析，得到如下的图表:

![alt text](../fig/image-3.png)

发现shared_mem的占用率有了明显的下降，现在最高的是FMA的占用率，但是还是只有50%左右，对于矩阵乘法这种计算密集型算法，理想的情况应该是FMA的占用率在90%左右或者更高，目前只有50%是因为我们当前的流程是load->calculate->load->compute，在load的时候FMA并没有任务，导致FMA在等待load的时候浪费了太多时间。因此需要进行进一步的优化，引入double buffering来掩盖访存的延迟。

## Double_buffer算法

为了缓解这种calculate等load而产生的延迟，我们需要实现calculate和load的并行，即：
![alt text](<../fig/Memory Load and Compute-2026-02-12-054430.png>)

为此，我们需要用到cuda所提供的几个原语：

* __pipeline_commit(): 把之前发送的所有异步读取请求打包成一个提交。
* __pipeline_wait_prior(N): 令当前线程等待，直到只剩下最后N个批次正在运行。
* __pipeline_memcpy_async(dst, src, size_and_align, zfill=0): 发送一个异步读指令，从src向dst读取size bytes的数据

有了这三个原语之后，我们可以把整个程序改造成preload->main loop->last load的一个过程，使其符合我们设想的流水线效果，具体代码如下：

```cpp
__device__ void load_tile_async(const float* A, const float* B, float Ads[2][BLOCK_SIZE][BK], float Bds[2][BK][BLOCK_SIZE], 
                               int M, int N, int K, int stage, int offset_k, int tx, int ty, int bx, int by) {
    int tid = tx + ty * blockDim.x;

    // Load A: 直接 cp.async，Padding 保证了不会越界且地址对齐
    int load_row_a = tid / (BK / 4);
    int load_col_a = (tid % (BK / 4)) * 4;
    __pipeline_memcpy_async(&Ads[stage][load_row_a][load_col_a], &A[(by * BLOCK_SIZE + load_row_a) * K + (offset_k + load_col_a)], 16);

    // Load B: 同理
    int load_row_b = tid / (BLOCK_SIZE / 4);
    int load_col_b = (tid % (BLOCK_SIZE / 4)) * 4;
    __pipeline_memcpy_async(&Bds[stage][load_row_b][load_col_b], &B[(offset_k + load_row_b) * N + (bx * BLOCK_SIZE + load_col_b)], 16);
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

    // 预取第 0 个 Tile
    load_tile_async(A, B, Ads, Bds, M, N, K, write_stage, 0, tx, ty, bx, by);

    __pipeline_commit();

    write_stage ^= 1;

    // Main Loop 遍历 k = 0 到 K-BK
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

    // 处理最后一块
    // 此时 global memory 的搬运已经全部发出了。
    // 我们只需要等待最后一批任务 (wait_prior 0) 完成
    __pipeline_wait_prior(0);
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

    // Write Back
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
```

在进行了double buffering之后，可以看到算法的效率得到了明显的提升：

![alt text](../fig/image-6.png)

使用ncu对double buffering算法进行瓶颈分析：

![alt text](../fig/image-7.png)

我们可以把其和thread_tiling的图像做对比：

![alt text](../fig/image-8.png)

可以发现两者的走势比较相像，区别就是double buffering算法对于SM的利用率更高了，这是因为Warp不再因为发起Load指令而被完全挂起，更多的活动Warp可以持续向FMA管线发射计算指令，从而推高了SMTotal 的整体水平。

目前的GFLOPS已经达到了cublas实现的80%左右，接下来如果还要进一步优化就要加入tensor core，来取代我们现在使用的CUDA core。

## Tensor_core(WMMA) 算法

首先介绍一下tensor core的一些基本概念：

Tensor core是nvdia专门为了张量计算而推出的计算核心，API称为WMMA(Warp-level Matrix Multiply-Accumulate)，其使用的是矩阵乘加指令，一条wmma的计算调用指令可以直接完成一个16\*16\*8（或类似尺寸）的小型矩阵乘法,单位时间的吞吐量要远远超过传统的FMA管线。

Tensor core的基本概念如下：

* warp：一个warp包含thread id相邻的32个thread，tensor core里面的矩阵计算都是以一个warp为单位的，这意味着32个线程必须“齐心协力”提交一条指令，由硬件在1个或几个时钟周期内完成一个矩阵小块的乘加。

* fragment: fragment即寄存器分片，由于一个16*16的矩阵太大了，没办法放进单线程的寄存器，因此硬件将其拆分成frag并且由一个warp内的各个线程一同储存。frag在thread内声明，但是实际上是由warp共享的，而不是thread私有。frag无法通过索引形式访问，只能对一整个frag进行某种操作。

* Shape: tensor core一次性只能进行某种特定shape的计算，比如如果我们指定WMMA_M, WMMA_N, WMMA_K分别为16, 16, 8，那么执行一次wmma_sync就是在做一个(16 * 8) * (8 * 16)矩阵运算。

* Sync: wmma的所有操作名都带有sync后缀，这个同步是warp级别，即调用xxx_sync函数的时候，Warp中的32个线程会同时到达该指令，交换彼此寄存器中的数据片段，送入Tensor引擎计算，最后再写回各自的寄存器。

常用原语如下：

* wmma::fragment<type, M, N, K, precise, layout(可能不需要)>: 这条声明会指定一个fragment：如果我们想声明一个操作数矩阵，那么type参数分别是matrix_a或matrix_b(硬件需要知道这个左矩阵还是右矩阵), 矩阵的shape对应的M，N，K，数据类型/位数，以及内存当中的排布方式；如果我们想声明一个累加器前五个参数同操作数矩阵，但是不需要layout参数。

* wmma::load_matrix_sync(tar_frag, src_addr, stride): 从src_addr读取数据到tar_frag内，stride指定了在src_addr指向的数据结构当中，从一个读取点到下一个读取点需要跨过多少stride的bytes。

* wmma::mma_sync(frag_D, frag_A, frag_B, frag_C)：对frag进行运算，运算是D = A * B + C。

tensor core算法的具体代码如下：

```cpp
// 5. Tensor Core WMMA Kernel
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
```

在这边我们把一个128\*128的block由8个warp进行管理，每个warp所负责的区域是64\*32，然后每个warp内部又有8个frag，负责从Ads读取数据的frag的大小是16\*8（8是BK，即每次从global memory里面读数的步长），负责从Bds读取数据的frag是8\*16，最后对应的frag_a和frag_b相乘，会得到一个16\*16的frag_c，这样的frag_c一共有4\*2个，全部累加到frag_acc内（frag_acc的shape就是64\*32，用于存放一个warp内的最终计算结果）。这样总共执行(K + BK - 1)/BK次，便得到了每个block的最终结果。

最终性能表现如下，可以看到在我们测试的大部分数据范围内，表现比标准参数的cublas表现还要好：

![alt text](../fig/image-9.png)

ncu指标分析如下：

![alt text](../fig/image-10.png)

可以看到tensor core相关的利用率实际上也不是特别高，推测是因为运算能力太强了，数据供不上导致出现了计算核心空等的情况。不过整体的运算速度已经非常优秀了，达到了我们的优化目标。
