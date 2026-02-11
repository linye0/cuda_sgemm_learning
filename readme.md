# 矩阵乘法优化过程记录
## 朴素并行
### Naive算法
Naive算法就是朴素并行，在计算$$AB=C$$的时候，每个thread负责算出C上的一个点:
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
### Shared_mem算法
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
### Naive算法和shared_mem算法的性能分析
衡量算法的标准是GFLOPS，即每秒执行 10 亿次浮点运算的能力。

我们采用的cublas库当中额矩阵乘法算法作为基准算法，分别在不同的矩阵规模下运行cublas算法，naive算法和shared_mem算法，可以得到下列GFLOPS数据：

![alt text](fig/image.png)

可以看到shared_mem的算法相比于naive算法略有改善，但是相比标准实现的效率还是差的非常远，我们采用ncu对其运行的指标进行监视:

![alt text](fig/image-2.png)

可以看到两个算法的主要开销都是LSU带来的，LSU用于从shared_mem当中取得数据，然后送给FMA进行计算，LSU负载太大是由于下列语句：

```cpp
for (int k = 0; k < BLOCK_SIZE; ++k) val += Ads[ty][k] * Bds[k][tx];
```

在这条语句当中，进行一次乘法（FMA负责），就要进行两次shared_mem的访问（LSU负责），而从shared_mem当中取数相比于SM的计算效率很低，所以造成了LSU很忙而FMA太闲的情况。我们可以算出这种算法实现下的计算次数/访存次数，标准叫法是计算密度：

$$Arithmetic\ Intensity = \frac{Floating\ point\ Operations(FLOPS)}{Memory\ Access(Bytes)}$$

一般来说这个Memory Access指的是对于DRAM的访存，但是这边我们可以观察到MEM_DRAM的负载其实并不大，所以把这个公式迁移到对于FMA和Shared_mem的分析上面。可以得到我们当前的计算密度值只有0.5，访存两次计算一次，远远还不够，这是当前最需要优化的地方。

### Thread_tiling算法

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

![alt text](fig/image-5.png)

用ncu进行瓶颈分析，得到如下的图表:

![alt text](fig/image-3.png)

发现shared_mem的占用率有了明显的下降，现在最高的是FMA的占用率，但是还是只有50%左右，对于矩阵乘法这种计算密集型算法，理想的情况应该是FMA的占用率在90%左右或者更高，目前只有50%是因为我们当前的流程是load->calculate->load->compute，在load的时候FMA并没有任务，导致FMA在等待load的时候浪费了太多时间。因此需要进行进一步的优化，引入double buffering来掩盖访存的延迟。

