# 矩阵乘法优化过程记录
## 朴素并行
### Naive算法
Naive算法就是朴素并行，在计算$AB=C$的时候，每个thread负责算出C上的一个点:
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

![alt text](fig/image-3.png)