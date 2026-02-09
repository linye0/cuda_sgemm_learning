# 矩阵乘法优化过程记录
## 朴素并行
kernel代码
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

    return;
}
```
结果
```shell
Compiling matmul.cu
nvcc -gencode arch=compute_86,code=sm_86 -O3 -std=c++14 --ptxas-options=-v -c matmul.cu -o build/matmul.o
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z24matual_shared_mem_kernelPKfS0_Pfiii' for 'sm_86'
ptxas info    : Function properties for _Z24matual_shared_mem_kernelPKfS0_Pfiii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, used 1 barriers, 2048 bytes smem, 388 bytes cmem[0]
ptxas info    : Compiling entry function '_Z19matmul_naive_kernelPKfS0_Pfiii' for 'sm_86'
ptxas info    : Function properties for _Z19matmul_naive_kernelPKfS0_Pfiii
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 0 barriers, 388 bytes cmem[0]
Linking build/matmul_test
nvcc -gencode arch=compute_86,code=sm_86 -O3 -std=c++14 --ptxas-options=-v -o build/matmul_test  build/main.o  build/matmul.o
./build/matmul_test
Running Naive Matrix Multiplication (M=2048, N=2048, K=2048)...
Kernel Config: Grid = (128, 128), Block = (16, 16)
Verifying results with CPU...
PASS
Time: 28.381 ms
Performance: 605.32 GFLOPS
```