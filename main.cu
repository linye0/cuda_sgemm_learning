#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h> // [新增]
#include "matmul.h"

#define START_N 256
#define END_N 8192
#define STEP_N 256
#define REPEAT 5

#define CHECK_CUBLAS(call) { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        printf("Error: %s:%d, cuBLAS error: %d\n", __FILE__, __LINE__, status); \
        exit(1); \
    } \
}

#define CHECK_CUDA(call) { \
    const cudaError_t error = call; \
    if (error != cudaSuccess) { \
        printf("Error: %s:%d, code: %d, reason: %s\n", __FILE__, __LINE__, error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

bool verify_result(const float *gpu_res, const float* cpu_res, int size) {
    int errors = 0;
    // 只打印前 5 个错误，避免刷屏
    int max_print = 5; 
    
    for (int i = 0; i < size; ++i) {
        float diff = std::abs(gpu_res[i] - cpu_res[i]);
        float ref = std::abs(cpu_res[i]);
        
        // 相对误差检查
        // 如果 ref 很小 (<0.01)，用绝对误差判断 > 1e-3
        // 如果 ref 很大，要求相对误差 < 1e-3 (0.1%)
        // 这里的 1e-3 对于 FP32 矩阵乘法来说是合理的宽松度
        bool is_error = false;
        if (ref < 0.01f) {
            if (diff > 1e-3f) is_error = true;
        } else {
            if (diff / ref > 1e-3f) is_error = true;
        }

        if (is_error) {
            errors++;
            if (errors <= max_print) {
                // [修改点] 使用 stderr 打印，这样不会被重定向到 CSV
                fprintf(stderr, "Mismatch at index %d: My %.6f vs Ref %.6f (Diff: %.6f)\n", 
                        i, gpu_res[i], cpu_res[i], diff);
            }
        }
    }
    
    if (errors > 0) {
        fprintf(stderr, "Total %d mismatches found.\n", errors);
        return false;
    }
    return true;
}

int main() {
    // 1. 打印 CSV 头
    printf("%-12s, %-20s, %10s, %10s\n", "MatrixSize", "KernelName", "GFLOPS", "Time(ms)");

    // 2. 准备最大所需的内存 (一次性分配，避免循环中反复 malloc)
    int max_dim = END_N;
    size_t max_bytes = (size_t)max_dim * max_dim * sizeof(float);

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    std::vector<float> h_A(max_dim * max_dim);
    std::vector<float> h_B(max_dim * max_dim);
    std::vector<float> h_C(max_dim * max_dim);     // 你的结果回传
    std::vector<float> h_C_ref(max_dim * max_dim); // cuBLAS 结果回传

    // 初始化随机数据
    for (size_t i = 0; i < h_A.size(); ++i) h_A[i] = rand() / (float)RAND_MAX;
    for (size_t i = 0; i < h_B.size(); ++i) h_B[i] = rand() / (float)RAND_MAX;

    float *d_A, *d_B, *d_C, *d_C_ref;
    CHECK_CUDA(cudaMalloc(&d_A, max_bytes));
    CHECK_CUDA(cudaMalloc(&d_B, max_bytes));
    CHECK_CUDA(cudaMalloc(&d_C, max_bytes));
    CHECK_CUDA(cudaMalloc(&d_C_ref, max_bytes));

    // 拷贝数据到 GPU (只需拷贝一次最大量)
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), max_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), max_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    // 获取所有待测 Kernel
    std::vector<KernelInfo> kernels = get_kernels();

    // ==========================================
    // 3. 开始循环测试 (Size Loop)
    // ==========================================
    for (int size = START_N; size <= END_N; size += STEP_N) {
        int M = size;
        int N = size;
        int K = size;
        
        // --------------------------------------
        // A. 跑 cuBLAS (作为基准线)
        // --------------------------------------
        {
            // 热身 (传入 handle)
            launch_cublas(handle, d_A, d_B, d_C_ref, M, N, K);
            cudaDeviceSynchronize();

            // 计时
            cudaEventRecord(start);
            for(int r=0; r<REPEAT; ++r) {
                // [修改] 传入 handle
                launch_cublas(handle, d_A, d_B, d_C_ref, M, N, K);
            }
            cudaEventRecord(stop);
            CHECK_CUDA(cudaEventSynchronize(stop));
            
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            float avg_time = milliseconds / REPEAT;
            double gflops = (2.0 * M * N * K) / (avg_time * 1e-3) / 1e9;

            // 输出 CSV 行: Size, Name, GFLOPS, Time
            printf("%-12d, %-20s, %10.2f, %10.3f\n", size, "cuBLAS", gflops, avg_time);

            // 拷贝正确结果回 Host 用于校验
            // (注意：只拷回当前 size 大小的数据，不是 max_bytes)
            CHECK_CUDA(cudaMemcpy(h_C_ref.data(), d_C_ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        }

        // --------------------------------------
        // B. 跑你的 Kernels
        // --------------------------------------
        for (const auto& kernel : kernels) {
            // 清空 d_C
            cudaMemset(d_C, 0, M * N * sizeof(float));

            // 热身
            kernel.func(d_A, d_B, d_C, M, N, K);
            cudaDeviceSynchronize();

            // 计时
            cudaEventRecord(start);
            for(int r=0; r<REPEAT; ++r) {
                kernel.func(d_A, d_B, d_C, M, N, K);
            }
            cudaEventRecord(stop);
            CHECK_CUDA(cudaEventSynchronize(stop));

            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            float avg_time = milliseconds / REPEAT;
            double gflops = (2.0 * M * N * K) / (avg_time * 1e-3) / 1e9;

            // 输出 CSV 行
            printf("%-12d, %-20s, %10.2f, %10.3f\n", size, kernel.name.c_str(), gflops, avg_time);

            // 校验结果 (为了不影响 CSV 格式，错误信息打印到 stderr)
            // 每次都拷回校验会拖慢脚本，只在特定尺寸校验，或者假设正确。
            // 这里为了严谨，我们校验，但只在出错时输出。
            CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost));
            if (!verify_result(h_C.data(), h_C_ref.data(), M * N)) {
                fprintf(stderr, "Error: Kernel %s failed validation at size %d!\n", kernel.name.c_str(), size);
            }
        }
        
        // 这里的 fflush 很重要，保证你能实时看到 python 画图进度（如果是实时管道的话）
        fflush(stdout); 
    }

    CHECK_CUBLAS(cublasDestroy(handle));

    // 清理
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_C_ref);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return 0;
}