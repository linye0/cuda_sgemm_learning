#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "matmul.h"

#define START_N 256
#define END_N 8192
#define STEP_N 256
#define REPEAT 5

// 辅助函数：向上取整到 128
inline int round_up_128(int n) {
    return ((n + 127) / 128) * 128;
}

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

bool verify_result(const float *gpu_res, const float* cpu_res, int M, int N, int stride_N) {
    int errors = 0;
    int max_print = 5; 
    
    // 注意：这里的循环要按照 valid 区域 (M x N) 遍历
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            // stride_N 是 CPU 结果的行宽 (通常等于 N，但在验证 padding 结果时很有用)
            int idx = i * stride_N + j;
            float diff = std::abs(gpu_res[idx] - cpu_res[idx]);
            float ref = std::abs(cpu_res[idx]);
            
            bool is_error = false;
            if (ref < 0.01f) {
                if (diff > 1e-3f) is_error = true;
            } else {
                if (diff / ref > 1e-3f) is_error = true;
            }

            if (is_error) {
                errors++;
                if (errors <= max_print) {
                    fprintf(stderr, "Mismatch at [%d, %d]: My %.6f vs Ref %.6f (Diff: %.6f)\n", 
                            i, j, gpu_res[idx], cpu_res[idx], diff);
                }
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
    printf("%-12s, %-20s, %10s, %10s\n", "MatrixSize", "KernelName", "GFLOPS", "Time(ms)");

    // 1. 准备最大所需的内存 (一次性分配)
    // 注意：我们要分配的是 Padding 后的最大尺寸，并且准备一些余量
    int max_dim = END_N + 128; 
    int max_pad_dim = round_up_128(max_dim + 3); // +3 是为了覆盖 K=size+3 的情况
    
    size_t max_bytes_raw = (size_t)max_dim * max_dim * sizeof(float); // 原始数据大小
    size_t max_bytes_pad = (size_t)max_pad_dim * max_pad_dim * sizeof(float); // Padding 数据大小

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    // Host 内存
    std::vector<float> h_A(max_dim * max_dim);
    std::vector<float> h_B(max_dim * max_dim);
    std::vector<float> h_C_valid(max_dim * max_dim); // 用于存放从 GPU 取回的有效结果
    std::vector<float> h_C_ref(max_dim * max_dim);   // cuBLAS 基准结果

    // 初始化随机数据
    for (size_t i = 0; i < h_A.size(); ++i) h_A[i] = static_cast<float>(rand()) / RAND_MAX;
    for (size_t i = 0; i < h_B.size(); ++i) h_B[i] = static_cast<float>(rand()) / RAND_MAX;

    // Device 内存：分为 "Raw" (原始) 和 "Pad" (填充) 两套
    float *d_A, *d_B, *d_C_ref;
    float *d_A_pad, *d_B_pad, *d_C_pad;

    // 原始数据显存 (用于 cuBLAS 基准)
    CHECK_CUDA(cudaMalloc(&d_A, max_bytes_raw));
    CHECK_CUDA(cudaMalloc(&d_B, max_bytes_raw));
    CHECK_CUDA(cudaMalloc(&d_C_ref, max_bytes_raw));

    // Padding 数据显存 (用于所有自定义 Kernel)
    CHECK_CUDA(cudaMalloc(&d_A_pad, max_bytes_pad));
    CHECK_CUDA(cudaMalloc(&d_B_pad, max_bytes_pad));
    CHECK_CUDA(cudaMalloc(&d_C_pad, max_bytes_pad));

    // 拷贝原始数据到 GPU
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), max_bytes_raw, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), max_bytes_raw, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    std::vector<KernelInfo> kernels = get_kernels();

    // ==========================================
    // 2. 循环测试
    // ==========================================
    for (int size = START_N; size <= END_N; size += STEP_N) {
        int M = size;
        int N = size + 1;
        int K = size + 3;

        // 计算 Padding 后的尺寸
        int M_pad = round_up_128(M);
        int N_pad = round_up_128(N);
        int K_pad = round_up_128(K);

        // -------------------------------------------------------------
        // Step 0: 准备数据 (Padding)
        // 这一步在计时圈外完成，模拟工业界 "预处理好" 的场景
        // -------------------------------------------------------------
        
        // A. 清零 Pad 缓冲区 (必须！防止边缘脏数据影响计算)
        CHECK_CUDA(cudaMemset(d_A_pad, 0, M_pad * K_pad * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_B_pad, 0, K_pad * N_pad * sizeof(float)));
        // C 不需要清零，会被覆盖

        // B. 将有效数据搬运到 Pad 缓冲区 (Device -> Device)
        // 这是一个 strided copy (2D copy)
        CHECK_CUDA(cudaMemcpy2D(d_A_pad, K_pad * sizeof(float), d_A, K * sizeof(float), K * sizeof(float), M, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy2D(d_B_pad, N_pad * sizeof(float), d_B, N * sizeof(float), N * sizeof(float), K, cudaMemcpyDeviceToDevice));


        // --------------------------------------
        // 1. 跑 cuBLAS (基准线) - 使用原始尺寸和原始指针
        // --------------------------------------
        {
            // 运行在原始数据上，作为绝对正确的参考
            launch_cublas(handle, d_A, d_B, d_C_ref, M, N, K);
            cudaDeviceSynchronize();

            cudaEventRecord(start);
            for(int r=0; r<REPEAT; ++r) {
                launch_cublas(handle, d_A, d_B, d_C_ref, M, N, K);
            }
            cudaEventRecord(stop);
            CHECK_CUDA(cudaEventSynchronize(stop));
            
            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            float avg_time = milliseconds / REPEAT;
            double gflops = (2.0 * M * N * K) / (avg_time * 1e-3) / 1e9;

            printf("%-12d, %-20s, %10.2f, %10.3f\n", size, "cuBLAS", gflops, avg_time);

            // 拷回 cuBLAS 结果用于校验
            CHECK_CUDA(cudaMemcpy(h_C_ref.data(), d_C_ref, M * N * sizeof(float), cudaMemcpyDeviceToHost));
        }

        // --------------------------------------
        // 2. 跑自定义 Kernels - 使用 Padding 数据
        // --------------------------------------
        for (const auto& kernel : kernels) {
            // 清空 d_C_pad
            CHECK_CUDA(cudaMemset(d_C_pad, 0, M_pad * N_pad * sizeof(float)));

            // 热身 (注意：传入的是 Pad 后的尺寸和指针)
            kernel.func(d_A_pad, d_B_pad, d_C_pad, M_pad, N_pad, K_pad);
            cudaDeviceSynchronize();

            // 计时
            cudaEventRecord(start);
            for(int r=0; r<REPEAT; ++r) {
                kernel.func(d_A_pad, d_B_pad, d_C_pad, M_pad, N_pad, K_pad);
            }
            cudaEventRecord(stop);
            CHECK_CUDA(cudaEventSynchronize(stop));

            float milliseconds = 0;
            cudaEventElapsedTime(&milliseconds, start, stop);
            float avg_time = milliseconds / REPEAT;
            // GFLOPS 计算基于“实际计算量”还是“有效计算量”？
            // 通常为了公平对比，我们用“有效计算量(MxNxK)”除以时间。
            // 虽然 Kernel 实际算了 M_pad x N_pad x K_pad，但多算的是 Overhead。
            double gflops = (2.0 * M * N * K) / (avg_time * 1e-3) / 1e9;

            printf("%-12d, %-20s, %10.2f, %10.3f\n", size, kernel.name.c_str(), gflops, avg_time);

            // ---------------------------------------------------------
            // 校验结果：从 Pad 缓冲区提取有效区域 (Device -> Host)
            // ---------------------------------------------------------
            // srcPitch = N_pad * 4, dstPitch = N * 4, width = N * 4, height = M
            CHECK_CUDA(cudaMemcpy2D(h_C_valid.data(), N * sizeof(float),
                                    d_C_pad,      N_pad * sizeof(float),
                                    N * sizeof(float), M, cudaMemcpyDeviceToHost));

            if (!verify_result(h_C_valid.data(), h_C_ref.data(), M, N, N)) {
                fprintf(stderr, "Error: Kernel %s failed validation at size %d!\n", kernel.name.c_str(), size);
            }
        }
        
        fflush(stdout); 
    }

    CHECK_CUBLAS(cublasDestroy(handle));

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C_ref);
    cudaFree(d_A_pad); cudaFree(d_B_pad); cudaFree(d_C_pad);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    return 0;
}