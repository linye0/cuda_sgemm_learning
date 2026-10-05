#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "matmul.h"

namespace {

struct Options {
    int min_size = 256;
    int max_size = 4096;
    int step = 256;
    int repeat = 10;
    int warmup = 2;
    int seed = 42;
    int m = 0;
    int n = 0;
    int k = 0;
    bool benchmark_cublas = true;
    bool validate = true;
    bool list_kernels = false;
    std::string kernel_filter;
    std::string output_path;
};

struct Shape { int m; int n; int k; };

#define CHECK_CUBLAS(call) do { \
    const cublasStatus_t status = (call); \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error " << status << " at " << __FILE__ << ':' << __LINE__ << '\n'; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

#define CHECK_CUDA(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ':' << __LINE__ \
                  << ": " << cudaGetErrorString(status) << '\n'; \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

int positive_int(const char* option, const char* value) {
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (*value == '\0' || *end != '\0' || parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
        std::cerr << "Invalid value for " << option << ": " << value << '\n';
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(parsed);
}

void print_help(const char* program) {
    std::cout
        << "Reproducible CUDA SGEMM benchmark\n\n"
        << "Usage: " << program << " [options]\n\n"
        << "Sweep mode (M=size, N=size+1, K=size+3):\n"
        << "  --min-size N          First size (default: 256)\n"
        << "  --max-size N          Last size (default: 4096)\n"
        << "  --step N              Sweep increment (default: 256)\n\n"
        << "Single-shape mode:\n"
        << "  --m M --n N --k K     Benchmark MxK * KxN\n\n"
        << "Controls:\n"
        << "  --repeat N            Timed launches (default: 10)\n"
        << "  --warmup N            Warm-up launches (default: 2)\n"
        << "  --kernel TEXT         Filter kernels by name\n"
        << "  --no-cublas           Exclude cuBLAS from timed results\n"
        << "  --no-validate         Skip correctness checks\n"
        << "  --output FILE         Write CSV to FILE\n"
        << "  --seed N              Input RNG seed (default: 42)\n"
        << "  --list-kernels        Print available kernels\n"
        << "  --help                 Show this help\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << '\n';
                std::exit(EXIT_FAILURE);
            }
            return argv[++i];
        };
        if (arg == "--min-size") options.min_size = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--max-size") options.max_size = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--step") options.step = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--repeat") options.repeat = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--warmup") options.warmup = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--seed") options.seed = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--m") options.m = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--n") options.n = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--k") options.k = positive_int(arg.c_str(), value(arg.c_str()));
        else if (arg == "--kernel") options.kernel_filter = value(arg.c_str());
        else if (arg == "--output") options.output_path = value(arg.c_str());
        else if (arg == "--no-cublas") options.benchmark_cublas = false;
        else if (arg == "--no-validate") options.validate = false;
        else if (arg == "--list-kernels") options.list_kernels = true;
        else if (arg == "--help" || arg == "-h") {
            print_help(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else {
            std::cerr << "Unknown option: " << arg << "\nUse --help for usage.\n";
            std::exit(EXIT_FAILURE);
        }
    }
    const int explicit_dims = (options.m > 0) + (options.n > 0) + (options.k > 0);
    if (explicit_dims != 0 && explicit_dims != 3) {
        std::cerr << "--m, --n and --k must be supplied together.\n";
        std::exit(EXIT_FAILURE);
    }
    if (options.min_size > options.max_size) {
        std::cerr << "--min-size cannot exceed --max-size.\n";
        std::exit(EXIT_FAILURE);
    }
    return options;
}

int round_up_128(int value) { return ((value + 127) / 128) * 128; }

std::vector<Shape> make_shapes(const Options& options) {
    if (options.m > 0) return {{options.m, options.n, options.k}};
    std::vector<Shape> shapes;
    for (int size = options.min_size; size <= options.max_size; size += options.step) {
        shapes.push_back({size, size + 1, size + 3});
        if (size > options.max_size - options.step) break;
    }
    return shapes;
}

bool verify_result(const float* actual, const float* reference, int m, int n) {
    int errors = 0;
    constexpr int max_print = 5;
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            const size_t index = static_cast<size_t>(row) * n + col;
            const float diff = std::abs(actual[index] - reference[index]);
            const float tolerance = 1e-3f + 1e-3f * std::abs(reference[index]);
            if (diff > tolerance) {
                if (++errors <= max_print) {
                    std::cerr << "Mismatch at [" << row << ", " << col << "]: got "
                              << actual[index] << ", expected " << reference[index]
                              << ", diff " << diff << '\n';
                }
            }
        }
    }
    if (errors > 0) std::cerr << "Validation failed with " << errors << " mismatches.\n";
    return errors == 0;
}

template <typename Launch>
float benchmark_ms(Launch launch, int warmup, int repeat, cudaEvent_t start, cudaEvent_t stop) {
    for (int i = 0; i < warmup; ++i) launch();
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < repeat; ++i) launch();
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));
    return elapsed_ms / repeat;
}

double gflops(const Shape& shape, float elapsed_ms) {
    return (2.0 * shape.m * shape.n * shape.k) / (elapsed_ms * 1e-3) / 1e9;
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    const std::vector<KernelInfo> all_kernels = get_kernels();
    if (options.list_kernels) {
        std::cout << "cuBLAS\n";
        for (const auto& kernel : all_kernels) std::cout << kernel.name << '\n';
        return EXIT_SUCCESS;
    }

    std::vector<KernelInfo> kernels;
    for (const auto& kernel : all_kernels) {
        if (options.kernel_filter.empty() || kernel.name.find(options.kernel_filter) != std::string::npos) kernels.push_back(kernel);
    }
    if (kernels.empty()) {
        std::cerr << "No kernel matched filter: " << options.kernel_filter << '\n';
        return EXIT_FAILURE;
    }

    const std::vector<Shape> shapes = make_shapes(options);
    int max_m = 0, max_n = 0, max_k = 0;
    for (const Shape& shape : shapes) {
        max_m = std::max(max_m, shape.m);
        max_n = std::max(max_n, shape.n);
        max_k = std::max(max_k, shape.k);
    }
    const int max_m_pad = round_up_128(max_m);
    const int max_n_pad = round_up_128(max_n);
    const int max_k_pad = round_up_128(max_k);

    cudaDeviceProp device{};
    CHECK_CUDA(cudaGetDeviceProperties(&device, 0));
    std::cerr << "GPU: " << device.name << " (sm_" << device.major << device.minor << ")\n"
              << "Shapes: " << shapes.size() << ", repeat: " << options.repeat
              << ", warmup: " << options.warmup << ", validation: "
              << (options.validate ? "on" : "off") << '\n';

    std::ofstream output_file;
    std::ostream* output = &std::cout;
    if (!options.output_path.empty()) {
        output_file.open(options.output_path);
        if (!output_file) {
            std::cerr << "Cannot open output file: " << options.output_path << '\n';
            return EXIT_FAILURE;
        }
        output = &output_file;
    }
    *output << "M,N,K,KernelName,GFLOPS,TimeMs\n";

    std::srand(options.seed);
    std::vector<float> h_a(static_cast<size_t>(max_m) * max_k);
    std::vector<float> h_b(static_cast<size_t>(max_k) * max_n);
    std::vector<float> h_result(static_cast<size_t>(max_m) * max_n);
    std::vector<float> h_reference(static_cast<size_t>(max_m) * max_n);
    for (float& item : h_a) item = static_cast<float>(std::rand()) / RAND_MAX;
    for (float& item : h_b) item = static_cast<float>(std::rand()) / RAND_MAX;

    float *d_a = nullptr, *d_b = nullptr, *d_reference = nullptr;
    float *d_a_pad = nullptr, *d_b_pad = nullptr, *d_result_pad = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_reference, h_reference.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_a_pad, static_cast<size_t>(max_m_pad) * max_k_pad * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b_pad, static_cast<size_t>(max_k_pad) * max_n_pad * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_result_pad, static_cast<size_t>(max_m_pad) * max_n_pad * sizeof(float)));

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    for (const Shape& shape : shapes) {
        const int m_pad = round_up_128(shape.m);
        const int n_pad = round_up_128(shape.n);
        const int k_pad = round_up_128(shape.k);
        CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), static_cast<size_t>(shape.m) * shape.k * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), static_cast<size_t>(shape.k) * shape.n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_a_pad, 0, static_cast<size_t>(m_pad) * k_pad * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_b_pad, 0, static_cast<size_t>(k_pad) * n_pad * sizeof(float)));
        CHECK_CUDA(cudaMemcpy2D(d_a_pad, k_pad * sizeof(float), d_a, shape.k * sizeof(float), shape.k * sizeof(float), shape.m, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy2D(d_b_pad, n_pad * sizeof(float), d_b, shape.n * sizeof(float), shape.n * sizeof(float), shape.k, cudaMemcpyDeviceToDevice));

        const auto cublas_launch = [&] { launch_cublas(handle, d_a, d_b, d_reference, shape.m, shape.n, shape.k); };
        if (options.validate || options.benchmark_cublas) {
            cublas_launch();
            CHECK_CUDA(cudaGetLastError());
            CHECK_CUDA(cudaDeviceSynchronize());
        }
        if (options.validate) {
            CHECK_CUDA(cudaMemcpy(h_reference.data(), d_reference, static_cast<size_t>(shape.m) * shape.n * sizeof(float), cudaMemcpyDeviceToHost));
        }
        if (options.benchmark_cublas) {
            const float ms = benchmark_ms(cublas_launch, options.warmup, options.repeat, start, stop);
            *output << shape.m << ',' << shape.n << ',' << shape.k << ",cuBLAS," << gflops(shape, ms) << ',' << ms << '\n';
        }

        for (const auto& kernel : kernels) {
            CHECK_CUDA(cudaMemset(d_result_pad, 0, static_cast<size_t>(m_pad) * n_pad * sizeof(float)));
            const auto launch = [&] { kernel.func(d_a_pad, d_b_pad, d_result_pad, m_pad, n_pad, k_pad); };
            const float ms = benchmark_ms(launch, options.warmup, options.repeat, start, stop);
            if (options.validate) {
                CHECK_CUDA(cudaMemcpy2D(h_result.data(), shape.n * sizeof(float), d_result_pad, n_pad * sizeof(float),
                                        shape.n * sizeof(float), shape.m, cudaMemcpyDeviceToHost));
                if (!verify_result(h_result.data(), h_reference.data(), shape.m, shape.n)) {
                    std::cerr << "Kernel " << kernel.name << " failed for " << shape.m << 'x' << shape.n << 'x' << shape.k << '\n';
                    return EXIT_FAILURE;
                }
                std::cerr << "PASS " << kernel.name << " @ " << shape.m << 'x' << shape.n << 'x' << shape.k << '\n';
            }
            *output << shape.m << ',' << shape.n << ',' << shape.k << ',' << kernel.name << ',' << gflops(shape, ms) << ',' << ms << '\n';
        }
        output->flush();
    }

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUBLAS(cublasDestroy(handle));
    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_reference));
    CHECK_CUDA(cudaFree(d_a_pad));
    CHECK_CUDA(cudaFree(d_b_pad));
    CHECK_CUDA(cudaFree(d_result_pad));
    return EXIT_SUCCESS;
}
