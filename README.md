# CUDA SGEMM Kernel Lab

A reproducible CUDA matrix-multiplication project that develops an SGEMM kernel from a scalar baseline to tiled, asynchronously prefetched, and Tensor Core implementations. The project focuses on the engineering questions behind GPU performance: data reuse, memory traffic, occupancy, numerical correctness, and measurement quality.

## What this project demonstrates

- Five optimization stages: naive CUDA, shared-memory tiling, register/thread tiling, `cp.async` double buffering, and WMMA Tensor Cores.
- Compile-time double-buffer variants for controlled tile-size experiments.
- Automated correctness checks against cuBLAS for non-square and non-aligned matrix shapes.
- A command-line benchmark harness with warm-up, repetition, kernel filtering, deterministic inputs, and machine-readable CSV output.
- Nsight Compute workflows for connecting runtime changes to scheduler, FMA, LSU, DRAM, occupancy, and bank-conflict metrics.
- Reproducible builds through both Make and CMake.

## Optimization path

| Stage | Main idea | Bottleneck addressed |
| --- | --- | --- |
| Naive | One thread computes one output | Establishes a global-memory baseline |
| Shared memory | Cooperative block tiling | Reuses A/B values across threads |
| Thread tiling | Register-resident output tiles | Raises compute per shared-memory load |
| Double buffer | `cp.async` with two shared-memory stages | Overlaps global-memory movement and FMA work |
| WMMA | Warp-level Tensor Core fragments | Uses hardware matrix-multiply pipelines |

The kernels accept arbitrary logical `M/N/K`. The harness pads operands to multiples of 128, excludes padding/copies from kernel timing, and reports useful work as `2*M*N*K / time`.

## Quick start

Requirements: Linux or WSL2, an NVIDIA GPU with compute capability 8.0+, CUDA Toolkit 12.x, GNU Make, and Python 3 for plotting.

```bash
make CUDA_ARCH=86
make smoke
./build/matmul_bench --list-kernels
./build/matmul_bench --m 2048 --n 2049 --k 2051 --repeat 20
```

Run a complete sweep and create a chart:

```bash
python3 -m pip install -r requirements.txt
make plot
```

Build with CMake:

```bash
cmake -S . -B build-cmake -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cmake -j
ctest --test-dir build-cmake --output-on-failure
```

Useful benchmark options:

```text
--m M --n N --k K     benchmark one exact shape
--min-size/--max-size  configure a shape sweep
--kernel TEXT          run matching kernel names only
--repeat/--warmup      control measurement samples
--no-cublas            omit the timed cuBLAS baseline
--no-validate          disable correctness checks
--output FILE          write stable CSV output
```

## Results

An existing RTX 3060 Laptop GPU run (CUDA target `sm_86`) reached 6.86 TFLOP/s for the CUDA-core double-buffer kernel and 9.35 TFLOP/s for the WMMA path at an approximately 3072-square workload. These are historical measurements from a non-exclusive display GPU, so they are evidence of the optimization trend rather than universal claims.

![Performance comparison](fig/image-9.png)

The [double-buffer parameter study](docs/parameter-study.md) contains repeated trials and Nsight Compute evidence. It shows an important non-obvious result: raising occupancy alone did not guarantee higher throughput. Smaller block tiles increased DRAM traffic and reduced input reuse, while the `128/8/8` configuration remained the best median performer in that experiment.

## Repository map

```text
main.cu                 benchmark CLI, timing, validation, CSV output
matmul.cu               CUDA kernels and launch registry
matmul.h                public kernel interface
docs/architecture.md    kernel/data-flow design
docs/benchmarking.md    measurement and profiling protocol
docs/parameter-study.md repeated trials and Nsight Compute analysis
docs/optimization-notes.md
                        detailed optimization notebook
scripts/run_benchmark.sh
                        environment-capturing benchmark runner
plot_benchmark.py       benchmark visualization
plot_ncu.py             Nsight Compute visualization
requirements.txt        Python plotting dependencies
```

## Engineering decisions

- Validation uses deliberately non-square shapes (`N=M+1`, `K=M+3`) so padding and boundary handling are exercised rather than hidden by ideal dimensions.
- Warm-up launches and host/device preparation are outside the timed region.
- CSV is written separately from diagnostics, allowing scripts to consume stdout safely.
- Kernel variants share a templated implementation, keeping comparisons focused on `BS/BK/TT` rather than duplicated code.
- cuBLAS is the correctness oracle and performance reference, not a hand-written CPU implementation that would dominate test time.

For the measurement contract and limitations, see [Benchmarking](docs/benchmarking.md). For the kernel pipeline, see [Architecture](docs/architecture.md).
