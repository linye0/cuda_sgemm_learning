# Architecture

## Data flow

The benchmark owns two representations of each operand:

1. A compact row-major input used by the cuBLAS reference.
2. A zero-padded row-major input used by custom kernels.

Padding to 128 elements keeps vectorized `float4` and `cp.async` accesses aligned while still letting validation cover arbitrary logical shapes. Padding and 2D copies happen before timing. Only the logical `M*N*K` work contributes to reported GFLOP/s, so padding overhead remains visible as lower useful throughput.

## Kernel ladder

### Naive

Each thread computes one output and reads both operands from global memory inside the reduction. It is intentionally simple and establishes the cost of insufficient reuse.

### Shared-memory tile

A block cooperatively stages A and B tiles in shared memory. Values are reused across threads, reducing DRAM traffic, but each output FMA still requires frequent shared-memory loads.

### Thread/register tile

Each thread accumulates a small 2D output tile in registers. A vector from A and a vector from B form an outer product, increasing arithmetic work per shared-memory access.

### Double buffer

Two shared-memory stages alternate between producer and consumer roles. `__pipeline_memcpy_async`, commit, and wait operations prefetch the next K tile while the current tile is consumed. Compile-time `BS`, `BK`, and `TT` parameters enable controlled comparisons without maintaining several kernel copies.

### Tensor Core WMMA

Warps load fragments from shared memory and execute warp-level matrix multiply-accumulate operations. Accumulation remains FP32 while the input path uses TensorFloat-32 fragments on Ampere hardware.

## Constraints

- Current asynchronous kernels target Ampere or newer GPUs.
- The benchmark pads dimensions to 128; registered template variants statically require tile sizes compatible with that contract.
- The default shared-memory variants stay within the default 48 KiB per-block limit.
- WMMA results and CUDA-core FP32 results represent different hardware/precision paths and should be labeled when compared.

## Extension points

The stable `KernelInfo` registry decouples the benchmark from implementations. A new kernel needs a launcher with the common signature and one registry entry. Natural next steps are split-K for skinny shapes, bank-conflict-aware shared layouts, autotuning, and a PyTorch extension that exposes the fastest validated configuration.
