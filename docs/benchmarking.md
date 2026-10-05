# Benchmarking protocol

## Correctness before speed

Unless `--no-validate` is passed, each custom kernel is checked against a cuBLAS result. The default sweep uses `M=size`, `N=size+1`, and `K=size+3` to exercise padding and boundary behavior. The tolerance is `1e-3 absolute + 1e-3 relative`.

Use the smoke test after every kernel change:

```bash
make smoke
```

## Timing contract

- Inputs, padding, allocation, and host/device copies are outside the timed region.
- CUDA events measure launches on the default stream.
- Warm-up launches execute before timing.
- `TimeMs` is the arithmetic mean of the configured timed launches.
- `GFLOPS` counts useful logical work: `2*M*N*K / TimeMs`.
- Diagnostics and validation go to stderr; CSV goes to stdout or `--output`.

For defensible comparisons, run multiple independent processes, alternate variant order, and report the median plus dispersion. A laptop display GPU is not exclusive: clock, temperature, and background rendering can materially affect results.

## Reproducible run

The helper records GPU, compiler, Git revision, and the exact command:

```bash
./scripts/run_benchmark.sh result/runs
```

For a focused comparison:

```bash
./build/matmul_bench \
  --m 3840 --n 3841 --k 3843 \
  --kernel DB_ --repeat 20 --warmup 3 \
  --output result/db_variants.csv
```

## Nsight Compute

```bash
make profile
```

Interpret metrics as a connected system. Occupancy describes resident work, not performance by itself. Relate it to eligible warps, FMA/LSU activity, DRAM bytes, cache behavior, synchronization stalls, and shared-memory conflicts. Nsight replay can perturb runtime, so do not mix profiled event times into the ordinary benchmark table.

## Reporting checklist

Record the GPU and power mode, driver and CUDA versions, compute target, exact Git revision, matrix shapes, warm-up/repeat counts, validation status, and whether the GPU was exclusive. State the math mode when comparing WMMA/TF32 with CUDA-core FP32 or cuBLAS.
