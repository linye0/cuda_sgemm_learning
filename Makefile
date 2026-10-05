CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
NCU ?= $(CUDA_HOME)/bin/ncu
CUDA_ARCH ?= 86

BUILD_DIR := build
RESULT_DIR := result
TARGET := $(BUILD_DIR)/matmul_bench
SOURCES := main.cu matmul.cu
OBJECTS := $(SOURCES:%.cu=$(BUILD_DIR)/%.o)

NVCCFLAGS ?= -O3 -std=c++14 --use_fast_math --ptxas-options=-v
ARCH_FLAGS := -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)
LDLIBS := -lcublas

.DEFAULT_GOAL := all

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(NVCC) $(ARCH_FLAGS) $(NVCCFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD_DIR)/%.o: %.cu matmul.h | $(BUILD_DIR)
	$(NVCC) $(ARCH_FLAGS) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR) $(RESULT_DIR):
	mkdir -p $@

run: $(TARGET)
	./$(TARGET)

smoke: $(TARGET)
	./$(TARGET) --m 256 --n 257 --k 259 --repeat 2 --warmup 1

benchmark: $(TARGET) | $(RESULT_DIR)
	./$(TARGET) --min-size 256 --max-size 4096 --step 256 --repeat 10 \
		--output $(RESULT_DIR)/benchmark_data.csv

plot: benchmark
	python3 plot_benchmark.py $(RESULT_DIR)/benchmark_data.csv $(RESULT_DIR)/performance_comparison.png

profile: $(TARGET) | $(RESULT_DIR)
	$(NCU) --kernel-name-base demangled --filter-mode per-launch-config \
		--section SpeedOfLight --section LaunchStats --section Occupancy \
		--section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
		--export $(RESULT_DIR)/profile --force-overwrite \
		./$(TARGET) --m 3840 --n 3841 --k 3843 --repeat 5 --warmup 1 --no-cublas

clean:
	rm -rf $(BUILD_DIR)

clean-results:
	rm -rf $(RESULT_DIR)

.PHONY: all run smoke benchmark plot profile clean clean-results
