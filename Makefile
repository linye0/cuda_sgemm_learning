# 编译器
NVCC = nvcc

# 编译选项 (加入 -O3 优化和 cuBLAS 库)
NVCC_FLAGS = -O3 -std=c++14 --ptxas-options=-v -lcublas

# 架构标志 (RTX 3060 Laptop = sm_86, 请根据你的显卡调整)
ARCH_FLAGS = -gencode arch=compute_86,code=sm_86

# --- 目录配置 ---
BUILD_DIR = build
RESULT_DIR = result
TARGET_NAME = matmul_test
TARGET = $(BUILD_DIR)/$(TARGET_NAME)

# --- 数据与脚本配置 ---
DATA_FILE = $(RESULT_DIR)/benchmark_data.csv
PLOT_FILE = $(RESULT_DIR)/performance_comparison.png
PLOT_SCRIPT = plot_benchmark.py

# --- 文件配置 ---
SRCS = main.cu matmul.cu
OBJS = $(patsubst %.cu, $(BUILD_DIR)/%.o, $(SRCS))



# --- 编译规则 ---

all: $(TARGET)

$(TARGET): $(OBJS)
	@echo "Linking $@"
	$(NVCC) $(ARCH_FLAGS) $(NVCC_FLAGS) -o $@ $(OBJS)

$(BUILD_DIR)/%.o: %.cu | $(BUILD_DIR)
	@echo "Compiling $<"
	$(NVCC) $(ARCH_FLAGS) $(NVCC_FLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# --- 工具命令 ---

clean:
	rm -rf $(BUILD_DIR) $(RESULT_DIR)

# 普通运行 (输出到控制台)
run: $(TARGET)
	./$(TARGET)

# 一键跑分 + 绘图 (输出到 result 目录)
plot: $(TARGET)
	@mkdir -p $(RESULT_DIR)
	@echo "1. Running Benchmark (This may take a while)..."
	./$(TARGET) > $(DATA_FILE)
	@echo "   Data saved to $(DATA_FILE)"
	@echo "2. Generating Plot..."
	python3 $(PLOT_SCRIPT) $(DATA_FILE) $(PLOT_FILE)
	@echo "   Plot saved to $(PLOT_FILE)"
	@echo "Done!"

# ================= 性能分析自动化构建脚本 =================

# --- 1. 路径与文件定义 ---
RESULT_DIR   = result
PROFILE_CSV  = $(RESULT_DIR)/profile_log.csv
PROFILE_IMG  = $(RESULT_DIR)/ncu_analysis.png
PLOT_SCRIPT  = plot_ncu.py
TARGET       = build/matmul_test

# --- 2. Nsight Compute 基础配置 ---
NCU_CMD      = sudo env "PATH=$(PATH)" ncu
# 通用参数：CSV输出、覆盖文件、过滤掉 cuBLAS
NCU_COMMON   = --csv --log-file $(PROFILE_CSV) --force-overwrite \
               --kernel-name-base function \
               --clock-control none \
               -k "regex:naive|shared"

# --- 3. 两种分析模式的指标配置 ---

# 模式 A: 基础瓶颈分析 (关注 SM vs DRAM)
NCU_FLAGS_BASIC = $(NCU_COMMON) \
    --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed

# 模式 B: 深度管线分析 (适配 Ampere/WSL2)
# 1. sm__inst_executed_pipe_lsu: 替代旧的 cycles 指标，统计 LSU 指令吞吐
# 2. stalled_mio_throttle: 直接检测 Shared Memory 是否造成了拥堵
NCU_FLAGS_PIPE = $(NCU_COMMON) \
    --metrics gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct

# =========================================================
#                    Target 定义
# =========================================================

prepare_dir:
	@mkdir -p $(RESULT_DIR)

# 目标 1: make profile (基础分析)
profile: $(TARGET) prepare_dir
	@echo "==================================================="
	@echo "Running BASIC Profile (SM vs Memory)..."
	@echo "==================================================="
	$(NCU_CMD) $(NCU_FLAGS_BASIC) ./$(TARGET)
	@echo "\n>>> Generating Plot..."
	@python3 $(PLOT_SCRIPT)

# 目标 2: make profile_pipe (深度管线分析)
profile_pipe: $(TARGET) prepare_dir
	@echo "==================================================="
	@echo "Running PIPELINE Profile (LSU vs FMA)..."
	@echo "==================================================="
	$(NCU_CMD) $(NCU_FLAGS_PIPE) ./$(TARGET)
	@echo "\n>>> Generating Plot..."
	@python3 $(PLOT_SCRIPT)
	@echo "\n---------------------------------------------------"
	@echo ">>> 核心真相时刻 (Pipeline Analysis) <<<"
	@echo "注意：FMA(计算)与LSU(搬运)的对比"
	@# 尝试用 awk 打印最后一行，如果失败也不影响 Python 脚本的输出
	@tail -n 1 $(PROFILE_CSV) | awk -F',' '{printf "LSU (Load/Store): %.2f%%\nFMA (Math):       %.2f%%\nSM Total:         %.2f%%\n", $$15, $$16, $$13}'

clean_profile:
	rm -f $(PROFILE_CSV) $(PROFILE_IMG)


.PHONY: all clean run plot profile profile_pipe