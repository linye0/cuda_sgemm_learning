import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# 默认路径
input_file = 'benchmark_data.csv'
output_file = 'performance_comparison.png'

# 从命令行获取参数
# 用法: python plot_benchmark.py [input_csv] [output_png]
if len(sys.argv) > 1:
    input_file = sys.argv[1]
if len(sys.argv) > 2:
    output_file = sys.argv[2]

# 1. 读取数据
try:
    # skipinitialspace=True 用于处理 CSV 中逗号后的空格
    df = pd.read_csv(input_file, skipinitialspace=True)
    df.columns = df.columns.str.strip()
except FileNotFoundError:
    print(f"Error: File {input_file} not found.")
    exit(1)
except Exception as e:
    print(f"Error reading CSV: {e}")
    exit(1)

# 2. 设置绘图风格
sns.set_theme(style="whitegrid")
plt.figure(figsize=(12, 8))

# 3. 画折线图
try:
    sns.lineplot(data=df, x="MatrixSize", y="GFLOPS", hue="KernelName", style="KernelName", markers=True, dashes=False, linewidth=2.5)
except ValueError as e:
    print(f"Error plotting data: {e}")
    print("Check if your CSV headers match: MatrixSize, KernelName, GFLOPS")
    exit(1)

# 4. 设置标题和标签
plt.title("Matrix Multiplication Performance Comparison", fontsize=16)
plt.xlabel("Matrix Size (M=N=K)", fontsize=14)
plt.ylabel("Performance (GFLOPS)", fontsize=14)
plt.legend(title="Kernel Version", fontsize=12)

# 5. 保存图片
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()

# 确保输出目录存在
output_dir = os.path.dirname(output_file)
if output_dir and not os.path.exists(output_dir):
    os.makedirs(output_dir)

plt.savefig(output_file, dpi=300)
# plt.show() # 在自动化脚本中通常注释掉 show()，避免阻塞