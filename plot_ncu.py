import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import re
import sys
import io
import os
import numpy as np

# ================= 配置区域 =================
INPUT_FILE = 'result/profile_log.csv'
OUTPUT_FILE = 'result/ncu_analysis.png'

# [新增] 想要绘制的算法列表 (填入 Kernel Short 名字)
# 对应关系参考：
#   - 'naive'
#   - 'shared_mem'
#   - 'thread_tiling'
# 
# 用法：
#   TARGET_KERNELS = ['naive', 'thread_tiling']  <-- 只画 naive 和 thread_tiling
#   TARGET_KERNELS = []                          <-- 画所有算法 (默认)
TARGET_KERNELS = [
    'naive', 
    'shared_mem', 
    'thread_tiling'
]
# ===========================================

def parse_ncu_csv(filepath):
    if not os.path.exists(filepath):
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)

    with open(filepath, 'r') as f:
        lines = f.readlines()

    csv_lines = [line for line in lines if not line.strip().startswith("==")]
    
    header_idx = -1
    for i, line in enumerate(csv_lines):
        if '"Metric Name"' in line and '"Metric Value"' in line:
            header_idx = i
            break
    
    if header_idx == -1:
        print("Error: Could not find valid CSV header.")
        sys.exit(1)

    csv_content = "".join(csv_lines[header_idx:])
    
    try:
        df = pd.read_csv(io.StringIO(csv_content), thousands=',') 
        df['Metric Value'] = pd.to_numeric(df['Metric Value'], errors='coerce')
    except Exception as e:
        print(f"Error parsing CSV: {e}")
        sys.exit(1)
        
    return df

def process_data(df):
    def parse_dim(dim_str):
        if not isinstance(dim_str, str): return 0
        m = re.search(r'\((\d+),', dim_str)
        return int(m.group(1)) if m else 0

    df['Grid_X'] = df['Grid Size'].apply(parse_dim)
    df['Block_X'] = df['Block Size'].apply(parse_dim)

    # --- MatrixSize 计算修复 ---
    df['MatrixSize'] = df['Grid_X'] * df['Block_X']
    tiling_mask = df['Kernel Name'].str.contains('tiling', case=False, na=False)
    if tiling_mask.any():
        df.loc[tiling_mask, 'MatrixSize'] = df.loc[tiling_mask, 'Grid_X'] * 128
    # -------------------------

    def clean_name(name):
        name = str(name).split('(')[0]
        name = name.replace('matmul_', '').replace('_kernel', '')
        return name
    df['Kernel Short'] = df['Kernel Name'].apply(clean_name)

    # === [关键修改] 过滤算法 ===
    if TARGET_KERNELS:
        # 打印一下当前的过滤目标，方便调试
        print(f"Applying filter: Only plotting kernels in {TARGET_KERNELS}")
        
        # 过滤 DataFrame
        original_count = len(df)
        df = df[df['Kernel Short'].isin(TARGET_KERNELS)]
        new_count = len(df)
        
        if df.empty:
            print(f"Warning: No data left after filtering! Check your kernel names in TARGET_KERNELS.")
            print(f"Available kernels in CSV: {df['Kernel Short'].unique()}")
            sys.exit(1)
    # ==========================

    metrics_map = {
        'gpu__time_duration.sum': 'Time_ns',
        'sm__throughput.avg.pct_of_peak_sustained_elapsed': 'SM_Total',
        'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed': 'Mem_DRAM',
        'sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active': 'Pipe_LSU (Inst)',
        'sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active': 'Pipe_FMA (Math)',
        'smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct': 'Stall_MIO (SharedMem)'
    }
    
    df_filtered = df[df['Metric Name'].isin(metrics_map.keys())].copy()
    df_filtered['Metric Name'] = df_filtered['Metric Name'].map(metrics_map)

    pivot_df = df_filtered.pivot_table(
        index=['MatrixSize', 'Kernel Short'], 
        columns='Metric Name', 
        values='Metric Value',
        aggfunc='mean'
    ).reset_index()

    if 'Time_ns' in pivot_df.columns:
        pivot_df['Time_ns'] = pivot_df['Time_ns'].replace(0, np.nan)
        pivot_df['GFLOPS'] = (2 * pivot_df['MatrixSize']**3) / pivot_df['Time_ns']
    
    return pivot_df

def plot_analysis(df, output_path):
    sns.set_theme(style="whitegrid", rc={"axes.grid": True, "grid.linestyle": "--"})
    
    # 获取过滤后存在的 Kernel，生成颜色盘
    unique_kernels = sorted(df['Kernel Short'].unique())
    palette = sns.color_palette("bright", len(unique_kernels))
    kernel_palette = dict(zip(unique_kernels, palette))
    
    possible_cols = ['Pipe_LSU (Inst)', 'Pipe_FMA (Math)', 'Stall_MIO (SharedMem)', 'SM_Total', 'Mem_DRAM']
    valid_cols = [c for c in possible_cols if c in df.columns and df[c].notna().any()]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True)

    # --- Part 1 ---
    if 'GFLOPS' in df.columns and df['GFLOPS'].notna().any():
        sns.lineplot(
            data=df, x='MatrixSize', y='GFLOPS', 
            hue='Kernel Short', style='Kernel Short', 
            palette=kernel_palette, markers=True, dashes=False, linewidth=2.5, ax=ax1
        )
        ax1.set_title('Part 1: Performance Comparison (GFLOPS)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('GFLOPS', fontsize=12)
        ax1.legend(title='Kernel Version', loc='upper left')

    # --- Part 2 ---
    if len(valid_cols) > 0:
        df_melt = df.melt(id_vars=['MatrixSize', 'Kernel Short'], value_vars=valid_cols, 
                          var_name='Metric', value_name='Utilization')
        
        sns.lineplot(
            data=df_melt, x='MatrixSize', y='Utilization', 
            hue='Kernel Short', style='Metric',
            palette=kernel_palette, markers=True, dashes=True, linewidth=2.0, markersize=8, ax=ax2
        )
        ax2.set_title('Part 2: Pipeline Analysis (Color=Algorithm, Marker=Metric)', fontsize=14, fontweight='bold', color='darkred')
        ax2.set_ylabel('Utilization / Stall Ratio (%)', fontsize=12)
        ax2.set_ylim(0, 105)
        ax2.legend(bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0, title='Legend')
    else:
        ax2.text(0.5, 0.5, "No Valid Pipeline Data Found", ha='center', va='center')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    print("Parsing CSV...")
    df = parse_ncu_csv(INPUT_FILE)
    print("Processing Data...")
    df_clean = process_data(df)
    print("Generating Plot...")
    plot_analysis(df_clean, OUTPUT_FILE)