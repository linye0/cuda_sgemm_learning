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
# ===========================================

def parse_ncu_csv(filepath):
    if not os.path.exists(filepath):
        print(f"Error: File '{filepath}' not found.")
        sys.exit(1)

    with open(filepath, 'r') as f:
        lines = f.readlines()

    # 过滤掉 Nsight 的 Log 信息行
    csv_lines = [line for line in lines if not line.strip().startswith("==")]
    
    # 查找表头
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
        # 强制将 Metric Value 转为数字，遇到 "n/a" 变 NaN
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
    df['MatrixSize'] = df['Grid_X'] * df['Block_X']

    def clean_name(name):
        name = str(name).split('(')[0]
        name = name.replace('matmul_', '').replace('_kernel', '')
        return name
    df['Kernel Short'] = df['Kernel Name'].apply(clean_name)

    # --- 核心修改：映射新指标 ---
    metrics_map = {
        'gpu__time_duration.sum': 'Time_ns',
        'sm__throughput.avg.pct_of_peak_sustained_elapsed': 'SM_Total',
        'gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed': 'Mem_DRAM',
        
        # 使用基于指令的 LSU 指标 (Ampere)
        'sm__inst_executed_pipe_lsu.avg.pct_of_peak_sustained_active': 'Pipe_LSU (Inst)',
        
        # FMA 依然可以用 Cycles (如果不行再换 inst)
        'sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active': 'Pipe_FMA (Math)',
        
        # 新增：Shared Mem 拥堵程度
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
    sns.set_theme(style="whitegrid")
    
    # 动态检测可用列
    possible_cols = ['Pipe_LSU (Inst)', 'Pipe_FMA (Math)', 'Stall_MIO (SharedMem)', 'SM_Total', 'Mem_DRAM']
    valid_cols = [c for c in possible_cols if c in df.columns and df[c].notna().any()]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12), sharex=True)

    # --- 图 1: GFLOPS ---
    if 'GFLOPS' in df.columns and df['GFLOPS'].notna().any():
        sns.lineplot(data=df, x='MatrixSize', y='GFLOPS', hue='Kernel Short', style='Kernel Short', 
                     markers=True, linewidth=2.5, ax=ax1)
        ax1.set_title('Part 1: Performance (GFLOPS)', fontsize=14, fontweight='bold')
        ax1.set_ylabel('GFLOPS', fontsize=12)
        ax1.legend(loc='upper left')

    # --- 图 2: 瓶颈分析 ---
    if len(valid_cols) > 0:
        df_melt = df.melt(id_vars=['MatrixSize', 'Kernel Short'], value_vars=valid_cols, 
                          var_name='Metric', value_name='Utilization')
        
        sns.lineplot(data=df_melt, x='MatrixSize', y='Utilization', hue='Metric', style='Kernel Short',
                     markers=True, linewidth=2.5, ax=ax2)
        
        ax2.set_title('Part 2: Pipeline & Bottleneck Analysis', fontsize=14, fontweight='bold', color='darkred')
        ax2.set_ylabel('Utilization / Stall Ratio (%)', fontsize=12)
        ax2.set_ylim(0, 105)
        ax2.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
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
    
    # --- 打印数据摘要 ---
    print("\n--- Pipeline Analysis Summary (Last 5 runs) ---")
    
    display_cols = ['MatrixSize', 'Kernel Short']
    priority = ['GFLOPS', 'Pipe_LSU (Inst)', 'Stall_MIO (SharedMem)', 'Pipe_FMA (Math)', 'SM_Total', 'Mem_DRAM']
    for m in priority:
        if m in df_clean.columns:
            display_cols.append(m)
            
    if not df_clean.empty:
        pd.set_option('display.float_format', lambda x: 'N/A' if pd.isna(x) else '{:.2f}'.format(x))
        # 强制显示所有列
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)
        print(df_clean[display_cols].tail(5).to_string(index=False))
        
    else:
        print("No valid data found.")

    print("Generating Plot...")
    plot_analysis(df_clean, OUTPUT_FILE)