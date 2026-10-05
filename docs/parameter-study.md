# Double Buffer 参数对比实测（2026-09-06）

本次没有修改 kernel 或 benchmark 源码。重新执行 make，五次独立运行 ./build/matmul_test；每次每组一次热身、五次计时取平均。以下统计是五个“批次平均值”的统计，不是 25 个单次延迟的分布。四组各五轮均通过现有 cuBLAS 数值校验。

环境：RTX 3060 Laptop、CC 8.6、6 GiB 显存；NCU 2024.3.0；nvcc 构建目标 sm_86。启动前 GPU 正承担显示任务，nvidia-smi 显示约 19% 利用率；未保证独占。普通 benchmark 未锁频，配置顺序固定。

原始 M/N/K=3840/3841/3843；padding 后为 3840/3968/3968。GFLOPS 使用原始 2MNK，padding 与参考计算不计时。

## 普通 benchmark

| config | mean_ms | median_ms | min_ms | max_ms | stddev_ms | median_GFLOPS | validation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128/8/8 | 20.354 | 19.115 | 18.077 | 23.948 | 2.421 | 5930.77 | 5/5 PASS |
| 64/16/4 | 22.572 | 23.047 | 20.949 | 23.49 | 1.087 | 4918.88 | 5/5 PASS |
| 64/4/8 | 22.452 | 22.721 | 20.662 | 24.192 | 1.413 | 4989.37 | 5/5 PASS |
| 32/8/4 | 31.721 | 29.109 | 28.734 | 41.749 | 5.626 | 3894.49 | 5/5 PASS |

原配置 128/8/8 本次中位耗时最低；64/16/4 与 64/4/8 的中位耗时非常接近。前三组范围重叠，且 32/8/4 最后一轮有明显慢值，所有样本均保留，没有删除异常值。不能据此把上一轮 64/4/8 的领先认定为稳定提升；也不能认定本轮前三组已有稳定排名。

## NCU 核心指标

每组跳过第一次匹配启动（热身），采集第二次启动；按 per-launch-config 过滤，确认报告中恰好四个模板实例。主报告 clock-control=none、默认 cache-control=all、kernel replay，每组 31 passes。NCU 下程序打印的 CUDA Event 时间包含 profiler 扰动，未混入普通 benchmark 表。

| config | registers/thread | static_shared_KB | occupancy_pct | eligible_warps/scheduler | FMA_active_pct | LSU_active_pct | DRAM_pct | DRAM_read_GB | shared_load_bank_conflicts | NCU_time_ms | SM_clock_GHz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 128/8/8 | 168.0 | 16.384 | 16.657 | 0.959 | 53.136 | 31.467 | 32.907 | 2.257 | 236177695.0 | 22.804 | 1.323 |
| 64/16/4 | 64.0 | 16.384 | 66.015 | 2.57 | 50.738 | 59.633 | 72.593 | 4.334 | 241575.0 | 19.644 | 1.636 |
| 64/4/8 | 128.0 | 4.096 | 32.792 | 1.653 | 50.961 | 34.727 | 69.534 | 4.115 | 354263040.0 | 18.811 | 1.684 |
| 32/8/4 | 64.0 | 4.096 | 65.942 | 1.996 | 40.339 | 54.256 | 96.014 | 8.096 | 236533686.0 | 26.472 | 1.673 |

shared_KB 和 DRAM_GB 为 NCU 十进制单位；静态 shared 分别为 16/16/4/4 KiB，驱动另有每 block 1 KiB 开销。FMA/LSU 使用 active-cycle 口径，DRAM 使用 elapsed-cycle 口径，不能直接把两者相减或视为同一种百分比。

## 指标能验证什么

1. **32/8/4 的访存瓶颈有直接证据。** DRAM 吞吐达到 96.01%，读取 8.096 GB，约为原配置 2.257 GB 的 3.59 倍；FMA 活跃度降到 40.34%。虽然 occupancy 为 65.94%，仍是普通 benchmark 最慢组。输出 tile 边长由 128 缩到 32，跨 block 重复加载增加，与测得趋势一致。
2. **64/16/4 改善了寄存器限制和调度余量，但付出数据复用代价。** 寄存器从 168 降到 64/thread，occupancy 从 16.66% 升至 66.01%，eligible warps 从 0.96 升到 2.57/scheduler；但 DRAM 读取接近翻倍，LSU 从 31.47% 升到 59.63%，FMA 没有上升。因此 occupancy 提高不能单独证明吞吐提升。
3. **64/4/8 保留较大的线程 tile，但更频繁地换 K tile。** 寄存器 128/thread，occupancy 32.79%，FMA 50.96%，DRAM 69.53%。BK=4 时 K 阶段数为 992，原配置为 496；这增加异步提交和同步的次数。此次 shared load bank-conflict 计数约 3.54 亿，高于原配置 2.36 亿，说明 shared 访问布局也有代价；不能仅凭其某次延迟较低认定整体更优。
4. **128/8/8 以较低 occupancy 换取较好的输入复用。** 源码每个 K tile 输入为 2*BS*BK 个 float、计算为 2*BS²*BK FLOPs，忽略 C 写回及缓存时全局输入计算强度为 BS/4，即四组分别为 32/16/16/8 FLOP/byte。测得 DRAM 读取量随 BS 减小而增加，支持这个解释；原配置 FMA 活跃度还是四组最高的 53.14%。
5. **shared bank conflicts 是辅助证据，不是单独的排名规则。** 64/16/4 的冲突仅约 24 万，但仍没有显著赢过其他前三组；TT=4 的 shared→register 理论计算强度为 1 FLOP/byte，TT=8 为 2。冲突总数还受访问次数与编译生成指令影响，不能直接当作每条指令的冲突率。

## 时钟复核与可信范围

主 NCU 报告中四组 SM 频率为 1.323/1.636/1.684/1.673 GHz，并不相同。追加一次 clock-control=base、仅五项指标的单 pass 采集：

| config | NCU_time_ms | SM_clock_MHz | SM_cycles_million |
| --- | --- | --- | --- |
| 128/8/8 | 46.617 | 664.98 | 30.999 |
| 64/16/4 | 37.654 | 846.53 | 31.875 |
| 64/4/8 | 40.046 | 798.35 | 31.971 |
| 32/8/4 | 58.724 | 705.08 | 41.405 |

即使请求 base，实际测得频率仍不一致，因此不能宣称已完成同频对照。这个复核里前三组消耗约 31–32 百万 SM elapsed cycles，32/8/4 约 41.4 百万；支持最后一组效率较差，但 cycles 也受访存频率和等待影响，不是严格的归一化性能。

NCU 没有提供有效的 PC sampling stall 细分，报告提示缺少 smsp__pcsamp_sample_count；因此没有对 long scoreboard、barrier 等 stall 原因给出百分比结论。主报告中个别 L2 写 hit-rate 超过 100%，该类异常指标未用于分析。动态频率、非独占 GPU 与多 pass replay 限制了小差异的解释力度。

**结论：指标验证了“减小 block tile 增加访存”“寄存器下降提高 occupancy 但不保证更快”“32/8/4 接近 DRAM 饱和且更慢”等机制；没有验证 64/4/8 相对原配置稳定快 8.7%。要判断前三组的小幅优劣，需要独占且频率稳定的环境，以及交错/随机顺序的重复对照。**

## 文件与复现

- benchmark_1.csv ... benchmark_5.csv：原始输出；validation_*.log：校验日志。
- benchmark_all.csv：全部 20 条记录；benchmark_summary.csv：统计表。
- double_buffer.ncu-rep：完整可视化报告；ncu_raw.csv：原始指标；ncu_details.txt：NCU 分析。
- ncu_summary.csv：筛选后的指标表；clock_check.ncu-rep / clock_summary.csv：时钟复核。
- build.log：本次构建输出；summarize.py：表格与本报告生成脚本。

普通测试：

```bash
make
for run in 1 2 3 4 5; do
  ./build/matmul_test > result/parameter_comparison/benchmark_${run}.csv 2> result/parameter_comparison/validation_${run}.log
done
```

主 NCU 命令（重新采集时使用新报告路径，避免覆盖）：

```bash
ncu --kernel-name-base demangled -k 'regex:matmul_double_buffer_kernel<' \
  --filter-mode per-launch-config --launch-skip 1 --launch-count 1 \
  --clock-control none --section SpeedOfLight --section LaunchStats \
  --section Occupancy --section ComputeWorkloadAnalysis \
  --section MemoryWorkloadAnalysis_Tables --section SchedulerStats --section WarpStateStats \
  --export result/parameter_comparison/double_buffer \
  --log-file result/parameter_comparison/ncu_collection.log ./build/matmul_test
```

NCU 默认 replay 清缓存以及时钟控制限制参见 [NVIDIA Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。这也是区分普通 benchmark 时间和 NCU 诊断数据的原因。
