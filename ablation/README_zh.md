[English](README.md) | [简体中文](README_zh.md)

# 消融实验与代价模型复现

本目录提供论文中渐进消融、代价模型评估、EPLB 兼容性与 WeaveProfiler 时间线采集的可执行脚本（所有脚本均支持 `--dry-run` 查看完整运行计划）。

## 1. 四臂渐进消融（Table IV）

四组实验臂依次移除空间调度（`-S`）、时间重叠（`-S-T`）与选择性跨卡去重（`-S-T-C`）：

| 预设编号 | 实验臂 | 空间自适应配比 | 时间角色重叠 | 选择性拉取去重 |
|---:|---|---:|---:|---:|
| 0 | `Weave` | 开 | 开 | 开 |
| 1 | `-S` | 固定默认配比 | 开 | 开 |
| 2 | `-S-T` | 固定默认配比 | 关 | 开 |
| 3 | `-S-T-C` | 固定默认配比 | 关 | 关 |

各实验臂相对于完整 `Weave` 预设的关键参数变化：

| 实验臂 | 参数增量（其余参数保持实验臂 0 取值） |
|---|---|
| `-S` | SM103：`WEAVE_SCATTER_WARPS=0`、`WEAVE_GEMM1_CONFIG=128`、`WEAVE_GEMM2_CONFIG=128`、`WEAVE_REG_PULL_BYTES=0`；H20：`WEAVE_GEMM1_CONFIG=0`、`WEAVE_GEMM2_CONFIG=0`；MI308X：`WEAVE_CU_WAVE_SPLIT=0-8` |
| `-T` | `WEAVE_V_HEAD=65536`、`WEAVE_READY_GROUP_SIZE=0` |
| `-C` | `WEAVE_DEDUP_MODE=0` |

查看或运行四臂消融：

```bash
python ablation/run_progressive_ablation.py --backend sm103 --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend h20 --presets 0,1,2,3 --dry-run
python ablation/run_progressive_ablation.py --backend mi308x --presets 0,1,2,3 --dry-run
```

每个实验臂自动使用独立的 `WEAVE_JIT_CACHE_DIR` 编译缓存目录以保证宏配置隔离。

统一 14 参数代码库上已发布逐格回执的配置有两个。下表的几何平均由
[`../scripts/verify_docs_numbers.py`](../scripts/verify_docs_numbers.py) 从逐格数据复算：

| 平台 | 格数 | `Weave` | `-S` | `-S-T` | `-S-T-C` |
|---|---:|---:|---:|---:|---:|
| NVIDIA H20 EP8 | 48 | 1.091 | 1.036 | 1.022 | 1.059 |
| NVIDIA H20 EP8，`S <= 128` | 12 | 1.194 | 1.111 | 1.102 | 1.105 |
| AMD MI308X EP8（单机） | 48 | 0.977 | 0.930 | 0.877 | 0.828 |
| AMD MI308X EP8，`S <= 128` | 12 | 1.768 | 1.501 | 1.387 | 1.348 |

回执：[`results/ablation/h20_ep8_48cells_progressive_ablation.json`](../results/ablation/h20_ep8_48cells_progressive_ablation.json)
与 [`results/ablation/mi308x_ep8_48cells_progressive_ablation.json`](../results/ablation/mi308x_ep8_48cells_progressive_ablation.json)。
两个网格均为 6 模型 x 8 档单卡 `S in {32, 128, 1024, 2048, 4096, 8192, 16384, 20000}`，
真实 ShareGPT true-prefix 路由。

如实解读这些结果：

- 单机 MI308X EP8 **整体比官方基线慢**（0.977x），优势集中在小 batch（`S <= 128` 为 1.768x）。
  单机 EP8 全部流量走节点内 xGMI，没有跨机 RDMA 瓶颈，因此可重叠的空间小得多。README 的 90 格
  端到端表用的是**双机 EP16**，是另一种配置。
- 四臂在 H20 上**不单调**：全网格 `-S-T-C`（1.059）优于 `-S-T`（1.022），因为中大批量下关闭
  `WEAVE_DEDUP_MODE` 可省去片内去重元数据开销。在 MI308X EP8 上四臂在每个批量区间都单调。

SM103 与 MI308X EP16 没有已发布的 48 格四臂回执，因此本页不对这两种配置作消融声明。
参见 [../docs/benchmarks.md](../docs/benchmarks.md)。

## 2. 代价模型选参精度验证

基于实测标定生成的 L1 `OpProfile` JSON 与 `tests/bench_costmodel_e2e.py` 多臂验证 JSON 评测代价模型的选参遗憾与预测误差：

```bash
python ablation/eval_cost_model_vs_oracle.py --op-profile op.json --oracle-json val.json
python ablation/eval_cost_model_vs_oracle.py --selftest
```

直接输出相对实测最优配置的命中率、几何平均/最大选择遗憾与逐格预测误差。

## 3. EPLB 专家负载均衡兼容性

Weave 与动态专家重布局（EPLB）正交叠加。本仓库已发布的是**路由统计**，不是端到端时延：
[`../data/routing/ep8_eplb/`](../data/routing/ep8_eplb/)。

[`eplb/summary.json`](../data/routing/ep8_eplb/eplb/summary.json) 共 22 个 workload
（6 个模型的 ShareGPT 路由，外加 COIG / Dolly / MetaMath 变体，配置 32 个冗余专家）。
按 workload 取平均的 rank 不均衡度（8 个 rank 上 `最大路由数 / 平均路由数`）：

| | 平均 rank 不均衡度 |
|---|---:|
| 原始放置 | 1.361 |
| 启用 EPLB（32 冗余专家） | 1.001 |

[`eplb/redundancy_sweep.json`](../data/routing/ep8_eplb/eplb/redundancy_sweep.json)
扫描 +0 / +8 / +16 / +32 / +64 个冗余专家。

本仓库没有已发布的 EPLB 端到端时延回执，因此这里不作 EPLB 加速比声明。

## 4. WeaveProfiler 软硬件对齐时间线采集与渲染

启用 `WEAVE_PROFILER_LEVEL=2` 同步采集片上周期级轨迹与硬件性能计数器，并渲染四面板总览图：

```bash
# NVIDIA (nsys 200 kHz GPU metrics + WeaveProfiler)
WEAVE_PROFILER_LEVEL=2 nsys profile --trace=cuda,nvtx,osrt --gpu-metrics-devices=all \
    -o results/profiler/sm103_run1 python tests/bench_b300_ep8.py --dry-run

# AMD (rocprofiler-sdk PMC + WeaveProfiler)
WEAVE_PROFILER_LEVEL=2 rocprofv3 --hip-trace --kernel-trace \
    -o results/profiler/mi308x_run1 -- python tests/bench_mi308x_ep8_ep16.py --ep 16 --dry-run

# 将 SW 记录与同一次运行的 HW 计数器配对。SW_DUMP 是 WEAVE_PROFILER_LEVEL=2 下
# 采集的 rank-0 tile-profiler dump（DG_MEGA_TILE_PROF）；
# --sw-pt 收 torch.save({"buf", "meta"}) dump，--sqlite 收 nsys 导出。
SW_DUMP=rank0_tile_prof.pt
python ablation/merge_sm103_nsys_swhw.py \
    --sw-pt "$SW_DUMP" --sqlite results/profiler/sm103_run1.sqlite \
    --out results/profiler/run.sw_hw.perfetto.json.gz
# AMD 对应步骤：ablation/export_mi308x_pmc_swhw.py SW_DUMP_BIN \
#     --pmc-bin PMC_BIN --pmc-json PMC_JSON -o results/profiler/run.sw_hw.perfetto.json.gz

# 渲染四面板 SW+HW 时间线 PNG（需 WEAVE_PROFILER_ROOT 指向 WeaveProfiler 检出目录）
python ablation/capture_weaveprofiler_timeline.py \
    --trace results/profiler/run.sw_hw.perfetto.json.gz \
    --out-png results/profiler/run.png
```

仓库内生成的三张硬件时间线图位于：
- `docs/figures/weaveprofiler_sm103_timeline.png`
- `docs/figures/weaveprofiler_h20_timeline.png`
- `docs/figures/weaveprofiler_mi308x_timeline.png`
