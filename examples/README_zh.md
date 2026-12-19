# 可复现 Weave 配置预设（空间 / 时间 / 实现）

本目录提供 NVIDIA SM103、NVIDIA H20 与 AMD Instinct MI308X（单机 `EP8` 与双机 `EP16`）的可执行预设脚本与 WeaveProfiler 时间线渲染驱动，统一使用 [../docs/TUNABLE_PARAMETERS.md](../docs/TUNABLE_PARAMETERS.md) 中定义的 **14 个 `WEAVE_*` 参数**。

## 文件列表

可直接上手的完整示例（不 source 预设，自动选参保持开启）：

- `minimal_multigpu.py` — 最小的完整单机多卡 MoE：构造权重、调用 `weave_mega_moe`，
  并对照 PyTorch 参考实现校验结果。SM100/SM103，`bf16`。
- `calibrate_costmodel.sh` — L0 `hwprobe` → L1 `calibrate` → L2 `select`。
  `--offline-demo` 用随包 profile 跑 L2 预览，完全不需要显卡。
- `framework_integration.py` — 推理框架使用稳定公共门面的方式：能力检查、跨层复用一个
  对称缓冲区、加载期变换权重、eager Prefill，以及 Decode 的 CUDA Graph 捕获与重放。
  SM100/SM103，`bf16`。

手工调参预设与 profiler 驱动：

- `sm103_qwen38max_ep8_s1024.sh` — NVIDIA SM103（148-SM），`fp8xfp4` / `fp4xfp4`
- `sm103_qwen38max_ep4_s1024.sh` — 同上，EP4
- `h20_qwen38max_ep8_s1024.sh` — NVIDIA H20（78-SM），`fp8xfp8`
- `h20_qwen38max_ep4_s1024.sh` — 同上，EP4
- `mi308x_qwen38max_ep8_s1024.sh` — AMD MI308X（80-CU），单机 EP8
- `mi308x_qwen38max_ep16_s128.sh` — AMD MI308X（80-CU），双机 16 卡 EP16
- `mi308x_qwen38max_ep16_s16384.sh` — 同上，`S=16384`
- `profile_and_render_timeline.py` — 三维 `WEAVE_*` 参数表打印与 WeaveProfiler 时间线渲染驱动

## 快速上手

```bash
# 4 卡，对照 PyTorch 参考实现做正确性校验
torchrun --nproc_per_node=4 examples/minimal_multigpu.py

# 2 卡，每卡更多 token
torchrun --nproc_per_node=2 examples/minimal_multigpu.py --tokens 128

# 框架式接入，含 CUDA Graph Decode
torchrun --nproc_per_node=4 examples/framework_integration.py

# 代价模型选参预览，不需要显卡
examples/calibrate_costmodel.sh --offline-demo
```

`minimal_multigpu.py` 与 `framework_integration.py` 面向 SM100/SM103 `bf16`，在其他架构上会
打印明确提示后退出。H20、MI308X 以及量化的 `fp8xfp4` / `fp4xfp4` 模式，请用下面的预设或
`tests/` 下的测试入口。

## 使用这些预设前请注意

- **预设会关闭自动选参。** 脚本导出了若干已不在公开 14 参数面内的历史变量
  （`WEAVE_SM0_STREAM_SCHED`、`WEAVE_REDUCE_WARPS`、`WEAVE_REG_BALANCE`、`WEAVE_READY_QUEUE`、
  `WEAVE_COMBINE_SYNC_CHUNK`）。选择器把任何非豁免 `WEAVE_*` 变量都视为手动调参，因此运行预设时
  `Selection.source = "manual"`，代价模型不介入。想验证自动选参，请不要 source 这些预设。
- **有两个预设跑的不是文件名所写的形状。**
  - `h20_qwen38max_ep8_s1024.sh` 与 `h20_qwen38max_ep4_s1024.sh` 都默认
    `H20_FILTER=L3.h200_pro_m128`，实际运行 SM90 形状覆盖套件中 `hidden=7168`、
    `intermediate_hidden=3072`、`E=48×ranks`、`K=6`、每卡 128 token 的用例
    （`tests/test_mega_moe_sm90.py:402`），而不是 Qwen3.8-Max
    （`E=512, K=10, H=8192, I=2048`）`S=1024`。用 `H20_FILTER=...` 覆盖。
  - `sm103_qwen38max_ep4_s1024.sh` 传的是 `--num-experts 256 --num-topk 8 --hidden 7168
    --intermediate-hidden 2048`，即 `E=256, K=8, H=7168, I=2048`，不是 Qwen3.8-Max；
    脚本自己的头部注释写的就是这个形状。`sm103_qwen38max_ep8_s1024.sh` 确实跑
    Qwen3.8-Max（`E=512, K=10, H=8192, I=2048`），MI308X 各预设传的是 `--model qwen38max`。
- 预设是**手工调参示例**，不是论文表格的复现入口。复现步骤见
  [../docs/benchmarks.md](../docs/benchmarks.md)。

## 三维职责划分

| 维度 | 职责边界 | 统一 `WEAVE_*` 参数 |
|---|---|---|
| **空间维度（Spatial，5 个）** | 跨 SM/CU 异构配比、独立 Dispatch/Scatter 活跃单元子集与单 SM/CU 内 Warp/Wave 配比 | `WEAVE_DISPATCH_ACTIVE_SMS`、`WEAVE_SCATTER_ACTIVE_SMS`、`WEAVE_DISPATCH_WARPS`、`WEAVE_SCATTER_WARPS`、`WEAVE_CU_WAVE_SPLIT` |
| **时间维度（Temporal，3 个）** | 首部协助拉取、细粒度就绪起算与中部异步 Scatter 角色切换 | `WEAVE_V_HEAD`、`WEAVE_READY_GROUP_SIZE`、`WEAVE_SCATTER_OWNER` |
| **单算子实现（Implementation，6 个）** | GEMM1、GEMM2、Dispatch、Scatter 四算子各自独立的分块、多级流水与数据通路配置 | `WEAVE_PRECISION_MODE`、`WEAVE_GEMM1_CONFIG`、`WEAVE_GEMM2_CONFIG`、`WEAVE_REG_PULL_BYTES`、`WEAVE_DEDUP_MODE`、`WEAVE_SCATTER_STAGING` |

## Profiler 驱动

```bash
python examples/profile_and_render_timeline.py --preset sm103 --no-render
python examples/profile_and_render_timeline.py --preset h20 --no-render
python examples/profile_and_render_timeline.py --preset mi308x_ep8 --no-render
```
