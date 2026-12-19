[English](README.md) | [简体中文](README_zh.md)

# Weave：面向 MoE Megakernel 的路由自适应运行时调度

Weave 是一个 C++/CUDA/HIP 实现的融合 MoE Megakernel 系统，基于
[DeepGEMM](https://github.com/DeepSeek-AI/DeepGEMM) 构建。它把 Dispatch、GEMM1、GEMM2、Scatter
与尾部 Combine 放在一次 kernel launch 内执行，并**按每一步的实际路由**选择 kernel 配置。

论文：[Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels](https://arxiv.org/abs/2611.27765)
（arXiv:2611.27765）。

## 解决什么问题

把 MoE 算子融合起来，跨卡通信才能与矩阵计算重叠。重叠效果由 Token 路由决定，而路由每一步都在变。

即使全局 Token 数 `S` 固定，路由分布仍会改变：

- 本卡有多少专家被激活，也就是专家权重需要从 HBM 流式读取多少遍；
- 在给定分块高度下，每个专家产生多少个 M tile；
- 有多少行来自远端 rank，其中有多少是重复的 `(源 rank, token)` 对；
- 哪个 rank 是瓶颈——一步的结束时间由最慢的 rank 决定。

因此同样是 `S`，两步可能偏好不同的分块形状和不同的通信配置。按 `S` 查表无法表达这种差异。
Weave 先把每个候选配置实测一次，再在实时路由上求值一个轻量代价模型，取其中**已验证**的最快变体。

![Weave 系统设计总览](docs/figures/weave_design_overview.png)

## 支持的硬件与精度

| 平台 | 架构 | 语言 | 精度（`WEAVE_PRECISION_MODE`） |
|---|---|---|---|
| NVIDIA SM100 / SM103 | Blackwell；SM 数从设备读取（实测 SM103 为 148） | CUDA C++ | `0` = `fp8xfp4`（默认）、`1` = `fp4xfp4`（NVFP4）、`3` = `bf16` |
| NVIDIA H20 | SM90，78 SM | CUDA C++ | `2` = `fp8xfp8` |
| AMD MI308X | CDNA3 gfx942，80 CU | HIP C++ | FP8，单机 EP8 与双机 EP16 |

模式既可写数字码也可写名字：`nvfp4` → `fp4xfp4`，`fp8` → `fp8xfp8`，`bf16xbf16` → `bf16`，
大小写不敏感。SM10x 接受 0/1/3 并拒绝 2；SM90 只接受 2。不匹配会在分配任何 buffer 之前抛出
`ValueError`。

`fp8xfp4` 指 FP8 激活 × MXFP4 权重，`fp4xfp4` 指两侧都是 NVFP4。这是两种不同的数值格式，
下面的性能表**逐系统标注**了精度。

## 安装

pip 包名为 **`weave-moe`**（导入名 `weave_moe`，命令行 `weave-moe`）。它与上游
`deep_gemm` / `sgl-deep-gemm` 可同环境共存：扩展模块名不同（`weave_moe._C`，Linux 下启用
`-Wl,-Bsymbolic` 与版本脚本隔离符号）、JIT 缓存根目录不同（`~/.cache/weave_moe/jit`）、
环境变量前缀不同（只用 `WEAVE_*`，不写 `DG_*`）。

### 环境要求

| 组件 | 支持范围 |
|---|---|
| Python | >= 3.10 |
| PyTorch | >= 2.6，NVIDIA 用 CUDA 版 / AMD 用 ROCm 版 |
| CUDA 工具链（`nvcc`） | 12.8+ / 13.x，与 PyTorch 的 CUDA 大版本一致 |
| GPU | NVIDIA SM90（H20）/ SM100（`B200`）/ SM103（`B300`）；AMD `gfx942`（MI308X） |
| ROCm（仅 AMD） | 6.4+ / 7.x，需 `hipcc`/`clang` 与 `aiter_meta` CK 头树 |
| 构建依赖 | `setuptools>=64`、`wheel`；构建环境里必须能 import `torch` |

`nvcc` 需在 `PATH` 上（或设置 `CUDA_HOME`）：kernel 在运行时 JIT 编译，wheel 内已自带所需的
CUTLASS/CuTe 与 Weave 头文件。编译 `weave_moe._C` 扩展需要支持 C++20 的编译器。

### 从 wheel 或 sdist 安装

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch                      # CUDA/ROCm 版，需事先装好
pip install --no-build-isolation weave_moe-0.1.0-*.whl
# 或从源码分发包安装（现场编译 weave_moe._C，需要 nvcc + torch）：
pip install --no-build-isolation weave_moe-0.1.0.tar.gz
```

sdist 必须加 `--no-build-isolation`，以便构建链接当前环境已安装的 PyTorch。若构建 CUDA wheel
时找不到 CUDA 版 PyTorch 会直接报错，避免静默产出不含 kernel 的空包；确实需要构建纯 Python
CPU/ROCm 包时，请显式设置 `WEAVE_SKIP_CUDA_BUILD=1`（或 `WEAVE_TARGET=rocm`）。

### 从 git 源码安装

```bash
git clone --recurse-submodules https://github.com/ziyuhuang123/weave.git
cd weave
# 如果 clone 时没加 --recurse-submodules：
git submodule update --init --recursive

pip install --no-build-isolation .
```

源码构建需要 `third-party/cutlass` 与 `third-party/deep_jit` 两个子模块；sdist 已内含它们提供的
头文件。

要跑内核请用**非 editable** 安装。构建会把 CUTLASS/CuTe 头文件拷进包内的 `weave_moe/include/`，
运行期 JIT 就对着这个目录编译。`pip install -e .` 不会把头文件放进源码树，因此 editable 安装
能 import，但每次内核启动都会报
`fatal error: cutlass/arch/barrier.h: No such file or directory`。editable 安装只适合纯 Python
工作（selector、cost model、CLI），详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

AMD EP16 内核走独立的构建器
`weave_moe/include/deep_gemm/impls/amd/ep16/build_port.py`，需要 ROCm 工具链。

sdist 与 wheel 只包含运行时包。`scripts/`、`tests/`、`examples/`、`docs/`、`results/`、
`data/`、`ablation/`、`baselines/` 在 git 仓库里，但已从发行包中裁掉（见
[MANIFEST.in](MANIFEST.in)）。因此下文凡是点到这些目录的命令和 receipt 链接，都需要
[git checkout](https://github.com/ziyuhuang123/weave)，装好的包里没有。

### 验证安装

以下命令请在源码目录之外执行：

```bash
python -c "import weave_moe; print(weave_moe.__version__, weave_moe._HAS_CUDA_EXT)"
weave-moe info                                   # 版本、GPU 指纹、工具链、已缓存/内置配置
```

构建变量与纯 CPU 测试见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 最小示例

每张 GPU 一个进程，专家并行度等于进程组的 world size。

```python
import torch
import torch.distributed as dist
from weave_moe.mega import SymmBuffer, weave_mega_moe

dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)

E, K, H, I = 512, 10, 8192, 2048   # 专家数、top-k、hidden、intermediate
tokens = 128                       # 本卡 token 容量

# buffer 必须按将要运行的精度构建。
buf = SymmBuffer(dist.group.WORLD, E, tokens, K, H, I, mma_type="fp8xfp4")

# y 是输出张量；l1_weights / l2_weights 是后端要求的权重元组。
# num_global_tokens 是全部 rank 的 token 总数（各卡必须传同一个值）。
# 它让运行时选参把路由采样立即缩放到当前步；不传则每 16 步才重采样一次，
# token 数变化时选参最多滞后 16 步。
weave_mega_moe(y, l1_weights, l2_weights, buf, mma_type="fp8xfp4", site=0,
               num_global_tokens=tokens * world)
```

面向推理框架（如 SGLang，详见 [docs/SGLANG_INTEGRATION.md](docs/SGLANG_INTEGRATION.md)）的
顶层稳定接口位于 `weave_moe`，导出 `supports_moe_config`、`allocate_symm_buffer`、
`transform_moe_weights`、`weave_mega_moe` 与 `WeaveConfig`。

函数签名：

```python
weave_mega_moe(y, l1_weights, l2_weights, sym_buffer, mma_type=None, *,
               precision_mode=None, routing_stats=None, num_global_tokens=None,
               tokens_uniform=None, site=None, config=None, **kwargs)
```

其余关键字参数原样转发给所选后端。`site` 用于在多层共享同一对称 buffer 时按层隔离选择器
状态；`config` 可直接传入不可变 `WeaveConfig` 到 C++，不修改 `os.environ`。`num_global_tokens`
是全部 rank 的 token 总数（所有 rank 必须传同一个值）：它把周期路由采样立即缩放到当前步，
token 数变化当步生效，而不是等到下一次采样（采样周期 16 步）。不传时，多卡 cost-model 选参
在本卡 token 数与采样那一步相差超过 20% 时会警告一次。**不要把本卡 token 数当全局值传**：
各卡会选出不同变体，首次调用的跨卡一致性核对会直接报错。`tokens_uniform=True` 表示调用者
担保各卡本地 token 数相同，按「本卡 token 数 × 卡数」推导全局值；担保不成立时同样触发该核对报错。

上面那段是示意代码：`y`、`l1_weights`、`l2_weights` 由你的框架提供。包含权重构造、PyTorch
参考实现与正确性校验的**完整可运行程序**，请先看 [`examples/`](examples/README.md)：

```bash
# 单机多卡最小 MoE，对照 PyTorch 参考实现校验（SM100/SM103，bf16）
torchrun --nproc_per_node=4 examples/minimal_multigpu.py

# 在本机标定 cost model，然后预览选参
examples/calibrate_costmodel.sh --ep 8 --model qwen3.8-2.4t
examples/calibrate_costmodel.sh --offline-demo      # 只跑 L2 预览，不需要显卡

# 框架式接入：能力检查、权重加载、Prefill + CUDA Graph Decode
torchrun --nproc_per_node=4 examples/framework_integration.py
```

各平台测试入口覆盖量化精度与更大形状：

```bash
# SM100 / SM103，FP8 x MXFP4，8 卡
python tests/test_mega_moe.py --num-processes 8 --num-max-tokens-per-rank 1024 \
    --num-tokens 1024 --hidden 8192 --intermediate-hidden 2048 \
    --num-experts 512 --num-topk 10 --num-shared-experts 0 --mma-type fp8xfp4

# SM100 / SM103，NVFP4
python tests/test_nvfp4_mega_moe.py --num-processes 8 --num-max-tokens-per-rank 1024 \
    --num-tokens 1024 --hidden 8192 --intermediate-hidden 2048 \
    --num-experts 512 --num-topk 10 --num-shared-experts 0

# H20 SM90 形状覆盖套件
python tests/bench_h20_ep8.py --num-processes 8
```

## 性能

3 类硬件 × 6 个 MoE 模型 × 5 档全局 Token 数 `S ∈ {16, 128, 1024, 8192, 16384}`，
真实 ShareGPT 路由，共 90 格。数据出处：
[`results/bound_utilization_90cells_3hw.json`](results/bound_utilization_90cells_3hw.json)。

**各系统精度并不相同。** SM103 上这张表**不是同精度对比**，请把精度列和加速比列一起看。

| 平台 | Weave 精度 | 对比基线 | 基线精度 |
|---|---|---|---|
| 8× NVIDIA SM103（148 SM），EP8 | **NVFP4 × NVFP4** | DeepGEMM-MegaMoE | **FP8 × MXFP4** |
| | | FlashInfer、SGLang、mKernel、FlashMoE、NanoFlow | 已发布回执中未记录 |
| 8× NVIDIA H20（SM90），EP8 | FP8 × FP8 | DeepGEMM-MegaMoE、FlashInfer | FP8 × FP8 |
| 16× AMD MI308X（CDNA3），双机 EP16 | FP8 × FP8 | AITER-1stage、vLLM（RCCL + 2-stage CK） | FP8 × FP8 |

加速比相对**同一格内最快的基线**。瓶颈资源利用率定义为
`100 · T_bound / 实测时延`，其中 `T_bound` 取最慢 rank 上 HBM 带宽、跨卡互连、峰值算力三项下界
的最大值，且**只用理论峰值**。

| 平台 | 格数 | 加速比几何平均 | 加速比峰值 | 利用率几何平均 | 利用率峰值 | Weave 最快格数 |
|---|---:|---:|---:|---:|---:|---:|
| SM103（148 SM），EP8 | 30 | **1.219×** | **1.97×** | 32.5% | 64.4% | 30 / 30 |
| H20（SM90），EP8 | 30 | **1.212×** | **1.61×** | 53.6% | 85.5% | 30 / 30 |
| MI308X（CDNA3），双机 EP16 | 30 | **1.875×** | **2.87×** | 16.1% | 81.5% | 30 / 30 |

**MI308X EP16 这一行是三个 Weave 内核构建逐格取最优的结果，不是同一个构建。** 它的来源 CSV
里 18 格标 `v70`、11 格标 `v30`、1 格标 `v31`；在这 12 个非 `v70` 格上，champion `v70` 内核
**全部更慢**（−40.31 % 到 −4.15 %）。细节、一格与两份回执都对不上的数字、以及 champion 回执
排除掉的那一列基线，见
[docs/benchmarks.md](docs/benchmarks.md#mi308x-ep16-the-30-published-cells-are-a-per-cell-best-of-across-three-kernel-builds)。

![6 模型 × 5 batch size 的三硬件端到端加速比](docs/figures/weave_eval_3hw_speedup.png)

![同样 90 格上的瓶颈资源利用率](docs/figures/weave_bound_utilization_3hw.png)

**同精度**对比见 [docs/benchmarks.md](docs/benchmarks.md) 的 GC-MoE EP4 表：H20 上 FP8 × FP8、
SM103 上 FP8 × MXFP4，回文配对窗口，`num_shared_experts = 0`。

在 git checkout 里，不用显卡即可复算上面每一个数字：

```bash
python scripts/verify_docs_numbers.py
```

## 代价模型怎么用

选参在全部四种精度（`fp8xfp4`、`fp4xfp4`、`fp8xfp8`、`bf16`）上自动生效。只要启动时未设置
`WEAVE_*` 调参变量且未显式传入 `config=`，`weave_mega_moe` 就会基于全规约路由特征求值实测
代价模型，并把不可变 `WeaveConfig` 直接传给 C++（绝不改写 `os.environ`）。特征由
`PeriodicEngine` 每 `RECOMPUTE_N=16` 步批量重取一次，非重算步直接返回缓存结果：
零 collective、零 D2H。

包内 `weave_moe/mega/profiles/` 已内置 6 个参考模型在 SM103 EP4（`fp8xfp4`、`fp4xfp4` 及 2 个
`bf16`）、SM100（B200）EP4（`fp8xfp4`）、H20 EP8（`fp8xfp8`）与 MI308X EP8（`fp8xfp8`）上的标定
profile。四个平台族还各自内置一份 L0 硬件 profile（`hw__*`）与硬件模型部署文档（`hwmodel__*`），
供下面选择顺序里的 `hwmodel` 档在完全没有逐模型标定时选参。遇到新的 GPU 型号、
EP 规模或模型形状时，标定一次即可：

```bash
# L0：实测本机硬件常数。用实际部署的 EP 规模；peer 测试至少需要 2 张可见 GPU。
weave-moe hwprobe --ep 8

# L1：在 L0 之上，为某个模型形状标定所有已编译变体。
weave-moe calibrate --model qwen3.8-2.4t --ep 8 \
    --hw-profile ~/.cache/weave_moe/costmodel/hw__<hw_id>.json
```

`--model` 接受 `weave_moe.mega.fingerprint.MODEL_PRESETS` 里的全部 12 个预设：6 个参考形状
`qwen3.8-2.4t`、`qwen3.5-35b`、`qwen3.5-122b`、`qwen3.5-397b`、`minimax-m3`、`dskv4-flash`，
以及 6 个公开模型形状 `qwen3-235b`、`qwen3-30b-a3b`、`qwen2-57b`、`deepseek-v3`、`glm-4.5`、
`minimax-m2`。别名（`qwen3.8-max`、`dsv3`、`glm4.5` 等）与 `_`/空格写法都归到同一形状，也接受
显式的 `E<数>_K<数>_H<数>_I<数>` 元组。名字不认识时抛 `KeyError` 并列出全部合法预设。
也支持 `--hf-config` 读取 HuggingFace `config.json`，或显式传
`--num-experts / --top-k / --hidden-size / --intermediate-size`。

用户标定 profile 写入 `~/.cache/weave_moe/costmodel/`（优先于包内 `weave_moe/mega/profiles/`
加载）。归档标定与验证回执在 [`results/costmodel/`](results/costmodel/)。

选择顺序（`RuntimeSelector.select`，`weave_moe/mega/selector.py`）：

1. 显式传入 `config=WeaveConfig(...)` → 原样使用（`source="explicit"`）。
2. 启动环境中设置了任何 `WEAVE_*` 调参变量 → 手动模式（`source="manual"`）。
3. `WEAVE_COSTMODEL=0` → 编译默认值（`source="disabled"`）。
4. 存在匹配的 `OpProfile`（用户目录或包内置）→ 代价模型选参（`source="costmodel"`）。
   路由特征由 `PeriodicEngine` 每 `RECOMPUTE_N=16` 步重取一次，其余步返回缓存选参，
   不发 collective、不做 D2H。
   **实测 kernel 时间表优先于拟合公式**：`weave_moe/mega/measured/` 里若有该 plan 的实测表，
   就用查询 token 档上各变体的原始 kernel 耗时直接决定（`source="measured"`；decode 固定配置
   路径为 `"measured_decode"`；还没有采样但传了全局 token 提示时为 `"measured_nosample"`；
   表判定保留编译默认时为 `"measured_default"`），不涉及任何公式外推。只有没有实测表可用时，
   才走拟合的 `costmodel` / `hwmodel` 排序。
   decode 尺寸的步（全局一致的 `num_global_tokens <= 128`）走另一条固定配置路径：每个 token 桶
   一份缓存配置，零特征提取、零 collective（`source="decode_fixed"`；由实测表决定时为
   `"measured_decode"`）。
5. 该形状没有逐模型标定、但存在对应 `(hw_id, precision)` 的硬件模型部署文档 →
   **论文式硬件模型选参**（`source="hwmodel"`）。公式在 C++（`_C.select_hwmodel_from_vec`）里跑，
   与 Python 参考逐位相同，所有与路由无关的系数在 profile 加载时一次性预计算（每次选参约 16 µs）。
   候选按形状做合法性过滤，并受「残差推导的守卫」约束：预测收益不超过留出法误差时保留主机启发式的
   动态 `BLOCK_M`。这条路径**不需要逐模型标定**，只需要本机的 L0 硬件 profile（`weave-moe hwprobe`）。
6. 连硬件 profile 也没有 → 编译期主机默认配置（`source="compiled_default"`），并一次性提示运行
   `weave-moe hwprobe --ep <N>`。
7. CUDA Graph 捕获阶段 → 复用 `(sym_buffer, site)` 捕获前固定的配置（`source="graph_pinned"`），
   不发 collective。

在 B200 EP4（`fp8xfp4`，6 模型 × 200 步 × 5 轮交替）上，**不做任何逐模型标定**的硬件模型
（留出法硬件参数、只用合成路由拟合）比**官方上游 `09e7d8e`** 在全部 6 个模型上都更快：
全序列几何平均 **+8.69%**（1.0869×），去掉前 2 步 **+10.74%**（1.1074×）；与逐步最优臂（oracle）
的差距在去掉前 2 步的口径下是 **0.6%**，全序列口径下是 **2.26%**（两个口径不可互换）。
相对编译期默认是 1.099×（全序列）/ 1.106×（去前 2 步），与逐模型标定的 costmodel 相差 <0.1%。
硬件常数由 `weave-moe hwprobe` 实测（每台机器跑一次生成 L0 profile）；其中直接实测的 `B_mem`
在拟合里被钉住，这**改善**了留出法 regret（B200 平均 2.72%→2.19%）。见
[`results/costmodel/hwmodel/b200_accept/summary.md`](results/costmodel/hwmodel/b200_accept/summary.md)
与 [docs/cost-model.md](docs/cost-model.md)（每个硬件量的来源）。

在 H20 EP8 参考网格（6 模型 × 24 格）上，所选臂与实测最优臂之比的几何平均为 1.0008–1.0119，
单格最大 regret 为 19.37%（单格 `qwen3.5-397b` S=256 `zipf:1.5`，照实列出）。在 H20 留出集
（6 模型 × 9 格，S ∈ {2048, 6144, 12288} × zipf ∈ {0.7, 1.2, 2.0}，标定从未使用）上，六个模型
全部通过「几何平均 ≤ 1.02、最大 regret ≤ 5%」（实测 0.15%–4.90%）。在 SM103 EP4 留出集上，`fp8xfp4` 54 格几何平均 1.01159 / 最大 regret
4.94%（[`results/costmodel/knobs_b300/`](results/costmodel/knobs_b300/)），`fp4xfp4`/`bf16`
8/8 全部通过「几何平均 ≤ 1.02、regret ≤ 5%、不比 `compiled_default` 慢」这三条
（[`results/costmodel/b300_ep4_fp4/`](results/costmodel/b300_ep4_fp4/)）。同一批回执里更宽的
24 格参考网格上是 **6/8**，其中两组几何平均略慢于编译默认，详见
[docs/benchmarks.md](docs/benchmarks.md#sm103-ep4-quantized-modes-the-reference-grid-is-weaker-than-the-holdout-grid)。
这些是**离线成本模型**口径：用该格自身的路由选出臂，再与实测各臂比较；不是对运行期实际发射
臂的断言——运行期用的是上一个重算步的特征，实测差距见
[docs/benchmarks.md](docs/benchmarks.md#runtime-vs-offline-selection-on-the-holdout-grids)。
`fp8xfp4` 的 54 格留出集中有 8 格比 `compiled_default` 慢（整体几何平均 0.97178，即平均更快）。

**MI308X EP8 没有达到这个标准。** 它的内置 profile 照常发布与使用，但两份验证报告都记录
`all_pass: false`：预测与实测的排序相关性（Spearman）在两个网格的全部模型上都低于 0.8，
单格 regret 留出集最高 9.35%、参考集最高 17.69%。几何平均上没有任何模型比
`compiled_default` 慢。详见
[docs/benchmarks.md](docs/benchmarks.md#mi308x-ep8-cost-model-validation-does-not-pass-the-published-gates)。

公式与一个完整真实算例见 [docs/cost-model.md](docs/cost-model.md)。

## 调度维度

Weave 暴露 14 个公开 `WEAVE_*` 参数，分属三个正交维度：

- **空间（5）**——Dispatch 与 Scatter 各自独立的活跃 SM/CU 子集、单 SM 内分配给通信的 warp 数、
  以及 MI308X 的单 CU wave 配比。
- **时间（3）**——首部协助拉取配额、tile 粒度就绪发布、以及 FC2 scatter 归属（释放后的通信 warp
  还是尾声）。
- **实现（6）**——数值格式、GEMM1 与 GEMM2 各自独立的分块/流水级数/尾声配置、寄存器拉取宽度、
  跨卡拉取去重、scatter staging 通路。

![多粒度空间切分与动态时间角色切换](docs/figures/weave_design_rolegraph.png)

## 14 个 WEAVE_* 参数

Weave 通过统一的 **14 个参数（空间 5 / 时间 3 / 实现 6）** 控制跨卡、跨 SM/CU、单 SM/CU 内配比，以及时间角色切换与四算子独立实现。未设置任何 `WEAVE_*` 调参变量且未显式传入 `WeaveConfig` 时，`RuntimeSelector` 会依据内置或本机标定 profile 与周期批量提取的路由特征，为 `fp8xfp4`、`fp4xfp4`、`fp8xfp8` 与 `bf16` 自动确定参数；启动前设置任何 `WEAVE_*` 调参变量或传入 `config=WeaveConfig(...)` 都会切换到显式配置。完整说明见 [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) 与 [docs/cost-model.md](docs/cost-model.md)。

### 空间维度（Spatial）

| 参数 | 分类 | 取值（`0` = 自动） | 作用机制 | 代码位置（`Host` / `Kernel`） |
|---|---|---|---|---|
| `WEAVE_DISPATCH_ACTIVE_SMS` | 空间 | `0=auto`，`D=1..N`（与 `K` 独立） | 跨 SM/CU 独立控制参与远端拉取的 SM/CU 数，其余单元立即预取并启动计算 | `csrc/apis/mega_moe_v2.cpp:392` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:467` |
| `WEAVE_SCATTER_ACTIVE_SMS` | 空间 | `0=auto`，`K=1..N`（与 `D` 独立） | 跨 SM/CU 独立控制参与异步 Scatter 发出的 SM/CU 数，尾部 Combine 仍用全卡单元 | `csrc/apis/mega_moe_v2.cpp:479` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:98` |
| `WEAVE_DISPATCH_WARPS` | 空间 | `0=auto`，`4`，`8` | 单 SM 内分配给远端 token 与缩放因子拉取的通信 warp 数 | `csrc/apis/mega_moe_v2.cpp:377` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:109` |
| `WEAVE_SCATTER_WARPS` | 空间 | `0=auto`，`4`，`8` | 单 SM/CU 内分配给异步 FC2 Scatter 跨卡写出的通信 warp/wave 数 | `csrc/apis/mega_moe_v2.cpp:484` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:99` |
| `WEAVE_CU_WAVE_SPLIT` | 空间 | MI308X：`auto, 0-8, 4-4, 8-0`；H20：`auto` 或 `E` | MI308X 单 CU 8-Wave64 通算配比；H20 GEMM1/GEMM2 专家任务流交错粒度 | `csrc/jit_kernels/heuristics/weave_knob_config.hpp:229` / `weave_moe/include/deep_gemm/impls/amd/ep8/megamoe_amd_ep8.hip:91` |

### 时间维度（Temporal）

| 参数 | 分类 | 取值（`0` = 自动） | 作用机制 | 代码位置（`Host` / `Kernel`） |
|---|---|---|---|---|
| `WEAVE_V_HEAD` | 时间 | `0=auto`，`N=1..65536` | 层首阶段计算/尾声 warp 临时协助远端拉取的任务配额，缩短首块 GEMM1 启动等待 | `csrc/apis/mega_moe_v2.cpp:434` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:88` |
| `WEAVE_READY_GROUP_SIZE` | 时间 | `0=整专家`，`1, 2, 4, 8, 16` | 按 `N` 个 `BLOCK_M` tile 粒度发布到达就绪信号，提前启动热点专家 GEMM1 | `csrc/apis/mega_moe_v2.cpp:444` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:89` |
| `WEAVE_SCATTER_OWNER` | 时间 | `0=epilogue_only`，`1=comm_only` | 中部 FC2 跨卡写出角色归属（尾声直写 vs 释放后的通信 warp 后台异步写出） | `csrc/apis/mega_moe_v2.cpp:466` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:91` |

### 单算子实现维度（Implementation）

| 参数 | 分类 | 取值（`0` = 自动） | 作用机制 | 代码位置（`Host` / `Kernel`） |
|---|---|---|---|---|
| `WEAVE_PRECISION_MODE` | 实现 | `0=fp8xfp4`，`1=fp4xfp4`，`2=fp8`，`3=bf16` | 选择 GEMM1/GEMM2 的张量核数值精度与指令格式 | `csrc/jit_kernels/heuristics/weave_knob_config.hpp:434` / `weave_moe/include/deep_gemm/scheduler/weave_knobs.cuh:621` |
| `WEAVE_GEMM1_CONFIG` | 实现 | `0=auto` 或 `BM[:STORE_BM[:BK[:ST[:EPI]]]]`（`EPI=0..4`） | 独立配置 GEMM1（FC1）分块尺寸、主循环流水级数与多级尾声寄存器流水 | `csrc/apis/mega_moe_v2.cpp:241` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:92` |
| `WEAVE_GEMM2_CONFIG` | 实现 | `0=auto` 或 `BM[...]`；v2 仅 STORE_BM 可异构 | FC2 独立存储高度；共享流水/描述符的非法异构组合在启动前拒绝 | `csrc/apis/mega_moe_v2.cpp:242` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:78` |
| `WEAVE_REG_PULL_BYTES` | 实现 | `0=SMEM`，NV/EP8 `1024/2048/4096`，MI308X EP16 `8192` | Dispatch 算子单轮寄存器直传拉取字节宽度，省出片上内存供更深 GEMM 流水使用 | `csrc/apis/mega_moe_v2.cpp:384` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:76` |
| `WEAVE_DEDUP_MODE` | 实现 | `0=off`，`1=on` | Dispatch 跨卡拉取去重：同一远端 token 命中多个本地专家时只拉一次并片内扇出 | `csrc/apis/mega_moe_v2.cpp:454` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:90` |
| `WEAVE_SCATTER_STAGING` | 实现 | `0=reg`，`1=smem`，`2=hbm` | Scatter 算子数据通路：多级寄存器直写（`reg`）、共享内存异步写出（`smem`）或显存缓冲预合并（`hbm`） | `csrc/apis/mega_moe_v2.cpp:472` / `weave_moe/include/deep_gemm/v2_inference/impls/sm100_fp8_fp4_mega_moe_inference.cuh:97` |

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 分层、host 选参、CTA-0 片上策略、三个维度 |
| [docs/WEAVE_TWO_LEVEL_FRAMEWORK.md](docs/WEAVE_TWO_LEVEL_FRAMEWORK.md) | L0/L1/L2 概览、选参优先级、各后端合法 `BLOCK_M` 集合 |
| [docs/cost-model.md](docs/cost-model.md) | L0 / L1 / L2、公式、完整算例、精度 |
| [docs/benchmarks.md](docs/benchmarks.md) | 测量口径、每张表的数据出处、复现步骤 |
| [docs/TUNABLE_PARAMETERS.md](docs/TUNABLE_PARAMETERS.md) | 脚本生成的参数参考 |
| [docs/AUTOTUNE_AND_TUNING_GUIDE.md](docs/AUTOTUNE_AND_TUNING_GUIDE.md) | 标定与调参流程 |
| [docs/SGLANG_INTEGRATION.md](docs/SGLANG_INTEGRATION.md) | SGLang 共存、符号隔离与服务化集成 |
| [docs/scaling-factor-format.md](docs/scaling-factor-format.md) | 量化后端的 scaling factor 布局 |
| [docs/PACKAGING.md](docs/PACKAGING.md) | 各平台依赖、sdist/wheel 内容、发布脚本 |
| [docs/faq.md](docs/faq.md) | 常见问题 |
| [CONTRIBUTING.md](CONTRIBUTING.md) | 构建、测试、改动规范 |
| [CHANGELOG.md](CHANGELOG.md) | 主要变更 |
| [baselines/README_zh.md](baselines/README_zh.md) | 基线安装与各平台对比臂 |
| [ablation/README_zh.md](ablation/README_zh.md) | 四臂消融、代价模型排序、profiler 采集 |
| [data/routing/README.md](data/routing/README.md) | 公开路由统计 |

WeaveProfiler 时间线在同一次执行中采集，片上软件轨迹与硬件计数器对齐：

![SM103 WeaveProfiler 软硬件时间线](docs/figures/weaveprofiler_sm103_timeline.png)

![H20 WeaveProfiler 软硬件时间线](docs/figures/weaveprofiler_h20_timeline.png)

![MI308X 16 卡 EP16 WeaveProfiler 软硬件时间线](docs/figures/weaveprofiler_mi308x_timeline.png)

## 限制

- **SM103 的端到端对比不是同精度。** Weave 在该平台跑 NVFP4 × NVFP4，而官方 DeepGEMM 臂默认
  FP8 × MXFP4。已发布回执没有记录 FlashInfer、SGLang、mKernel、FlashMoE、NanoFlow 的数值格式，
  因此这几列不作精度声明。
- **`fp4xfp4`（NVFP4）默认走 `v1` kernel 底子；`v2` 底子是显式选择且属实验性。**
  `allocate_symm_buffer` 对 `fp4xfp4` 取 `default_kb = "v1"`（`weave_moe/mega/__init__.py`）。
  设 `WEAVE_KERNEL_BASE=v2`（或在 `config=` 里传）才会选到逐字上游的 `v2_sgl` 底子，并发出
  `RuntimeWarning`：staging 现在会写该内核要求的逐 token 激活缩放，但 v2 **尚未在真实量化
  checkpoint 上端到端放行**，真实模型请用默认（v1）。[docs/v2_advantages.md](docs/v2_advantages.md)
  里「B200 NVFP4 defaults」一节描述的是这条**显式选择**的 v2 路径，不是 `fp4xfp4` 的默认路径。
  `fp8xfp4` 相反：默认就是 `v2` inference 底子，且在该精度上 `WEAVE_KERNEL_BASE=v1` 会被拒绝
  （v2 在 30 格 B200 EP4 ShareGPT 上全胜后旧内核已移除）；`bf16` 始终走 v1。
- **v2 NVFP4 的 FP8 combine 是显式开关，不是默认。** `WEAVE_V2_FP8_COMBINE=1` 打开官方自带的
  FP8 combine：跨卡回传流量约减半，但专家输出被量化成 FP8 再相加，结果不再与官方 BF16 combine
  逐位相同。它默认保持官方的关闭状态，cost model 绝不会自动选它，由调用方显式开启并承担量化误差；
  各卡必须一致（对称缓冲 rendezvous 强制各卡尺寸相同）。v2 NVFP4 唯一与官方不同的默认是输出逐位
  相同、按尺寸门控的 SIMT 拉取。详见 [docs/v2_advantages.md](docs/v2_advantages.md)。
- **Weave 并非总是更快。** 单机 MI308X EP8 上，统一 14 参数构建在完整 48 格消融网格上为官方基线的
  0.977×，优势集中在小 batch（`S ≤ 128` 为 1.768×）。在同精度 SM103 GC-MoE 扫描中，
  `S_rank = 128` 与 `256` 上也更慢。两项结果都写在
  [docs/benchmarks.md](docs/benchmarks.md)。
- **部分 SM103 候选因实测证据暂未放行。** 解耦 `BM1 != BM2` 分块、8-warp 通信与
  `WEAVE_READY_GROUP_SIZE > 0` 因正确性修复尚未合入而从候选集排除；`WEAVE_DEDUP_MODE=1` 在
  SM103 上保持默认 `0`（最热专家占比未进入 SM103 标定区分）；片上 Combine 预归约
  （`WEAVE_COMBINE_MERGE`）经实测每格均更慢（+24%..+172%）未合入，详见
  [docs/benchmarks.md](docs/benchmarks.md)。
- **启动环境中设置任何 `WEAVE_*` 调参变量都会关闭自动选参**，包括已不在公开 14 参数面内的变量。
  这些变量**仍然被内核消费**（是内部旋钮，不是失效旋钮），只是不在文档化的参数面里，代价模型也不
  对它们调参。`examples/` 里的启动预设导出了其中若干（`WEAVE_SM0_STREAM_SCHED`、
  `WEAVE_REDUCE_WARPS`、`WEAVE_REG_BALANCE`、`WEAVE_READY_QUEUE`、`WEAVE_COMBINE_SYNC_CHUNK`），
  因此预设跑出来是 `source="manual"`，详见 [examples/README.md](examples/README.md)。
- **上游原始测量数据未随仓库发布。** ledger 的 `sources` 列表 12 条中有 11 条指向仓库外的
  `paper_data/` 目录。已发布数字仍可从 shipped ledger 复算，但要从原始测量重建 ledger 则需要那些文件。
- **渲染图需要 Arial 字体。** 两个绘图脚本都会断言其存在，否则以
  `AssertionError: Arial font required` 退出；Arial 不可自由再分发，普通 Linux 主机需先自行安装。
  两个脚本默认都从已发布的 ledger 渲染，只有瓶颈利用率脚本的 `--rebuild` 模式才额外需要
  `WEAVE_PAPER_DATA_DIR` 指向未随仓库发布的上游测量数据。
- **只实测了上述三个平台**，其他架构不在覆盖范围内。
- **不作 EPLB 时延声明。** 已发布的 EPLB 数据只有路由统计：32 个冗余专家下平均 rank 不均衡度从
  1.361 降到 1.001，这不是端到端加速比。

## 引用

```bibtex
@misc{huang2026weaveroutingadaptiveruntimewarp,
      title={Weave: Routing-Adaptive Runtime Warp Scheduling for MoE Megakernels},
      author={Ziyu Huang and Yangjie Zhou and Chenhao Zhu and Hongzhe Yan and Tianwei Qiao and Sicheng He and Zihan Liu and Peng Yu and Shulai Zhang and Xingxun Tang and Xinhao Luo and Minyi Guo and Xiu Lin and Yinghao Yu and Guodong Yang and Liping Zhang and Shixuan Sun and Qingyun Chen and Jingwen Leng},
      year={2026},
      eprint={2611.27765},
      archivePrefix={arXiv},
      primaryClass={cs.DC},
      url={https://arxiv.org/abs/2611.27765},
}
```

## 许可证

MIT，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。本仓库派生自 DeepGEMM，保留其版权声明。
