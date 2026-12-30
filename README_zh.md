[English](README.md) | [简体中文](README_zh.md)

# Weave

Weave 是一个基于 [DeepGEMM](https://github.com/DeepSeek-AI/DeepGEMM) 构建的路由自适应融合 MoE Megakernel 库（C++/CUDA/HIP）。它将 Dispatch、GEMM1、GEMM2、Scatter 与 Combine 融合在单次持久内核启动中，并根据实时 token 路由自适应选择运行参数。

## 支持平台

| 平台 | 架构 | 后端 | 精度模式 |
|---|---|---|---|
| NVIDIA B200 / B300 | Blackwell（`SM100` / `SM103`） | CUDA C++ | `fp8xfp4`、`fp4xfp4`、`bf16` |
| NVIDIA H20 | Hopper（`SM90`） | CUDA C++ | `fp8xfp8` |
| AMD MI308X | CDNA3（`gfx942`） | HIP C++ | `fp8xfp8` |

## 安装

```bash
git clone --recurse-submodules https://github.com/ziyuhuang123/Weave.git
cd Weave
pip install --no-build-isolation .
```

纯 CPU 开发与单测安装（代价模型、选参器、命令行与单元测试）：

```bash
WEAVE_SKIP_CUDA_BUILD=1 pip install --no-build-isolation .
```

## 基础检查

```bash
python -c "import weave_moe; print(weave_moe.__version__, weave_moe._HAS_CUDA_EXT)"
weave-moe info
```

## 离线路由回放

在源码目录中安装 `pytest` 后运行以下命令。可选的 JSON 报告按模型、形状、路由键和选中配置列出待补测项。
每项还包含实际加载的配置文件名、配置参数（`env`）、专家计数（`hist`）、各卡收到的远端行数（`r_in`）及去重后的远端 token 数（`u_in`）。
计时前请用原始工作负载核对这些数据。多个模型可能共用同一路由键，仅凭统计量无法恢复逐 token 的专家分配。

```bash
WEAVE_HOLDOUT_REPORT=../weave-holdout.json python -m pytest -qs tests/test_costmodel_holdout_gate.py
```

| 历史样本 | 选中配置有实测 | 选中配置缺计时 | 保留编译默认值 |
|---|---:|---:|---:|
| B300 EP2、EP4 | 309 | 9 | 18 |
| H20 EP8 | 197 | 1 | 0 |
| MI308X EP8 | 54 | 0 | 0 |

18 组回退均来自 B300 EP4 旧版 FP8×FP4 v1 配置。这组测试只回放历史计时，不启动 GPU 内核，也不含 B200 样本。

## 当前状态

本仓库正在进行代码整理与三平台真机验证，后续各项改动与更新后的实测数据将拆分为清晰的小 PR 陆续提交审核。

## 许可证

MIT，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
