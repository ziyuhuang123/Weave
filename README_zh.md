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

## 当前状态

本仓库正在进行代码整理与三平台真机验证，后续各项改动与更新后的实测数据将拆分为清晰的小 PR 陆续提交审核。

## 许可证

MIT，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
