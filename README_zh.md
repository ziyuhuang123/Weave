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

在 gfx942 EP8 上试用 HIP 选参器和主机端缓存时，先安装 ROCm 版 PyTorch、
hipcc 和 C++17 编译器，再从干净的源码目录构建。

```bash
WEAVE_TARGET=rocm WEAVE_SKIP_CUDA_BUILD=1 WEAVE_BUILD_HIP_PICKER=1 \
  WEAVE_BUILD_HIP_HOSTFAST=1 pip install --no-build-isolation .
```

主机缓存使用 PyTorch 自带的 pybind11 头文件。ROCm 安装包包含此扩展时，
运行时可在两次更新之间复用选参结果。构建时省略 `WEAVE_BUILD_HIP_HOSTFAST`
即可保留 Python 记账路径。自动调用 HIP 选参器还依赖
[#601](https://github.com/ziyuhuang123/Weave/pull/601) 的运行时接入。
同时安装这两项改动后，请在导入前另设 `WEAVE_HIP_PICKER=1`。

## 基础检查

```bash
python -c "import weave_moe; print(weave_moe.__version__, weave_moe._HAS_CUDA_EXT)"
weave-moe info
```

## 当前状态

本仓库正在进行代码整理与三平台真机验证，后续各项改动与更新后的实测数据将拆分为清晰的小 PR 陆续提交审核。

## 许可证

MIT，详见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
