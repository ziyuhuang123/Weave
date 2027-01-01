[English](README.md) | [简体中文](README_zh.md)

# Weave

Weave is a routing-adaptive fused MoE megakernel library in C++/CUDA/HIP built on [DeepGEMM](https://github.com/DeepSeek-AI/DeepGEMM). It fuses Dispatch, GEMM1, GEMM2, Scatter, and Combine into a single persistent kernel launch and adapts launch parameters online from live token routing.

## Supported Platforms

| Platform | Architecture | Backend | Precision Modes |
|---|---|---|---|
| NVIDIA B200 / B300 | Blackwell (`SM100` / `SM103`) | CUDA C++ | `fp8xfp4`, `fp4xfp4`, `bf16` |
| NVIDIA H20 | Hopper (`SM90`) | CUDA C++ | `fp8xfp8` |
| AMD MI308X | CDNA3 (`gfx942`) | HIP C++ | `fp8xfp8` |

## Installation

```bash
git clone --recurse-submodules https://github.com/ziyuhuang123/Weave.git
cd Weave
pip install --no-build-isolation .
```

For CPU-only development (cost model, selector, CLI, and unit tests):

```bash
WEAVE_SKIP_CUDA_BUILD=1 pip install --no-build-isolation .
```

For an experimental gfx942 EP8 build, install ROCm PyTorch, hipcc and a
C++17 compiler first. From a clean checkout, build the HIP routing picker
and its optional host-side cache together.

```bash
WEAVE_TARGET=rocm WEAVE_SKIP_CUDA_BUILD=1 WEAVE_BUILD_HIP_PICKER=1 \
  WEAVE_BUILD_HIP_HOSTFAST=1 pip install --no-build-isolation .
```

The cache uses PyTorch's bundled pybind11 headers. A ROCm installation
with this extension can reuse a selection between updates. Leave
`WEAVE_BUILD_HIP_HOSTFAST` unset for the ordinary Python bookkeeping path.
The packaged picker needs the HIP pipeline in [#601](https://github.com/ziyuhuang123/Weave/pull/601)
for automatic selection. With both changes installed, set `WEAVE_HIP_PICKER=1` before import.

## Quick Verification

```bash
python -c "import weave_moe; print(weave_moe.__version__, weave_moe._HAS_CUDA_EXT)"
weave-moe info
```

## Status

This repository is under active refactoring and three-platform hardware verification. Clean, scoped pull requests and refreshed benchmark receipts will be published incrementally for review.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
