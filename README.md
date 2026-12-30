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

## Quick Verification

```bash
python -c "import weave_moe; print(weave_moe.__version__, weave_moe._HAS_CUDA_EXT)"
weave-moe info
```

## Offline routing replay

From the source checkout, run the CPU tests with `pytest` installed. The optional
JSON report lists missing measurements by model, shape, routing key and selected
variant. Each missing pick includes the deployed profile filename, its exact
knob overrides (`env`), expert counts (`hist`), incoming remote rows (`r_in`)
and unique incoming remote tokens (`u_in`). Match these counts against the
original workload before timing. Several models share a routing key, and
the counts alone cannot reconstruct token-to-expert assignments.

```bash
WEAVE_HOLDOUT_REPORT=../weave-holdout.json python -m pytest -qs tests/test_costmodel_holdout_gate.py
```

| Historical samples | Selected variant measured | Missing latency | Compiled default retained |
|---|---:|---:|---:|
| B300 EP2 and EP4 | 309 | 9 | 18 |
| H20 EP8 | 197 | 1 | 0 |
| MI308X EP8 | 54 | 0 | 0 |

The 18 fallback cases belong to the legacy B300 EP4 FP8×FP4 v1 profile.
The replay uses stored timings and does not launch GPU kernels. It has no B200 samples.

## Status

This repository is under active refactoring and three-platform hardware verification. Clean, scoped pull requests and refreshed benchmark receipts will be published incrementally for review.

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
