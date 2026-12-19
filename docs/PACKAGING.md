# Packaging, Platform Requirements, and Release Guide

`weave-moe` distributes a universal source archive (`weave_moe-<version>.tar.gz`) plus
platform wheels tailored to NVIDIA CUDA (compiled `weave_moe._C` extension) and AMD ROCm
(pure-Python `py3-none-any` wheel with bundled HIP kernel sources and runtime builders).

All distributions isolate themselves from upstream `deep_gemm` / `sgl-deep-gemm`:

- Extension module: `weave_moe._C`, linked on Linux with `-Wl,-Bsymbolic` and
  `csrc/weave_moe.map` so only `PyInit__C` is exported globally.
- JIT cache root: `~/.cache/weave_moe/jit` (`WEAVE_JIT_CACHE_DIR`).
- Environment-variable prefix: `WEAVE_*` (never `DG_*`).
- Bundled calibration profiles: `weave_moe/mega/profiles/` covering SM103 EP4, SM100 (B200) EP4,
  H20 SM90 EP8, and MI308X gfx942 EP8, plus one L0 hardware profile (`hw__*`) and one
  hardware-model deploy document (`hwmodel__*`) per platform family.

---

## Platform Requirements

### 1. NVIDIA H20 (SM90, Linux `x86_64`)

| Component | Requirement | Notes |
|---|---|---|
| Architecture / OS | Linux `x86_64` | 8× NVIDIA H20 (SM90, 78 SM) for EP8 |
| Python | `>= 3.10` | Tested on Python 3.14 (`cp314-linux_x86_64` wheel) |
| PyTorch | `>= 2.6` (CUDA build) | Must be installed in the target venv before `pip install` |
| CUDA Toolkit (`nvcc`) | `12.8+` / `13.x`, matching PyTorch CUDA major | Required both for sdist builds and runtime JIT compilation (`CUDA_HOME` or `nvcc` on `PATH`) |
| Host C++ compiler | GCC / Clang with C++20 support (GCC `>= 10.2`) | Required when installing from sdist (`weave_moe._C` compilation) |
| Build dependencies (sdist only) | `setuptools>=64`, `wheel`, `pip` | Use `--no-build-isolation` so the build links against the installed CUDA PyTorch |
| Precision | `fp8xfp8` (Block 128×128 FP8 E4M3) | Bundled H20 EP8 OpProfiles + HwProfile included in package |

**Fresh-venv installation notes (H20):**
- PyTorch must be importable inside the virtual environment. When host PyTorch is installed in
  a system/conda environment, create the venv with `python -m venv --system-site-packages <venv>`.
  When host PyTorch lives inside another venv, either install a matching CUDA PyTorch wheel into
  the new venv or expose the host venv's `site-packages` via a `.pth` file.
- Installing from the prebuilt `linux_x86_64` wheel requires no C++ compilation at install time
  (`pip install --no-build-isolation --no-deps weave_moe-*.whl`), while `nvcc` is still needed at
  runtime for kernel JIT compilation.
- Installing from the sdist compiles `weave_moe._C` against the active PyTorch ABI
  (`pip install --no-build-isolation weave_moe-*.tar.gz`).

---

### 2. AMD Instinct MI308X (CDNA3 `gfx942`, Linux `x86_64`)

| Component | Requirement | Notes |
|---|---|---|
| Architecture / OS | Linux `x86_64` | 8× AMD Instinct MI308X (`gfx942`, 80 CU) for single-node EP8 |
| Python | `>= 3.10` | Tested on Python 3.10 (`py3-none-any` wheel; works across Python 3.10+) |
| PyTorch | `>= 2.6` (ROCm build, `torch.version.hip` set) | Must be importable in the venv (`--system-site-packages` inherits conda/system ROCm PyTorch) |
| ROCm Toolchain | ROCm `6.4+` / `7.x` (`hipcc`, `clang`, `ld.lld`) | Located via `ROCM_PATH` (default `/opt/rocm`) or `PATH` |
| Composable Kernel (`aiter_meta`) | `aiter_meta` headers in Python `site-packages` (or `WEAVE_AITER_SITE`) | Required by the HIP EP8 kernel compiler; auto-discovered across venv + system `site-packages` |
| `pybind11` headers | `pybind11` installed in Python `site-packages` | Auto-discovered alongside `torch/include` |
| Precision | `fp8xfp8` (Block 128×128 FP8 E4M3FNUZ) | Bundled MI308X EP8 OpProfiles included in package |

**Fresh-venv runtime notes (MI308X):**
- On ROCm hosts, `setup.py` automatically detects `torch.version.hip` and skips building the
  CUDA `_C` extension; both `weave_moe-*.tar.gz` and `weave_moe-*-py3-none-any.whl` install cleanly
  with `pip install --no-build-isolation`.
- At runtime, `weave_moe._HAS_CUDA_EXT` is `False` and `weave_moe._C` is a ROCm stub.
- On the first EP8 launch in a fresh install, `AMDEP8Runtime` automatically compiles the lightweight
  IPC/launcher shared libraries (`frozen_host_launcher.so`, `libep8_ipc_driver.so`) and the
  selected variant's `gfx942` `.co` code object once on rank 0 into the user cache
  (`WEAVE_AMD_CO_CACHE`, default `~/.weave_moe/weave_amd_co`), verifies identical SHA-256 across all
  8 ranks, and never writes into `site-packages`.
- Note on shared hosts with AITER: if `aiter` is also installed on the machine, isolate its JIT
  build directory (`export AITER_JIT_DIR=/tmp/<work>/aiter_jit`) before any command that imports
  `aiter`. `weave_moe` itself does not import `aiter` at runtime.

---

### 3. NVIDIA B200 / B300 (SM100 / SM103, Linux `aarch64` / `x86_64`)

| Component | Requirement | Notes |
|---|---|---|
| Architecture / OS | Linux `aarch64` or `x86_64` | 4×/8× SM100 (B200) or SM103 (B300) |
| Python | `>= 3.10` | Tested on Python 3.12 (`cp312-linux_aarch64` wheel) |
| PyTorch | `>= 2.6` (CUDA 12.8+ / 13.x build) | Must be installed before `pip install --no-build-isolation` |
| CUDA Toolkit (`nvcc`) | `12.8+` / `13.x` | Required for `_C` build and runtime JIT compilation |
| Precision | `fp8xfp4` (default), `fp4xfp4` (NVFP4), `bf16` | Bundled SM103 EP4 and SM100 (B200) EP4 profiles included in package |

---

## Single-Command Release Script

Use [`scripts/release.py`](../scripts/release.py) to build distributions, audit their contents
and sanitization, and run fresh-venv end-to-end install verification (outside the source tree) on
the local host or on remote GPU machines. The script never runs `git push` and never uploads to
PyPI.

### Build and audit sdist + ROCm/CUDA wheel locally

```bash
# Ensure third-party/cutlass and third-party/deep_jit submodules are populated:
git submodule update --init --recursive

# On an NVIDIA CUDA or AMD ROCm host (builds sdist + platform wheel, checks archives):
python scripts/release.py --build --check --outdir dist

# On a CPU-only host (builds universal sdist only, or explicit ROCm pure-Python wheel):
python scripts/release.py --build --sdist-only --check --outdir dist
python scripts/release.py --build --wheel-only --wheel-target rocm --check --outdir dist
```

### One command: build, check, and verify fresh venvs on a GPU host

```bash
# Local GPU host (auto-detects sm100 / sm90 / gfx942):
python scripts/release.py --build --check --verify \
    --target local \
    --python /path/to/python \
    --gpu-lock /tmp/weave_gpu.lock \
    --outdir dist

# Remote GPU host over SSH (builds sdist locally, builds platform wheel remotely,
# audits, and verifies both fresh sdist and wheel venvs from /tmp):
python scripts/release.py --build --sdist-only --check --verify \
    --target ssh:user@gpu-host \
    --remote-python /path/to/python \
    --remote-build-wheel \
    --gpu-lock /tmp/weave_gpu.lock \
    --outdir dist
```

### What `--check` and `--verify` validate

1. **Archive audit (`--check`)**: `twine check` (when `twine` is installed) + built-in structural
   validation. The sdist and the wheel are audited separately and do not require the same files:
   `weave_moe/THIRD_PARTY_LICENSES` and `weave_moe/_C.pyi` are *generated* by `build_py`
   (`setup.py` `prepare_licenses()` / `generate_pyi_file()`), so they exist in the wheel only.
   The sdist instead carries their sources (`NOTICE`, `scripts/generate_pyi.py`), plus the
   DeepJIT headers that are compiled into `weave_moe._C` at build time and are therefore not
   needed in the wheel.

   | Check | sdist | wheel |
   |---|---|---|
   | Required by name | `LICENSE`, `NOTICE`, `README.md`, `pyproject.toml`, `setup.py`, `MANIFEST.in`, `scripts/generate_pyi.py`, CUTLASS `LICENSE.txt`, `hwprobe/mb.cu`, `hwprobe/mb.hip` | `weave_moe/THIRD_PARTY_LICENSES`, `hwprobe/mb.cu`, `hwprobe/mb.hip` |
   | CuTe / CUTLASS headers | ≥ 100 / ≥ 600 | same, but only for a CUDA wheel (compiled `_C`) |
   | DeepJIT headers | ≥ 20 | not shipped, not required |
   | Bundled `profiles/*.json` | ≥ 28 | ≥ 28 |
   | AMD EP8 / EP16 sources | ≥ 15 / ≥ 40 | ≥ 15 / ≥ 40 |
   | `_C.pyi` | not shipped | ≥ 1 |
   | License files (`LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES`, `LICENSE.txt`) | not counted (`LICENSE`/`NOTICE`/CUTLASS `LICENSE.txt` are required by name above) | ≥ 2 |
   | Research/test/proprietary directories rejected | yes | not audited (excluded by construction) |
   | Stale `.so`/`.co`/`.cubin`/`.o`/`.pyc`/`.pyo` rejected | yes | not audited (a CUDA wheel legitimately carries `_C.so`) |
   | `nm -D --defined-only` exports exactly `PyInit__C` | n/a | yes, when `_C.so` is present and `nm` is installed |

   The rejected directories are `tests/`, `data/`, `results/`, `docs/`, `ablation/`, `baselines/`,
   `examples/`, `third-party/cutlass/python/` and `third-party/tilelang_ops/`. Both audits also
   require LF line endings on every packaged `.sh` file and zero hits on the sanitization scan
   across all packaged text files. A failure reports `missing_required`, `bad_paths`, `crlf_sh`
   and `sanitize_hits` so the offending entries can be identified.
2. **Post-install verification (`--verify`, via [`scripts/verify_pkg.py`](../scripts/verify_pkg.py))**:
   - Fresh `venv_sdist` and `venv_wheel`, installed with `pip install --no-build-isolation --no-deps`.
   - Executed from `cwd=/tmp` (outside the source tree) with an empty `WEAVE_COSTMODEL_DIR` so
     only package-bundled profiles can match.
   - Verifies `import weave_moe` (loaded from the fresh venv), `weave-moe info`,
     `weave-moe select`, `weave-moe explain`, `weave-moe hwprobe`, and a real-shape multi-GPU `weave_mega_moe` call
     (`E=256 K=8 H=2048 I=512 S=1024`) checking `source == "costmodel"`, bundled profile match,
     and min cosine similarity `> 0.99` across all ranks.
