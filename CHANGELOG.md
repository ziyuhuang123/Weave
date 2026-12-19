# Changelog

Notable changes to Weave (`weave-moe`). The package version in `weave_moe/__init__.py` is `0.1.0`.
Dates are commit dates.

## Unreleased

### Added
- Standalone **`weave-moe`** package (`weave_moe` import, `weave-moe` CLI, `weave_moe._C`
  extension with Linux `-Wl,-Bsymbolic` + version-script symbol isolation, `~/.cache/weave_moe/jit`
  and `WEAVE_JIT_*` cache isolation) that installs side by side with upstream `deep_gemm`.
- Fixed-lag `RuntimeSelector` (`weave_moe/mega/selector.py`), immutable `WeaveConfig` passed
  explicitly to C++ (zero `os.environ` mutation), cross-rank agreement (`agreement.py`), and
  bundled cost-model profiles (`weave_moe/mega/profiles/`) across SM103 (`fp8xfp4`, `fp4xfp4`,
  `bf16`), H20 (`fp8xfp8`), and MI308X (`fp8xfp8`).
- NVFP4 early routing-weight pull (`WEAVE_PULL_EARLY_WEIGHT`, default `1`) and SGLang idle-rank
  0-token collective-count lockstep fix (`BaseSymmBuffer.stage_inputs`).
- Rank-imbalance cost term (`Variant.imbal_us`) and synthetic `hotrank` calibration points;
  archived final SM103 `fp8xfp4` (`results/costmodel/knobs_b300/`, holdout 54 cells geomean
  1.01159 / max regret 4.94%) and native `fp4xfp4` + `bf16` (`results/costmodel/b300_ep4_fp4/`,
  8/8 holdout sets pass the offline cost-model criteria) datasets.
- Documentation set for first-time readers: [architecture](docs/architecture.md),
  [cost model](docs/cost-model.md) with a fully recomputed worked example,
  [benchmarks and reproduction](docs/benchmarks.md), [SGLang integration](docs/SGLANG_INTEGRATION.md),
  [FAQ](docs/faq.md), [CONTRIBUTING](CONTRIBUTING.md), [NOTICE](NOTICE), and this changelog.
- `scripts/verify_docs_numbers.py`: recomputes the published performance numbers from the
  receipts in `results/`, `data/` and `tests/fixtures/` (1494 checks). No GPU, no third-party
  dependency. The documented numbers it does not cover are the `WEAVE_COMBINE_MERGE` prototype
  measurements and columns 2-4 of the tuning guide's L0 comparison table, neither of which has
  a shipped receipt; both places say so.
- Runnable [`examples/`](examples/README.md): `minimal_multigpu.py` (single-node multi-GPU MoE
  checked against a PyTorch reference), `calibrate_costmodel.sh` (L0 → L1 → L2, with an
  `--offline-demo` L2 preview that needs no GPU), and `framework_integration.py` (the stable
  public facade with eager prefill and CUDA-graph decode capture/replay).
- GPU-free GitHub Actions CI (`.github/workflows/ci.yml`): CPU test suite, wiring and
  generated-doc checks, harness dry runs, the docs-number verifier, sdist/wheel build with
  bundled-asset assertions and a clean-venv install check, plus lint, formatting, shell-syntax
  and markdown-link gates.

### Changed
- The git-checkout install path is now non-editable (`pip install --no-build-isolation .`).
  An editable install builds `weave_moe._C` but leaves the CUTLASS/CuTe headers out of the
  source tree, so the runtime JIT fails with
  `cutlass/arch/barrier.h: No such file or directory` on every kernel launch. Editable
  installs are documented as pure-Python-only.
- README restructured in both languages with `weave-moe` installation, support matrix, minimal
  example, performance, cost-model usage, limitations, citation and license.
- The end-to-end performance table now states the numeric format of each system. Weave's SM103
  numbers are NVFP4 × NVFP4; the official DeepGEMM arm defaults to FP8 × FP4.

### Evaluated and not merged
- **`WEAVE_COMBINE_MERGE` (NVFP4 local combine pre-reduction)**: cut NVLink combine traffic to
  0.199–0.378× as predicted, but was slower on every measured cell (+24%..+172%, e.g. EP4
  `qwen3.8-2.4t` S=16384 +172%) due to 128-column rendezvous barriers and 268 MB L2-spilling
  scratch pre-reduction; not merged (see [docs/benchmarks.md](docs/benchmarks.md)).

### Removed
- Legacy `autotune.py` bucket-search runtime, `os.environ` monkeypatching, and dead `pi_us`
  serialization.
- Performance claims with no receipt shipped in this repository: the SM103 48-cell ablation
  grid, the H20 "full policy pool" ablation row, the MI308X EP16 48-cell ablation row, and the
  EPLB end-to-end speedup table. The EPLB section now reports routing-balance statistics, which
  are shipped, instead of latency, which is not.

## 2026-12-01

- On-device dispatch policy driven by measured profiles. CTA 0 evaluates a small policy from
  JIT-injected L0/L1 coefficients and publishes it through a release/acquire epoch rail; only
  runtime-switchable decisions remain (`selected_r_mask`, `selected_v_head`,
  `active_reduce_warps`). Hardcoded hardware tables and the fixed handoff penalty were removed.
- Cost model: non-negative roofline p-norm fit per compiled variant. The unmeasured host cost
  model and its threshold rules were removed.
- `WEAVE_REG_PULL_BYTES` must divide the token row; the shared-memory pull path is used when no
  legal chunk is fast enough.
- Hardware profiles record public product names; site-specific paths and identifiers dropped.
- Python, shell and Markdown sources stored with LF line endings.

## 2026-11-30

- Measured L0/L1/L2 selector: `hwprobe` for hardware constants, per-variant calibration, and
  per-step routing features. Added `weave_moe/mega/costmodel.py`,
  `costmodel_calibrate.py`, `hwprobe.py` and the `hwprobe/mb.cu` microbenchmark.
- H20 EP8 calibration, and fixes for knobs that never reached the kernel.

## 2026-11-25

- CDNA3 AGPR/MFMA EP8 champion integrated; MI308X timelines calibrated in the cycle domain so
  dynamic clocks do not distort Matrix Core duty.
- Bound-utilization model unified across all three platforms using theoretical peaks only.

## 2026-11-24

- Unified public parameter surface reduced to **14 knobs** across three axes (Spatial 5,
  Temporal 3, Implementation 6), down from 21 earlier in the month. Knobs that did not survive
  ablation were removed from the public surface.
- Global barriers between fused MoE operators removed on SM90.
- MI308X two-node EP16 champion kernel (`results/ep16_mi308x_v70_16gpu_champion.json`).
- Two-stage auto-calibrator across SM10x / SM90 / CDNA3 and a runtime selector that needs no
  environment variables to be set by hand.
- 90-cell three-hardware measurement ledger and four-panel WeaveProfiler timelines checked in.

## 2026-11-22

- Public MoE routing statistics for analysis, EP8/EP16 EPLB routing data, and the AMD cost model.

## 2026-11-20

- `WEAVE_DEDUP_MODE` unified as binary off/on: pull a remote `(src rank, token)` once and fan out
  locally to every hitting expert.
- `WEAVE_REG_PULL_BYTES` clarified as a per-warp byte chunk.
- `WEAVE_V_HEAD` clarified as a pull task quota before helper warps exit to GEMM.
- Zero-SMEM streaming reduce added.
