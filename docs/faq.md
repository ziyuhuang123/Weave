# FAQ

## General

### Can `weave-moe` be installed alongside upstream `deep_gemm` / `sgl-deep-gemm`?

Yes. The package is named **`weave-moe`** (import `weave_moe`, CLI `weave-moe`), uses its own
extension module (`weave_moe._C`, linked with `-Wl,-Bsymbolic` and a version script on Linux),
caches JIT kernels in `~/.cache/weave_moe/jit`, and uses `WEAVE_*` environment variables rather
than `DG_*`. It derives from DeepGEMM (MIT license; see [LICENSE](../LICENSE) and
[NOTICE](../NOTICE)) and installs cleanly alongside upstream `deep_gemm` in the same Python
environment. See [SGLANG_INTEGRATION.md](SGLANG_INTEGRATION.md).

### What problem does Weave actually solve?

At a fixed global token count, MoE routing still changes how many experts are active, how many
M tiles each expert produces, how much remote traffic arrives, and which rank is slowest. A
schedule tuned for one routing distribution is wrong for another. Weave measures each candidate
configuration once and then picks per step from the live routing. See
[architecture.md](architecture.md).

### Which hardware is supported?

NVIDIA SM100 (B200, 152 SM) and SM103 (B300, 148 SM), NVIDIA H20 (SM90, 78 SM), and AMD MI308X
(CDNA3 gfx942, 80 CU), for single-node EP8 and two-node EP16. Other architectures are not covered
by the measurements in this repository.

### Which precisions are supported?

`WEAVE_PRECISION_MODE` selects the backend: `fp8xfp4` and `fp4xfp4` (NVFP4) and `bf16` on
SM100/SM103, `fp8` on H20 and MI308X. See the hardware table in the README and
[TUNABLE_PARAMETERS.md](TUNABLE_PARAMETERS.md).

## Installation and build

### The build fails with missing CUTLASS headers

The submodules are empty. Run:

```bash
git submodule update --init --recursive
```

`setup.py` copies `third-party/cutlass/include` and `third-party/deep_jit/include` into the
build tree, so both must be populated.

### The build asserts "Git working directory is not clean"

When `WEAVE_USE_LOCAL_VERSION=1` is opted into, the version string embeds the git revision and
the build requires a clean tree. By default `WEAVE_USE_LOCAL_VERSION` is off (`0`) and the
version is clean `0.1.0`.

### Can I work on the Python side without a CUDA toolchain?

Yes. Set `WEAVE_SKIP_CUDA_BUILD=1` (or `WEAVE_TARGET=rocm`) to skip the CUDA extension. The
selector, the cost model, packaging checks, knob schema checks and the documentation verifier
are pure Python and run on a CPU-only host:

```bash
python -m pytest tests/test_costmodel.py tests/test_runtime_selector.py \
                 tests/test_bundled_profiles_discovery.py tests/test_weave_moe_packaging.py -q
python scripts/verify_docs_numbers.py
```

### How do I build the AMD kernels?

The AMD EP16 path has its own builder rather than going through `setup.py`:
`weave_moe/include/deep_gemm/impls/amd/ep16/build_port.py`. It accepts `--dry-run`, which
validates knobs without a ROCm toolchain.

## Using the cost model

### Do I have to calibrate before using Weave?

Not for the reference models and hardware shipped in `weave_moe/mega/profiles/` (SM103 EP4
`fp8xfp4`/`fp4xfp4`/`bf16`, SM100 (B200) EP4 `fp8xfp4`, H20 EP8 `fp8xfp8`, MI308X EP8 `fp8xfp8`):
those bundled profiles are discovered automatically. Every platform family also ships an L0
hardware profile and a hardware-model deploy document, so a shape with no per-model calibration
can still be selected by the `hwmodel` tier. On a new GPU model, EP size, or MoE shape without a profile, the
selector emits a one-time `WeaveCalibrationWarning` with the `weave-moe calibrate` command and
falls back to compiled defaults. See the selection order in [cost-model.md](cost-model.md).

### I set a `WEAVE_*` variable and the selector stopped choosing. Is that a bug?

No, that is the intended precedence. Any startup `WEAVE_*` tuning variable in the environment
means "the user is tuning by hand", so your values are used verbatim (`source="manual"`).
`WEAVE_PRECISION_MODE` selects the backend and does not count as tuning. Unset your variables
(or pass `config=WeaveConfig(...)` per call) to control selection explicitly.

### How do I turn automatic selection off entirely?

Set `WEAVE_COSTMODEL=0` at process start (gives compiled defaults, `source="disabled"`), or
pass `config=WeaveConfig()` on a specific call (`source="explicit"`).

### Why is my calibrated profile being ignored?

The selector checks that the profile's hardware id and model shape (`E`, `K`, `H`, `I`, shared
experts, `mma_type`, `ep`) match the current device and call. A mismatch is reported once and
the profile is skipped. A profile calibrated on a different GPU model, EP size or precision
will not be applied.

### Where are profiles stored?

User cost-model profiles live in `~/.cache/weave_moe/costmodel/`, searched before package-bundled
profiles in `weave_moe/mega/profiles/`:

```
hw__{hw_id}.json                              # L0, one per hardware id
op__{hw_id}__E{E}_K{K}_H{H}_I{I}_S{shared}_{mma}.json   # L1, one per shape and precision
```

Override with `WEAVE_COSTMODEL_DIR` or `WEAVE_COSTMODEL_FILE`. Archived calibration and
validation datasets are in [`results/costmodel/`](../results/costmodel/).

### How accurate is the selection?

On the H20 EP8 reference grid (6 models × 24 cells), the geomean ratio of selected to best
measured arm is between 1.0008 and 1.0119, and the worst single-cell regret is 19.37% (one
cell, `qwen3.5-397b` S=256 `zipf:1.5`, reported as measured). Every model is faster than the
compiled default on geomean. On the held-out gate grid (6 models × 9 cells, never used in
calibration) all six models pass geomean ≤ 1.02 and max regret ≤ 5% (measured 0.15%–4.90%).
Numbers and the worked example are in [cost-model.md](cost-model.md).

## Performance claims

### Is Weave faster than DeepGEMM at the same precision?

On SM103 the end-to-end table compares Weave in NVFP4 × NVFP4 against the official DeepGEMM arm
in FP8 × FP4. That is not a same-precision comparison, and the table says so.

For matched precision, see the GC-MoE EP4 table in [benchmarks.md](benchmarks.md): FP8 × FP8 on
H20 and FP8 × MXFP4 on SM103, `num_shared_experts = 0`, paired palindromic windows.

### Is Weave always faster?

No. Two documented cases where it is not:

- Single-node MI308X EP8 on the unified 14-knob build is 0.977× the official baseline over the
  full 48-cell grid. Its advantage is at small batch (1.768× at `S ≤ 128`). Single-node EP8 has
  no inter-node RDMA bottleneck, which removes much of the overlap opportunity.
- In the matched-precision SM103 GC-MoE sweep, Weave is slower at `S_rank = 128` and `256`
  (0.927×–0.957×) and faster at `S_rank = 1024`.

The 90-cell end-to-end table uses two-node EP16 for MI308X, which is a different configuration
from the single-node EP8 ablation.

### Why do the ablation arms not decrease monotonically on H20?

Because deduplication is not always a win. On single-node H20 at medium and large batch,
disabling it (`-S-T-C`) avoids intra-node dedup metadata overhead and is faster than `-S-T`.
The arms are monotonic on MI308X EP8 in every bucket, not on H20.

### What does "bound-resource utilization" mean, and why is it below 100%?

`100 · T_bound / measured_latency`, where `T_bound` is the slowest rank's lower bound across
HBM bandwidth, interconnect bandwidth and peak compute, using **theoretical** peaks. It says
how close a step is to the best physically possible time on the bottleneck resource. It is not
a duty-cycle percentage, and a value below 100% is expected. Definition and per-platform peaks
are in [benchmarks.md](benchmarks.md).

## Reproducing results

### Can I regenerate the figures from a clean clone?

Yes for the figures themselves, no for rebuilding the ledger. Both
`scripts/render_fig7_eval_speedup_3hw.py` and `scripts/render_fig7_bound_utilization_3hw.py`
read the shipped `results/bound_utilization_90cells_3hw.json` by default and need no external
path. Only the utilization script's `--rebuild` mode regenerates that ledger from the upstream
measurement directory, which is not shipped; point it at your own copy with
`WEAVE_PAPER_DATA_DIR`. Both scripts assert that the **Arial** font is installed and abort with
`AssertionError: Arial font required` otherwise.

### Can I recompute the published numbers without a GPU?

Yes:

```bash
python scripts/verify_docs_numbers.py
```

It recomputes the 90-cell table, the ablation geomeans, the cost-model accuracy grid, the worked
example (including every coefficient and intermediate), the EPLB routing statistics, the GC-MoE
matched-precision cells, the SM103 EP4 holdout grids (`fp8xfp4` hold9 and the 8
`fp4xfp4`/`bf16` sets, including the pass/fail criteria), the full SM103 knob validation table,
the tuning guide's variant-pick table and fit-residual range, the SM103 EP4 L0 constants, the
runtime-vs-offline selection counts and the ledger provenance counts, from `results/`, `data/`
and `tests/fixtures/`. It prints one line per check and exits nonzero on any mismatch.

### Why are some numbers in the paper not in this repository?

Because their per-cell receipts are not shipped here. Numbers without a shipped receipt were
removed from the published performance tables rather than kept unverifiable. The one exception
is the `WEAVE_COMBINE_MERGE` prototype section in [benchmarks.md](benchmarks.md): it was
evaluated and never merged, so neither the knob nor its measurements are in this repository,
and the section is labelled as not reproducible. The upstream raw CSVs and routing tensors
referenced by the ledger's `sources` list also live outside this repository.

### How do I capture a WeaveProfiler timeline?

Set `WEAVE_PROFILER_LEVEL=2` and run under `nsys` (NVIDIA) or `rocprofv3` (AMD), then render with
`ablation/capture_weaveprofiler_timeline.py`. Commands are in [benchmarks.md](benchmarks.md).
