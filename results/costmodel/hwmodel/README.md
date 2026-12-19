# Hardware cost model — leave-one-model-out study and acceptance receipts

Paper-style hardware cost model (`weave_moe/mega/hwmodel.py`): coefficients are hardware
quantities (per machine, per precision, per candidate tile config), never per-model fits.
This directory holds the offline evidence for the shipped deploy documents in
`weave_moe/mega/profiles/hwmodel__*.json` and the runtime acceptance of the no-calibration
fallback. Start with [`loo_report.md`](loo_report.md) and
[`b300_accept_v2/summary_hwmodel2.md`](b300_accept_v2/summary_hwmodel2.md).

## What is shipped, and what is not

Only summaries, deploy documents, fit outputs and the tools that produce them are committed.
The per-measurement inputs are **not** shipped: they are 22.1 MB / ~1.13 M lines of raw JSON,
over the repository's results budget (≤4 MB of new `results/`, ≤100 KB per file). They stay on
branch `hwmodel` under this same path; `manifest.json` records every one of them with its
`file`, `sha256`, source, model dims and point/cell count, so a fetched snapshot can be checked
byte-for-byte and the study's inputs stay fully attributed.

Pruned (82 files):

| Group | Files | Why it is safe to drop |
|---|---|---|
| `data/raw__*.json` | 38 | Per-model calibration snapshots. `manifest.json` keeps dims + sha256 + `n_points`; the fitted parameters and every LOO verdict are shipped. |
| `data/val__*.json` | 32 | Holdout measurement snapshots. `manifest.json` keeps dims + world + seed + `n_cells`; the per-cell verdicts are in the study files. |
| `b200_accept_v2/<Model>.json`, `b300_accept_v2/<Model>.json` | 12 | Per-step, per-round acceptance receipts (~1.4 MB each). `summary_hwmodel2.json/.md` and `coldstart_verify.json/.md` carry every published number. |

Projected (per-cell rows dropped, all summaries / fits / parameters kept byte-identical):

| File | Before | After | Kept |
|---|---|---|---|
| `loo_report.json` | 717 KB | 81 KB | per-fold `fit`, `hwparams`, `loo_residual`, `guard_margin`, `calib_summary`, `holdout_summary`; per-platform summaries |
| `loo_guard02.json` | 596 KB | 66 KB | same, for the 0.2 %-margin guard study |
| `loo_b300v2.json` | 132 KB | 37 KB | same **plus the holdout per-cell rows**, which `scripts/verify_docs_numbers.py` recomputes the distrust envelope and the structural worst cell from |

`loo_report.md` regenerates byte-identically from the projected `loo_report.json`, and every
`loo_docs/**` document regenerates byte-identically from the projected study — the projection
removes no number any shipped document or test reads.

## Tools

Run from the repository root with `KMP_DUPLICATE_LIB_OK=TRUE` on Windows hosts.

**Run on shipped data alone:**

- `gen_report.py` — renders `loo_report.md` from `loo_report.json`.
- `gen_loo_docs.py` — writes the per-model leave-one-model-out documents under `loo_docs/`
  from the shipped fits (model dims come from `manifest.json`).
- `decode_smallstep.py` — balanced vs sampled-heat selection at decode-sized global token
  counts; writes `decode_smallstep.md`.
- `merge_measured.py` — merges a `hwprobe` receipt (`data/hw_measured_<hw>.json`) into an L0
  profile; `test_measured_b200.py` is its CPU contract.
- `cmp_loo.py` — compares two study reports (used by the measured-constants gate).

**Need the pruned snapshots; they refuse cleanly and write nothing without them:**

- `prep_data.py`, `prep_v2_data.py` — rebuild `data/` and `manifest.json` from the source
  worktrees / receipts (the provenance recorded in `manifest.json`).
- `loo_study.py` — the leave-one-model-out study itself; writes `loo_report.json`.
- `fit_deploy.py` — fits the deployment parameters on all reference models; writes the
  package deploy documents and `deploy_manifest.json`.
- `apply_probe.py` — applies measured constants only if the LOO error does not worsen
  anywhere, then regenerates the study and the documents.
- `worst_cells.py`, `worst_v2.py` — per-candidate measured-vs-predicted attribution of the
  worst cells; `worst_cells.md` is the shipped result.
- `unseen_shapes.py` — selection for repo-external shapes (Kimi-K3, Qwen3-235B);
  `unseen_shapes.md` and `unseen_runtime/unseen_50step.json` are the shipped results.
- `analyze_accept.py`, `verify_coldstart.py` — reduce the per-step acceptance receipts to
  `summary_hwmodel2.json/.md` and `coldstart_verify.json/.md`.

`loo_study.load_raw` / `load_val` fall back to the `manifest.json` entry when a snapshot is
absent, so shape-only contracts (the deploy documents' model dims, the distrust envelope)
keep working on a clean clone. `require_snapshots()` stops any regeneration that would
otherwise run on dims-only inputs.

## Acceptance

`b200_accept/summary.md` is the first B200 EP4 five-arm acceptance; `b200_accept_v2/` and
`b300_accept_v2/` are the current ones (200 steps × 5 rounds, leave-one-model-out hardware
arm, whole-sequence and drop-first-2 calibers). `coldstart_verify.*` attributes the startup
cost between the shared sampling pipeline and the hardware model itself.
