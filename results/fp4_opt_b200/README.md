# B200 NVFP4 receipts

4×B200 (SM100, 152 SM), `nvfp4xnvfp4`, official `sgl-project/DeepGEMM` `dev` `6b10678`
reference arm (its own CUTLASS 4.8.1 / DeepJIT pins). Same weights and staging bytes per
cell, same card, palindromic alternating windows, 5 rounds, slowest-rank median over
`iters` CUDA-graph replays with a 256 MiB L2 flush before each replay. ShareGPT routing.
The shipped `summary.json` keeps each cell's arm medians, ratios (`ratio_of_medians`,
`paired_median`, `paired_min`, `paired_max`) and correctness flags (`cos_dg_min`, `stats_ok`,
`finite`). The raw per-window times (`windows_us`) and per-rank receive rows are not shipped;
they remain on the source branch (sha256 recorded in `summary.json`'s `provenance`). `device`
is the public name `b200`.

## SIMT no-regression proof (item 2)

`summary.json` -> `simt_proof` (60 cells) — weave default (FP8 combine OFF, SIMT
size-gated at `>= 1024` tokens/rank) vs official `dev` default. 6 models ×
`S ∈ {16,128,1024,8192,16384}` per EP. `ratio_of_medians` is the ratio
(official / weave); `> 1` means weave faster. The gate is on only at `S ∈ {8192,16384}`.
All 60 cells are output-bit-identical (`cos_dg=1.0`); no gate-on cell regresses by more
than 1%. See `docs/v2_advantages.md` ("B200 NVFP4 defaults").

## Three-column comparison (item 3)

Each ratio is its own 2-arm same-card alternating run (two pools fit in GPU memory; four
pools OOM on the large-H shapes):

| `summary.json` subset | arms | ratio | meaning |
|---|---|---|---|
| `fourway` pair `ca` | (a) official default vs (c) weave default | `c_over_a` | weave's default advantage (SIMT only, bit-identical) |
| `fourway` pair `db` | (b) official + FP8 + SIMT vs (d) weave + FP8 | `d_over_b` | weave-FP8 vs official-with-same-switches (apples-to-apples) |
| `fourway` pair `ba` | (a) official default vs (b) official + FP8 + SIMT | `b_over_a` | gain of **official's own options**, not a weave advantage |

6 models × `S ∈ {1024,8192,16384}`, EP4. (b) sets `DG_USE_FP8_COMBINE=1` +
`DG_MEGA_MOE_SIMT_PULL=1`; (d) sets `WEAVE_V2_FP8_COMBINE=1` (SIMT still size-gated).
The FP8 combine changes the symmetric-buffer layout, so it is set at pool spawn, before
the buffer is built. `cos_dg=1.0` on every (c)/(a) and (d)/(b) cell.

Geomeans: (c)/(a) = 1.0202×, (d)/(b) = 0.9990×, (b)/(a) = 1.0367×. The FP8 option helps the
comm-path models (1.10–1.16×) but hurts the compute-path models (`minimax_m3`,
`DeepSeek-V4-Flash` down to 0.968×), which is why it is opt-in and never a default.