# Item-1 verification: selection cost and first-step GPU wait

All numbers are medians across rounds, in microseconds. `hw over cm` isolates the
hardware model's own marginal cost against the per-model calibration arm (both run the
same sampling/agreement pipeline); `cm over cd` is that shared pipeline cost.


## Marginal CPU cost per step

| Model | hw over cm steady | hw over cm recompute | hw over cm step0 | cm over cd steady | cm over cd recompute |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | -15.99 | None | 88.04 | 17.14 | None |
| Qwen3.5-122B-A10B | -6.44 | -2.84 | 23.69 | 4.08 | 339.65 |
| Qwen3.5-35B-A3B | -10.5 | -104.01 | -161.65 | 15.83 | 432.73 |
| Qwen3.5-397B-A17B | -6.46 | 29.63 | 70.8 | 12.36 | 353.48 |
| minimax_m3 | -19.3 | None | 85.23 | 19.93 | None |
| qwen38max | -12.34 | None | -38.15 | 15.09 | None |

## First-step GPU wait (hw minus cd, per step)

| Model | step0 GPU hw-cd | step0 GPU hw-official | steps 0..5 GPU hw-cd | max CPU first 6 hw | max CPU first 6 cm |
|---|---:|---:|---|---:|---:|
| DeepSeek-V4-Flash | 295.04 | 1273.28 | [295.04, 0.16, -1.95, -0.32, -2.5, -1.86] | 1365.74 | 1277.7 |
| Qwen3.5-122B-A10B | 20.32 | 1131.14 | [20.32, 324.83, 18.59, 20.42, -24.35, -55.33] | 1293.32 | 1269.63 |
| Qwen3.5-35B-A3B | 86.08 | 1089.47 | [86.08, 280.67, 69.63, 28.7, -49.12, -94.02] | 1222.33 | 1383.98 |
| Qwen3.5-397B-A17B | 92.64 | 1173.57 | [92.64, 423.58, -18.5, -23.14, -24.58, -49.38] | 1350.98 | 1280.19 |
| minimax_m3 | 285.54 | 1276.58 | [285.54, 2.14, -1.66, -0.06, -0.19, -0.99] | 1379.76 | 1294.53 |
| qwen38max | 199.46 | 1419.74 | [199.46, 0.06, -0.22, -0.06, 0.16, -0.13] | 1557.34 | 1595.49 |

## Startup GPU wait attributable to the hardware model itself (hw minus cm)

The calibration arm runs the identical sampling/agreement pipeline, so `hw - cm` is the
part the hardware model adds. `cm - cd` is the shared pipeline's own startup cost.

| Model | steps 0..5 GPU hw-cm | steps 0..5 GPU cm-cd |
|---|---|---|
| DeepSeek-V4-Flash | [174.46, -401.38, 8.58, 12.1, 9.95, 10.21] | [120.58, 401.54, -10.53, -12.42, -12.45, -12.06] |
| Qwen3.5-122B-A10B | [23.46, 1.06, 3.1, -2.05, 3.78, 3.65] | [-3.14, 323.78, 15.49, 22.46, -28.13, -58.98] |
| Qwen3.5-35B-A3B | [-167.36, -117.31, -21.47, -14.3, -0.06, -1.57] | [253.44, 397.98, 91.1, 43.01, -49.06, -92.45] |
| Qwen3.5-397B-A17B | [85.06, 27.46, 0.03, 0.13, 0.86, 2.18] | [7.58, 396.13, -18.53, -23.26, -25.44, -51.55] |
| minimax_m3 | [179.04, -371.55, 2.11, 14.66, 16.22, 13.63] | [106.5, 373.7, -3.78, -14.72, -16.42, -14.62] |
| qwen38max | [49.82, -264.26, 82.02, 33.18, 28.8, 12.38] | [149.63, 264.32, -82.24, -33.25, -28.64, -12.51] |
