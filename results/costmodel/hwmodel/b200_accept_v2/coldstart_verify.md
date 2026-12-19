# Item-1 verification: selection cost and first-step GPU wait

All numbers are medians across rounds, in microseconds. `hw over cm` isolates the
hardware model's own marginal cost against the per-model calibration arm (both run the
same sampling/agreement pipeline); `cm over cd` is that shared pipeline cost.


## Marginal CPU cost per step

| Model | hw over cm steady | hw over cm recompute | hw over cm step0 | cm over cd steady | cm over cd recompute |
|---|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 12.34 | 27.26 | 304.26 | -2.48 | 403.81 |
| minimax_m3 | 7.7 | 298.18 | 233.18 | 2.9 | 398.4 |
| Qwen3.5-122B-A10B | -4.29 | -13.34 | 22.56 | 12.55 | 376.68 |
| Qwen3.5-35B-A3B | -4.93 | 5.12 | 63.58 | -5.86 | 359.27 |
| Qwen3.5-397B-A17B | -25.33 | -337.86 | -266.08 | 30.03 | 705.89 |
| qwen38max | -23.71 | -14.82 | -110.78 | 30.3 | 645.96 |

## First-step GPU wait (hw minus cd, per step)

| Model | step0 GPU hw-cd | step0 GPU hw-official | steps 0..5 GPU hw-cd | max CPU first 6 hw | max CPU first 6 cm |
|---|---:|---:|---|---:|---:|
| DeepSeek-V4-Flash | 170.27 | 1730.27 | [170.27, 485.02, 52.19, 63.58, 7.81, 11.3] | 1909.0 | 1604.74 |
| minimax_m3 | 127.87 | 1637.06 | [127.87, 533.73, 5.89, 5.28, 0.06, -2.5] | 1823.02 | 1589.83 |
| Qwen3.5-122B-A10B | 131.39 | 1374.24 | [131.39, 353.57, 59.42, 65.57, -19.1, -49.38] | 1538.73 | 1516.17 |
| Qwen3.5-35B-A3B | -135.33 | 1462.88 | [-135.33, 275.87, 28.64, -74.27, -49.5, -94.08] | 1594.47 | 1530.89 |
| Qwen3.5-397B-A17B | 91.84 | 1351.97 | [91.84, 430.05, -16.29, -11.58, -14.59, -33.76] | 1529.03 | 1795.11 |
| qwen38max | 100.22 | 1324.35 | [100.22, 272.99, 6.18, 8.19, 8.22, -4.38] | 1579.5 | 1690.28 |

## Startup GPU wait attributable to the hardware model itself (hw minus cm)

The calibration arm runs the identical sampling/agreement pipeline, so `hw - cm` is the
part the hardware model adds. `cm - cd` is the shared pipeline's own startup cost.

| Model | steps 0..5 GPU hw-cm | steps 0..5 GPU cm-cd |
|---|---|---|
| DeepSeek-V4-Flash | [334.82, 105.06, 60.77, 95.81, 14.08, 13.89] | [-164.54, 379.97, -8.58, -32.22, -6.27, -2.59] |
| minimax_m3 | [243.23, 141.34, 10.24, 13.28, 12.32, -8.26] | [-115.36, 392.38, -4.35, -8.0, -12.26, 5.76] |
| Qwen3.5-122B-A10B | [23.97, -14.18, 9.18, 12.26, -0.22, -2.08] | [107.42, 367.74, 50.24, 53.31, -18.88, -47.3] |
| Qwen3.5-35B-A3B | [63.71, 26.05, 0.86, -5.5, 2.85, 0.74] | [-199.04, 249.82, 27.78, -68.77, -52.35, -94.82] |
| Qwen3.5-397B-A17B | [-263.58, -107.55, -20.16, -87.14, 6.27, -2.05] | [355.42, 537.6, 3.87, 75.55, -20.86, -31.71] |
| qwen38max | [-157.54, 32.06, 86.08, 34.82, 31.04, 8.19] | [257.76, 240.93, -79.9, -26.62, -22.82, -12.58] |
