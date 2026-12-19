# HWMODEL2 acceptance (5 arms; full sequence / drop-first-2)

Ratio = baseline/arm; >1 means the arm is faster. hwmodel=runtime_auto (no calibration, LOO params); costmodel=runtime_costmodel (per-model calibration).


## Whole 200-step sequence (incl. startup)

| Model | hw vs official | hw vs cd | hw vs oracle | cm vs official | cm vs cd | cm vs oracle | cd vs official |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 1.0025 | 1.0098 | 0.9756 | 1.0189 | 1.0263 | 0.9915 | 0.9928 |
| minimax_m3 | 1.0104 | 1.0201 | 0.9947 | 1.0037 | 1.0133 | 0.988 | 0.9905 |
| Qwen3.5-122B-A10B | 1.1152 | 1.1297 | 0.9698 | 1.1165 | 1.131 | 0.9709 | 0.9872 |
| Qwen3.5-35B-A3B | 1.3208 | 1.3611 | 0.955 | 1.3179 | 1.3581 | 0.9529 | 0.9705 |
| Qwen3.5-397B-A17B | 1.0659 | 1.0727 | 0.976 | 1.0615 | 1.0682 | 0.972 | 0.9937 |
| qwen38max | 1.0368 | 1.0383 | 0.9938 | 1.0334 | 1.0348 | 0.9905 | 0.9986 |
| **geomean** | **1.0869** | **1.0992** | **0.9774** | **1.0871** | **1.0994** | **0.9775** | **0.9888** |

## Drop first 2 steps

| Model | hw vs official | hw vs cd | hw vs oracle | cm vs official | cm vs cd | cm vs oracle | cd vs official |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 1.0216 | 1.0155 | 0.9926 | 1.0348 | 1.0286 | 1.0055 | 1.006 |
| minimax_m3 | 1.0246 | 1.0246 | 1.0077 | 1.0151 | 1.0152 | 0.9984 | 0.9999 |
| Qwen3.5-122B-A10B | 1.142 | 1.1398 | 0.9907 | 1.1432 | 1.1409 | 0.9917 | 1.002 |
| Qwen3.5-35B-A3B | 1.3716 | 1.3795 | 0.9868 | 1.3661 | 1.374 | 0.9828 | 0.9943 |
| Qwen3.5-397B-A17B | 1.0806 | 1.0779 | 0.9884 | 1.079 | 1.0763 | 0.9869 | 1.0025 |
| qwen38max | 1.041 | 1.0395 | 0.9977 | 1.0378 | 1.0363 | 0.9947 | 1.0014 |
| **geomean** | **1.1074** | **1.1063** | **0.994** | **1.1067** | **1.1055** | **0.9933** | **1.001** |

## Selection overhead & consistency

| Model | hw CPU µs/step | step0 µs | steady µs | recompute µs | hw consistent | hw sources | cm consistent |
|---|---:|---:|---:|---:|---|---|---|
| DeepSeek-V4-Flash | 102.22 | 286.37 | 10.67 | 431.07 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| minimax_m3 | 98.54 | 266.82 | 9.57 | 696.58 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| Qwen3.5-122B-A10B | 80.49 | 197.15 | 8.3 | 363.33 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| Qwen3.5-35B-A3B | 77.8 | -59.78 | -12.46 | 364.39 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| Qwen3.5-397B-A17B | 77.25 | 177.47 | 4.61 | 368.03 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| qwen38max | 81.57 | 224.87 | 7.26 | 631.14 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
