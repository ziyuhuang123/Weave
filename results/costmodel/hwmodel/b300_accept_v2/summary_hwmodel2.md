# HWMODEL2 acceptance (5 arms; full sequence / drop-first-2)

Ratio = baseline/arm; >1 means the arm is faster. hwmodel=runtime_auto (no calibration, LOO params); costmodel=runtime_costmodel (per-model calibration).


## Whole 200-step sequence (incl. startup)

| Model | hw vs official | hw vs cd | hw vs oracle | cm vs official | cm vs cd | cm vs oracle | cd vs official |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 0.977 | 0.9941 | 0.9466 | 1.0326 | 1.0507 | 1.0005 | 0.9828 |
| Qwen3.5-122B-A10B | 1.1378 | 1.1535 | 0.9749 | 1.1431 | 1.1589 | 0.9794 | 0.9864 |
| Qwen3.5-35B-A3B | 1.322 | 1.3443 | 0.963 | 1.3126 | 1.3347 | 0.9562 | 0.9834 |
| Qwen3.5-397B-A17B | 1.0852 | 1.0906 | 0.9695 | 1.095 | 1.1005 | 0.9783 | 0.9951 |
| minimax_m3 | 0.979 | 0.9959 | 0.9683 | 1.0054 | 1.0227 | 0.9945 | 0.983 |
| qwen38max | 0.9971 | 1.007 | 0.9507 | 1.0391 | 1.0494 | 0.9908 | 0.9902 |
| **geomean** | **1.0766** | **1.091** | **0.9621** | **1.1001** | **1.1148** | **0.9832** | **0.9868** |

## Drop first 2 steps

| Model | hw vs official | hw vs cd | hw vs oracle | cm vs official | cm vs cd | cm vs oracle | cd vs official |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek-V4-Flash | 0.9874 | 0.9965 | 0.9557 | 1.0467 | 1.0563 | 1.0131 | 0.9909 |
| Qwen3.5-122B-A10B | 1.162 | 1.162 | 0.993 | 1.1672 | 1.1672 | 0.9974 | 1.0 |
| Qwen3.5-35B-A3B | 1.3615 | 1.3632 | 0.987 | 1.3589 | 1.3607 | 0.9851 | 0.9987 |
| Qwen3.5-397B-A17B | 1.0987 | 1.096 | 0.9803 | 1.1078 | 1.1051 | 0.9885 | 1.0025 |
| minimax_m3 | 0.9867 | 0.9976 | 0.9751 | 1.015 | 1.0261 | 1.003 | 0.9891 |
| qwen38max | 1.0004 | 1.0075 | 0.9536 | 1.0434 | 1.0508 | 0.9946 | 0.993 |
| **geomean** | **1.0918** | **1.0966** | **0.974** | **1.1175** | **1.1224** | **0.9969** | **0.9957** |

## Selection overhead & consistency

| Model | hw CPU µs/step | step0 µs | steady µs | recompute µs | hw consistent | hw sources | cm consistent |
|---|---:|---:|---:|---:|---|---|---|
| DeepSeek-V4-Flash | 50.76 | 294.32 | 1.57 | None | 1000/1000 | {'hwmodel': 200} | 1000/1000 |
| Qwen3.5-122B-A10B | 58.83 | 117.33 | -2.64 | 336.81 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| Qwen3.5-35B-A3B | 57.4 | 131.48 | 4.93 | 328.72 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| Qwen3.5-397B-A17B | 61.08 | 176.02 | 6.43 | 383.11 | 1000/1000 | {'compiled_default': 1, 'hwmodel': 199} | 1000/1000 |
| minimax_m3 | 51.7 | 290.83 | 1.65 | None | 1000/1000 | {'hwmodel': 200} | 1000/1000 |
| qwen38max | 55.31 | 219.58 | 1.84 | None | 1000/1000 | {'hwmodel': 200} | 1000/1000 |
