# Worst-10 cells: per-candidate measured vs predicted (hw model)

## h20 / minimax-m3 / hold / S=1024 routing=skew  (regret 32.3%)
pick=h_split oracle=h32x64; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h32x64 | 507.9 | 545.6 | +7.4% |
| h32x64+comm | 511.3 | 545.6 | +6.7% |
| h64+comm | 519.4 | 550.8 | +6.0% |
| h64 | 519.6 | 550.8 | +6.0% |
| h32 | 523.2 | 543.1 | +3.8% |
| h_split | 671.8 | 571.7 | -14.9% |
| hw_default | 671.8 | — | — |
| compiled_default | 671.8 | — | — |
| h128 | 945.7 | 883.2 | -6.6% |

## h20 / qwen3.8-2.4t / hold / S=4096 routing=uniform  (regret 29.9%)
pick=h_split oracle=h32x64+comm; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h32x64+comm | 2511.1 | 2883.4 | +14.8% |
| h32x64 | 2531.9 | 2883.4 | +13.9% |
| h64+comm | 2661.2 | 2935.7 | +10.3% |
| h64 | 2734.8 | 2935.7 | +7.3% |
| h32 | 2797.9 | 2864.0 | +2.4% |
| h_split | 3261.1 | 3022.5 | -7.3% |
| hw_default | 3261.1 | — | — |
| compiled_default | 3261.1 | — | — |
| h128 | 3312.2 | 3259.0 | -1.6% |

## h20 / qwen3.8-2.4t / hold / S=4096 routing=concentrated  (regret 29.3%)
pick=h_split oracle=h32x64+comm; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h32x64+comm | 2524.2 | 2823.8 | +11.9% |
| h32x64 | 2549.9 | 2823.8 | +10.7% |
| h64+comm | 2676.5 | 2876.7 | +7.5% |
| h64 | 2753.0 | 2876.7 | +4.5% |
| h32 | 2831.9 | 2806.9 | -0.9% |
| h_split | 3263.5 | 2962.8 | -9.2% |
| hw_default | 3263.5 | — | — |
| compiled_default | 3263.5 | — | — |
| h128 | 3319.4 | 3213.9 | -3.2% |

## h20 / minimax-m3 / hold / S=1024 routing=uniform  (regret 23.8%)
pick=h_split oracle=h64; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h64 | 405.2 | 435.0 | +7.4% |
| h64+comm | 405.3 | 435.0 | +7.3% |
| h32x64 | 413.7 | 465.1 | +12.4% |
| h32x64+comm | 419.3 | 465.1 | +10.9% |
| h32 | 445.0 | 480.5 | +8.0% |
| h_split | 501.5 | 450.9 | -10.1% |
| hw_default | 501.5 | — | — |
| compiled_default | 501.5 | — | — |
| h128 | 949.4 | 872.4 | -8.1% |

## h20 / minimax-m3 / hold / S=1024 routing=spread  (regret 22.9%)
pick=h_split oracle=h64+comm; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h64+comm | 408.8 | 436.9 | +6.9% |
| h64 | 410.8 | 436.9 | +6.3% |
| h32x64 | 418.6 | 459.1 | +9.7% |
| h32x64+comm | 423.0 | 459.1 | +8.5% |
| h32 | 439.0 | 470.2 | +7.1% |
| h_split | 502.4 | 452.8 | -9.9% |
| hw_default | 502.4 | — | — |
| compiled_default | 502.4 | — | — |
| h128 | 948.0 | 874.3 | -7.8% |

## h20 / minimax-m3 / hold / S=1024 routing=concentrated  (regret 22.7%)
pick=h_split oracle=h64+comm; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h64+comm | 409.9 | 432.9 | +5.6% |
| h64 | 411.3 | 432.9 | +5.3% |
| h32x64 | 426.2 | 463.7 | +8.8% |
| h32x64+comm | 430.2 | 463.7 | +7.8% |
| h32 | 454.0 | 479.1 | +5.5% |
| h_split | 502.8 | 448.8 | -10.7% |
| hw_default | 502.8 | — | — |
| compiled_default | 502.8 | — | — |
| h128 | 950.0 | 870.3 | -8.4% |

## h20 / minimax-m3 / hold / S=1024 routing=zipf:1.0  (regret 21.0%)
pick=h_split oracle=h32x64+comm; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h32x64+comm | 700.2 | 750.8 | +7.2% |
| h32x64 | 701.3 | 750.8 | +7.1% |
| h64+comm | 722.6 | 748.7 | +3.6% |
| h64 | 729.5 | 748.7 | +2.6% |
| h32 | 753.8 | 751.8 | -0.3% |
| h_split | 847.2 | 777.5 | -8.2% |
| hw_default | 847.2 | — | — |
| compiled_default | 847.2 | — | — |
| h128 | 1204.7 | 1154.9 | -4.1% |

## h20 / minimax-m3 / hold / S=1024 routing=zipf:1.5  (regret 20.0%)
pick=h_split oracle=h32x64+comm; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h32x64+comm | 849.7 | 905.5 | +6.6% |
| h32x64 | 853.6 | 905.5 | +6.1% |
| h64+comm | 885.0 | 893.7 | +1.0% |
| h64 | 894.0 | 893.7 | -0.0% |
| h32 | 926.1 | 911.3 | -1.6% |
| h_split | 1019.5 | 928.5 | -8.9% |
| hw_default | 1019.5 | — | — |
| compiled_default | 1019.5 | — | — |
| h128 | 1365.6 | 1318.9 | -3.4% |

## h20 / qwen3.5-122b / hold / S=1024 routing=uniform  (regret 19.3%)
pick=h_split oracle=h32x64; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h32x64 | 199.6 | 210.8 | +5.6% |
| h32x64+comm | 201.0 | 210.8 | +4.9% |
| h64 | 202.2 | 209.0 | +3.4% |
| h64+comm | 204.4 | 209.0 | +2.2% |
| h32 | 210.0 | 211.8 | +0.8% |
| h_split | 238.1 | 216.2 | -9.2% |
| hw_default | 238.1 | — | — |
| compiled_default | 238.1 | — | — |
| h128 | 387.3 | 358.7 | -7.4% |

## h20 / qwen3.5-122b / hold / S=1024 routing=spread  (regret 19.2%)
pick=h_split oracle=h32x64; LOO residual=8.24% guard=8.24%

| candidate | measured µs | predicted µs | rel err |
|---|---|---|---|
| h32x64 | 199.0 | 213.7 | +7.4% |
| h32x64+comm | 200.9 | 213.7 | +6.4% |
| h64 | 204.3 | 211.7 | +3.6% |
| h64+comm | 206.2 | 211.7 | +2.7% |
| h32 | 211.8 | 214.7 | +1.4% |
| h_split | 237.2 | 219.0 | -7.7% |
| hw_default | 237.2 | — | — |
| compiled_default | 237.2 | — | — |
| h128 | 383.9 | 361.5 | -5.8% |
