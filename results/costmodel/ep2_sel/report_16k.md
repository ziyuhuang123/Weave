| model | S | rt | arms | oracle | oracle us | nosample pick | gap | sampled pick | gap | hw rho | mt rho | cpu ns us | cpu s us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.8-2.4t | 131072 | judge | 43 | bm240 | 26015.15 | bm240 | +0.00% | bm240 | +0.00% | 0.964 | 1.000 | 3.53 | 4.50 |
| e896_k16_h7168_i3072 | 131072 | zipf:0.63 | 23 | bm240 | 58202.99 | bm240 | +0.00% | bm240 | +0.00% | 0.980 | 0.999 | 3.27 | 5.01 |

{
 "n_cells": 2,
 "nosample_gap": {
  "n": 2,
  "median": 0.0,
  "max": 0.0,
  "geomean": 0.0
 },
 "sampled_gap": {
  "n": 2,
  "median": 0.0,
  "max": 0.0,
  "geomean": 0.0
 },
 "default_gap": {
  "n": 2,
  "median": 0.08443973228391588,
  "max": 0.11182779174228918,
  "geomean": 0.08409382765289997
 },
 "nosample_over_2pct": 0,
 "sampled_over_2pct": 0,
 "hw_median_abs_rel": {
  "n": 2,
  "median": 0.022717317660517086,
  "max": 0.02337681101573767,
  "geomean": 0.02271710502525459
 },
 "mt_median_abs_rel": {
  "n": 2,
  "median": 0.02865720332565102,
  "max": 0.028657443568135356,
  "geomean": 0.028657203325622937
 },
 "hw_spearman": {
  "n": 2,
  "median": 0.9723313834431686,
  "max": 0.9802050310336777,
  "geomean": 0.9723156673789475
 },
 "mt_spearman": {
  "n": 2,
  "median": 0.9993549170748361,
  "max": 0.9996979764421625,
  "geomean": 0.9993548876429106
 },
 "cpu_nosample_us": {
  "n": 2,
  "median": 3.3995602279901505,
  "max": 3.5329721868038177,
  "geomean": 3.3975369752803948
 },
 "cpu_sampled_us": {
  "n": 2,
  "median": 4.757894203066826,
  "max": 5.010981112718582,
  "geomean": 4.752329325575292
 },
 "cpu_nosample_max": 18.921680748462677,
 "cpu_sampled_max": 18.881168216466904
}
