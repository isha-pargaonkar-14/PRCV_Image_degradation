# VGGT4D layers that respond to motion (clean Sintel)

Moving vs static tokens (GT motion masks, valid pixels only, token = moving if most of its valid pixels are; tokens with < 50% valid pixels dropped). strength = |AUROC - 0.5| x 2; d = Cohen's d (moving - static). Pooled per partition. Ranking and every selection use **train** scenes only; heldout is reported beside it for the same rows.

Scenes: train 16 (alley_1, alley_2, ambush_2, ambush_4, ambush_5, ambush_6, ambush_7, bamboo_1, bamboo_2, bandage_1, bandage_2, mountain_1, shaman_2, shaman_3, sleeping_1, sleeping_2); heldout 7 (cave_2, cave_4, market_2, market_5, market_6, temple_2, temple_3).

## Top 10 (field, layer) by pooled train strength

| rank | field | layer | VGGT4D band | AUROC | strength | d | strength (scene mean) | scene sd | scenes | heldout AUROC | heldout d |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | qq_mean | 6 | yes | 0.205 | 0.590 | -1.141 | 0.623 | 0.238 | 16 | 0.262 | -0.889 |
| 2 | qq_mean | 23 |  | 0.793 | 0.585 | 1.098 | 0.542 | 0.188 | 16 | 0.744 | 0.847 |
| 3 | qk_std | 0 | yes | 0.780 | 0.559 | 1.013 | 0.612 | 0.162 | 16 | 0.670 | 0.669 |
| 4 | qq_mean | 5 | yes | 0.223 | 0.554 | -1.063 | 0.733 | 0.182 | 16 | 0.270 | -0.898 |
| 5 | qk_mean | 1 |  | 0.774 | 0.548 | 0.948 | 0.512 | 0.208 | 16 | 0.652 | 0.495 |
| 6 | kk_std | 21 |  | 0.240 | 0.519 | -0.914 | 0.469 | 0.267 | 16 | 0.320 | -0.632 |
| 7 | qq_mean | 21 | yes | 0.732 | 0.464 | 0.813 | 0.425 | 0.244 | 16 | 0.714 | 0.732 |
| 8 | qq_mean | 8 |  | 0.270 | 0.460 | -0.767 | 0.488 | 0.258 | 16 | 0.333 | -0.560 |
| 9 | qk_mean | 17 |  | 0.278 | 0.444 | -0.799 | 0.254 | 0.197 | 16 | 0.402 | -0.334 |
| 10 | qk_std | 21 |  | 0.284 | 0.431 | -0.771 | 0.409 | 0.250 | 16 | 0.360 | -0.511 |

## Best layer per statistic (train)

| field | best layer | AUROC | strength | d | heldout AUROC | mean strength, VGGT4D band | mean strength, all layers |
|---|---|---|---|---|---|---|---|
| qq_mean | 6 | 0.205 | 0.590 | -1.141 | 0.262 | 0.337 | 0.258 |
| qq_std | 19 | 0.328 | 0.345 | -0.535 | 0.306 | 0.187 | 0.149 |
| kk_mean | 6 | 0.315 | 0.369 | -0.699 | 0.438 | 0.130 | 0.193 |
| kk_std | 21 | 0.240 | 0.519 | -0.914 | 0.320 | nan | 0.151 |
| qk_mean | 1 | 0.774 | 0.548 | 0.948 | 0.652 | nan | 0.182 |
| qk_std | 0 | 0.780 | 0.559 | 1.013 | 0.670 | 0.559 | 0.220 |

VGGT4D's own bands (run/vggt4d_layers.VGGT4D_TERMS): mean train strength 0.316 over 14 cues vs 0.179 over the other 130.

## Motion vs degradation

Degradation effects: `results/isha/layer_summary.csv` - layer_study (frame, patch, real, sweep; mean over conditions). Measure: degradation strength. Classes by terciles over the 144 cues on each axis, with an absolute floor (strength >= 0.2, |d| >= 0.3) for "high".

### Respond to motion but not degradation (41)

| field | layer | VGGT4D band | motion strength | motion AUROC | deg strength | deg |d| |
|---|---|---|---|---|---|---|
| qq_mean | 6 | yes | 0.590 | 0.205 | 0.135 | 0.253 |
| qq_mean | 23 |  | 0.585 | 0.793 | 0.086 | 0.158 |
| qk_std | 0 | yes | 0.559 | 0.780 | 0.121 | 0.230 |
| qq_mean | 5 | yes | 0.554 | 0.223 | 0.189 | 0.388 |
| qk_mean | 1 |  | 0.548 | 0.774 | 0.130 | 0.233 |
| kk_std | 21 |  | 0.519 | 0.240 | 0.074 | 0.139 |
| qq_mean | 21 | yes | 0.464 | 0.732 | 0.105 | 0.201 |
| qq_mean | 8 |  | 0.460 | 0.270 | 0.099 | 0.164 |
| qk_std | 21 |  | 0.431 | 0.284 | 0.078 | 0.147 |
| qq_mean | 7 | yes | 0.414 | 0.293 | 0.153 | 0.332 |
| qk_mean | 16 |  | 0.379 | 0.310 | 0.168 | 0.316 |
| kk_mean | 6 |  | 0.369 | 0.315 | 0.121 | 0.210 |
| qk_mean | 22 |  | 0.346 | 0.327 | 0.146 | 0.282 |
| qq_mean | 2 |  | 0.346 | 0.327 | 0.116 | 0.210 |
| qq_std | 19 | yes | 0.345 | 0.328 | 0.029 | 0.054 |
| qq_std | 5 |  | 0.334 | 0.333 | 0.041 | 0.072 |
| qk_std | 8 |  | 0.332 | 0.334 | 0.146 | 0.266 |
| kk_std | 5 |  | 0.327 | 0.337 | 0.053 | 0.090 |
| qk_std | 12 |  | 0.324 | 0.338 | 0.063 | 0.114 |
| kk_mean | 4 |  | 0.323 | 0.338 | 0.139 | 0.257 |
| qk_std | 10 |  | 0.321 | 0.339 | 0.068 | 0.122 |
| kk_mean | 12 |  | 0.321 | 0.661 | 0.095 | 0.158 |
| qk_std | 3 |  | 0.319 | 0.341 | 0.150 | 0.269 |
| qq_std | 21 |  | 0.316 | 0.342 | 0.051 | 0.078 |
| qq_mean | 12 |  | 0.316 | 0.658 | 0.076 | 0.139 |
| kk_mean | 17 |  | 0.313 | 0.656 | 0.199 | 0.347 |
| qk_std | 5 |  | 0.310 | 0.345 | 0.190 | 0.356 |
| kk_mean | 1 |  | 0.309 | 0.655 | 0.070 | 0.121 |
| kk_std | 4 |  | 0.304 | 0.348 | 0.063 | 0.105 |
| kk_std | 6 |  | 0.292 | 0.354 | 0.058 | 0.100 |
| kk_std | 3 |  | 0.289 | 0.355 | 0.041 | 0.075 |
| kk_mean | 13 |  | 0.288 | 0.644 | 0.038 | 0.064 |
| kk_mean | 7 |  | 0.280 | 0.360 | 0.105 | 0.171 |
| qk_std | 9 |  | 0.276 | 0.362 | 0.107 | 0.177 |
| qq_mean | 18 | yes | 0.268 | 0.366 | 0.088 | 0.158 |
| kk_mean | 2 |  | 0.263 | 0.368 | 0.167 | 0.341 |
| kk_std | 10 |  | 0.262 | 0.631 | 0.031 | 0.053 |
| qq_std | 17 |  | 0.259 | 0.629 | 0.049 | 0.088 |
| kk_mean | 5 |  | 0.258 | 0.371 | 0.123 | 0.227 |
| qq_std | 23 |  | 0.244 | 0.378 | 0.068 | 0.124 |
| qk_mean | 10 |  | 0.237 | 0.619 | 0.104 | 0.190 |

### Respond to degradation but not motion (9)

| field | layer | VGGT4D band | motion strength | motion AUROC | deg strength | deg |d| |
|---|---|---|---|---|---|---|
| qk_mean | 0 |  | 0.007 | 0.496 | 0.445 | 1.266 |
| qk_std | 17 |  | 0.100 | 0.550 | 0.280 | 0.990 |
| qk_mean | 3 |  | 0.169 | 0.416 | 0.259 | 0.657 |
| qk_mean | 8 |  | 0.036 | 0.482 | 0.241 | 0.492 |
| qq_mean | 4 | yes | 0.176 | 0.412 | 0.237 | 0.497 |
| qk_std | 4 |  | 0.098 | 0.451 | 0.229 | 0.434 |
| qk_mean | 7 |  | 0.157 | 0.579 | 0.225 | 0.529 |
| qk_mean | 5 |  | 0.111 | 0.555 | 0.217 | 0.523 |
| qk_std | 2 |  | 0.110 | 0.445 | 0.212 | 0.418 |

### Respond to both (7)

| field | layer | VGGT4D band | motion strength | motion AUROC | deg strength | deg |d| |
|---|---|---|---|---|---|---|
| qk_mean | 17 |  | 0.444 | 0.278 | 0.278 | 0.596 |
| qq_mean | 17 | yes | 0.323 | 0.661 | 0.356 | 1.017 |
| qq_mean | 3 | yes | 0.320 | 0.340 | 0.207 | 0.450 |
| qk_std | 7 |  | 0.302 | 0.349 | 0.246 | 0.499 |
| qk_mean | 4 |  | 0.276 | 0.638 | 0.292 | 0.733 |
| qq_mean | 19 | yes | 0.256 | 0.628 | 0.244 | 0.519 |
| qk_std | 6 |  | 0.244 | 0.378 | 0.250 | 0.535 |

Spearman rho (motion strength vs degradation strength, 144 cues): 0.278.

Figures: `figures/layers_motion/effect_vs_layer.png`, `figures/layers_motion/motion_vs_degradation.png`
