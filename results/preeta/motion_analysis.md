# Motion analysis (Week 2)

Condition: `dynamic`. Bins by dyn_frac, largest_comp_frac with thresholds 0.1, 0.3 (small / moderate / large). Partitions from `data.splits`; heldout scenes are reported, never used for tuning.

## Overview

Pose columns (ATE, ρ with ATE) leave out pose-degenerate sequences (counted in `pose degenerate`, Sintel + TUM). dyn − static AbsRel: paired gap under the all-pixel and the static-pixel scale fit, median first (robust to single scenes), then mean; the static-pixel fit leaves out depth-scale outliers (counted in `scale outliers`).

| model | Sintel n | pose degenerate | scale outliers | ATE | stage1 ATE | depth AbsRel | dyn − static median (all-px) | dyn − static median (static-px) | dyn − static mean (all-px) | dyn − static mean (static-px) | mask IoU | ρ(dyn_frac, ATE) | ρ(dyn_frac, AbsRel) | TUM n | TUM ATE | TUM AbsRel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vggt | 23 | 5 | 1 | 0.259 | – | 0.248 | 0.022 | 0.035 | 0.053 | 0.115 | – | 0.487 | 0.655 | 6 | 0.012 | 0.095 |
| vggt4d | 23 | 5 | 1 | 0.258 | 0.259 | 0.248 | 0.022 | 0.035 | 0.053 | 0.115 | 0.315 | 0.479 | 0.655 | 6 | 0.012 | 0.095 |
| easi3r | 23 | 0 | 0 | – | – | – | – | – | – | – | 0.223 | – | – | 0 | – | – |

## vggt

- no masks_sintel_vggt*.csv: no mask IoU / miss rate
- 1 depth-scale outlier(s) (depth_scale_ratio outside [0.5, 2]) left out of static-pixel-scale statistics: ambush_2
- only 0 scene(s) with comoving_frac > 0.01 (< 3): no comoving_frac correlations or bins
- 5 pose-degenerate sequence(s) left out of pose statistics: ambush_2, ambush_7, bandage_1, bandage_2, shaman_2

### Pose-degenerate sequences (excluded from all pose statistics)

GT camera path too short (or too little rotation) for the Sim(3) alignment of camera centres: raw values shown for reference only. Their depth and mask results are still used.

| dataset | scene | partition | GT path length | GT rotation (deg) | ATE (raw) | AUC@30 (raw) |
|---|---|---|---|---|---|---|
| sintel | ambush_2 | train | 0.000 | 81.094 | 0.000 | 0.819 |
| sintel | ambush_7 | train | 0.000 | 1.454 | 0.000 | 0.972 |
| sintel | bandage_1 | train | 0.000 | 0.000 | 0.000 | 0.987 |
| sintel | bandage_2 | train | 0.000 | 0.000 | 0.000 | 1.000 |
| sintel | shaman_2 | train | 0.000 | 0.000 | 0.000 | 1.000 |

### Depth scale outliers (excluded from all static-pixel-scale statistics)

depth_scale_ratio (static-pixel / all-pixel median scale) outside [0.5, 2]: the static-pixel fit is unreliable, so `depth_staticfit_*` is left out of the paired table, the gap correlation, correlations and bin means (raw values for reference only). All-pixel-fit depth, pose and mask results still count.

| scene | partition | depth_scale_ratio | staticfit AbsRel (raw) | staticfit static (raw) | staticfit dynamic (raw) |
|---|---|---|---|---|---|
| ambush_2 | train | 8.491 | 6.677 | 0.560 | 9.514 |

### Sintel: Spearman correlations

ρ over all scenes, and per partition (train / heldout). n = scenes with both values.

| motion | metric | ρ | p | n | ρ train | n | ρ heldout | n |
|---|---|---|---|---|---|---|---|---|
| dyn_frac | ATE | 0.487 | 0.04 | 18 | 0.255 | 11 | 0.536 | 7 |
| dyn_frac | RPE_trans | 0.455 | 0.058 | 18 | 0.205 | 11 | 0.571 | 7 |
| dyn_frac | RPE_rot_deg | 0.707 | 0.001 | 18 | 0.501 | 11 | 0.786 | 7 |
| dyn_frac | ate_rel | 0.715 | 0.00086 | 18 | 0.834 | 11 | 0.714 | 7 |
| dyn_frac | depth_AbsRel | 0.655 | 0.00069 | 23 | 0.627 | 16 | 0.679 | 7 |
| dyn_frac | depth_staticfit_AbsRel | 0.548 | 0.0082 | 22 | 0.504 | 15 | 0.607 | 7 |
| largest_comp_frac | ATE | 0.423 | 0.08 | 18 | 0.155 | 11 | 0.571 | 7 |
| largest_comp_frac | RPE_trans | 0.387 | 0.11 | 18 | 0.114 | 11 | 0.536 | 7 |
| largest_comp_frac | RPE_rot_deg | 0.649 | 0.0035 | 18 | 0.392 | 11 | 0.821 | 7 |
| largest_comp_frac | ate_rel | 0.684 | 0.0018 | 18 | 0.770 | 11 | 0.750 | 7 |
| largest_comp_frac | depth_AbsRel | 0.601 | 0.0024 | 23 | 0.568 | 16 | 0.643 | 7 |
| largest_comp_frac | depth_staticfit_AbsRel | 0.501 | 0.018 | 22 | 0.433 | 15 | 0.643 | 7 |

### Sintel: static vs dynamic depth AbsRel (paired)

Two median scale fits: all scored pixels (the standard metric) and GT-static pixels only. Static-pixel error that drops under the static-pixel fit was a scale effect of the moving object; what remains is geometry error. The static-pixel row leaves out depth-scale outliers, so its n can be smaller.

| scale fit | n scenes | mean static | median static | mean dynamic | median dynamic | mean gap | median gap | dynamic worse | Wilcoxon p | ρ(gap, dyn_frac) | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all-pixel scale | 21 | 0.292 | 0.170 | 0.345 | 0.241 | 0.053 | 0.022 | 13/21 | 0.45 | -0.586 | 0.0053 |
| static-pixel scale | 20 | 0.220 | 0.147 | 0.335 | 0.246 | 0.115 | 0.035 | 13/20 | 0.22 | -0.483 | 0.031 |

### Sintel: bins by dyn_frac (thresholds 0.1, 0.3)

`n pose` = scenes with pose metrics (pose-degenerate scenes have none); `n static-px` = scenes with static-pixel-fit depth (depth-scale outliers have none).

| bin | range | n | train / heldout | n pose | n static-px | ate_rel | ATE | RPE_trans | RPE_rot_deg | depth_AbsRel | depth_staticfit_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel | depth_staticfit_static_AbsRel | depth_staticfit_dynamic_AbsRel | scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small | [0, 0.1) | 8 | 7 / 1 | 8 | 8 | 0.022 | 0.281 | 0.184 | 0.128 | 0.113 | 0.113 | 0.087 | 0.455 | 0.086 | 0.456 | alley_2, bamboo_1, bamboo_2, mountain_1, shaman_3, sleeping_1, sleeping_2, temple_2 |
| moderate | [0.1, 0.3) | 6 | 3 / 3 | 5 | 6 | 0.085 | 0.076 | 0.034 | 0.188 | 0.194 | 0.191 | 0.160 | 0.300 | 0.158 | 0.291 | alley_1, ambush_4, ambush_7, market_2, market_5, market_6 |
| large | [0.3, 1] | 9 | 6 / 3 | 5 | 8 | 0.162 | 0.407 | 0.130 | 1.050 | 0.405 | 0.356 | 0.511 | 0.301 | 0.360 | 0.277 | ambush_2, ambush_5, ambush_6, bandage_1, bandage_2, cave_2, cave_4, shaman_2, temple_3 |

### Sintel: bins by largest_comp_frac (thresholds 0.1, 0.3)

`n pose` = scenes with pose metrics (pose-degenerate scenes have none); `n static-px` = scenes with static-pixel-fit depth (depth-scale outliers have none).

| bin | range | n | train / heldout | n pose | n static-px | ate_rel | ATE | RPE_trans | RPE_rot_deg | depth_AbsRel | depth_staticfit_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel | depth_staticfit_static_AbsRel | depth_staticfit_dynamic_AbsRel | scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small | [0, 0.1) | 8 | 7 / 1 | 8 | 8 | 0.022 | 0.281 | 0.184 | 0.128 | 0.113 | 0.113 | 0.087 | 0.455 | 0.086 | 0.456 | alley_2, bamboo_1, bamboo_2, mountain_1, shaman_3, sleeping_1, sleeping_2, temple_2 |
| moderate | [0.1, 0.3) | 11 | 6 / 5 | 9 | 11 | 0.126 | 0.259 | 0.086 | 0.630 | 0.341 | 0.317 | 0.366 | 0.337 | 0.290 | 0.328 | alley_1, ambush_4, ambush_5, ambush_6, ambush_7, bandage_2, cave_2, market_2, market_5, market_6, temple_3 |
| large | [0.3, 1] | 4 | 3 / 1 | 1 | 3 | 0.101 | 0.087 | 0.051 | 0.521 | 0.265 | 0.170 | 0.382 | 0.200 | 0.213 | 0.119 | ambush_2, bandage_1, cave_4, shaman_2 |

### Sintel: scenes with the most co-moving content

| scene | partition | comoving_frac | comoving / dynamic | ATE | depth_AbsRel | depth_dynamic_AbsRel |
|---|---|---|---|---|---|---|
| alley_1 | train | 0.006 | 0.035 | 0.010 | 0.247 | 0.774 |
| temple_3 | heldout | 0.002 | 0.007 | 0.530 | 0.606 | 0.610 |
| cave_4 | heldout | 0.001 | 0.003 | 0.087 | 0.251 | 0.205 |
| market_6 | heldout | 0.001 | 0.005 | 0.043 | 0.268 | 0.162 |
| ambush_5 | train | 0.001 | 0.002 | 0.046 | 0.536 | 0.204 |

### TUM: human motion and camera motion groups

| group | n | ATE | RPE_trans | RPE_rot_deg | ate_rel | depth_AbsRel | scenes |
|---|---|---|---|---|---|---|---|
| walking | 4 | 0.015 | 0.014 | 0.380 | 0.015 | 0.105 | fr3_walking_halfsphere, fr3_walking_rpy, fr3_walking_static, fr3_walking_xyz |
| sitting | 2 | 0.008 | 0.008 | 0.252 | 0.018 | 0.075 | fr3_sitting_static, fr3_sitting_xyz |
| static camera | 2 | 0.006 | 0.006 | 0.215 | 0.033 | 0.088 | fr3_sitting_static, fr3_walking_static |
| moving camera | 4 | 0.015 | 0.015 | 0.399 | 0.008 | 0.098 | fr3_sitting_xyz, fr3_walking_halfsphere, fr3_walking_rpy, fr3_walking_xyz |
| walking / static | 1 | 0.006 | 0.007 | 0.210 | 0.037 | 0.075 | fr3_walking_static |
| walking / moving | 3 | 0.017 | 0.017 | 0.437 | 0.008 | 0.114 | fr3_walking_halfsphere, fr3_walking_rpy, fr3_walking_xyz |
| sitting / static | 1 | 0.006 | 0.006 | 0.220 | 0.029 | 0.100 | fr3_sitting_static |
| sitting / moving | 1 | 0.009 | 0.011 | 0.283 | 0.008 | 0.050 | fr3_sitting_xyz |

### TUM vs the Sintel trend

Sintel trend = Spearman ρ(dyn_frac, metric); TUM = walking − sitting (more vs less human motion), matched within camera-motion groups where both exist. `agrees` = same sign. TUM has only a handful of sequences: read this as a direction check, not a test.

| metric | Sintel ρ | n | Sintel large − small | TUM walk − sit | TUM walk − sit (matched) | TUM moving − static cam | agreement |
|---|---|---|---|---|---|---|---|
| ATE | 0.487 | 18 | 0.125 | 0.007 | 0.004 | 0.009 | agrees |
| RPE_trans | 0.455 | 18 | -0.053 | 0.006 | 0.003 | 0.009 | agrees |
| RPE_rot_deg | 0.707 | 18 | 0.921 | 0.129 | 0.072 | 0.183 | agrees |
| ate_rel | 0.715 | 18 | 0.141 | -0.003 | 0.004 | -0.025 | agrees |
| depth_AbsRel | 0.655 | 23 | 0.292 | 0.029 | 0.020 | 0.010 | agrees |

### Sintel: per scene

Pose columns are blank (–) for pose-degenerate scenes; `depth_staticfit_*` = static-pixel scale fit, `depth_scale_ratio` = static-pixel / all-pixel median scale; `depth_staticfit_*` is blank for depth-scale outliers.

| scene | partition | pose degenerate | scale outlier | dyn_frac | largest_comp_frac | comoving_frac | gt_path_length | ATE | ate_rel | RPE_trans | RPE_rot_deg | depth_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel | depth_staticfit_static_AbsRel | depth_staticfit_dynamic_AbsRel | depth_scale_ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alley_1 | train |  |  | 0.169 | 0.159 | 0.006 | 0.150 | 0.010 | 0.064 | 0.007 | 0.049 | 0.247 | 0.127 | 0.774 | 0.123 | 0.757 | 0.990 |
| alley_2 | train |  |  | 0.015 | 0.013 | 0.000 | 1.443 | 0.010 | 0.007 | 0.008 | 0.095 | 0.082 | 0.078 | 0.101 | 0.078 | 0.101 | 1.001 |
| ambush_2 | train | yes | yes | 0.450 | 0.325 | 0.000 | 0.000 | – | – | – | – | 0.502 | 0.880 | 0.353 | – | – | 8.491 |
| ambush_4 | train |  |  | 0.255 | 0.158 | 0.000 | 0.722 | 0.172 | 0.238 | 0.057 | 0.329 | 0.253 | 0.239 | 0.259 | 0.239 | 0.268 | 1.018 |
| ambush_5 | train |  |  | 0.366 | 0.275 | 0.001 | 0.827 | 0.046 | 0.055 | 0.032 | 0.616 | 0.536 | 0.787 | 0.204 | 0.601 | 0.349 | 0.816 |
| ambush_6 | train |  |  | 0.379 | 0.211 | 0.000 | 1.030 | 0.160 | 0.156 | 0.077 | 1.413 | 0.694 | 1.024 | 0.209 | 0.947 | 0.250 | 0.946 |
| ambush_7 | train | yes |  | 0.203 | 0.191 | 0.000 | 0.000 | – | – | – | – | 0.067 | 0.058 | 0.106 | 0.059 | 0.114 | 0.989 |
| bamboo_1 | train |  |  | 0.015 | 0.009 | 0.000 | 0.592 | 0.017 | 0.028 | 0.018 | 0.129 | 0.182 | 0.167 | 0.476 | 0.166 | 0.471 | 0.995 |
| bamboo_2 | train |  |  | 0.044 | 0.029 | 0.001 | 0.279 | 0.012 | 0.042 | 0.007 | 0.077 | 0.182 | 0.169 | 0.261 | 0.171 | 0.272 | 1.010 |
| bandage_1 | train | yes |  | 0.490 | 0.445 | 0.000 | 0.000 | – | – | – | – | 0.203 | 0.214 | 0.191 | 0.225 | 0.109 | 1.160 |
| bandage_2 | train | yes |  | 0.395 | 0.284 | 0.000 | 0.000 | – | – | – | – | 0.274 | 0.196 | 0.390 | 0.132 | 0.312 | 1.222 |
| cave_2 | heldout |  |  | 0.307 | 0.241 | 0.000 | 3.907 | 1.210 | 0.310 | 0.166 | 1.564 | 0.476 | 0.435 | 0.499 | 0.520 | 0.509 | 1.230 |
| cave_4 | heldout |  |  | 0.443 | 0.359 | 0.001 | 0.865 | 0.087 | 0.101 | 0.051 | 0.521 | 0.251 | 0.278 | 0.205 | 0.274 | 0.207 | 0.988 |
| market_2 | heldout |  |  | 0.154 | 0.104 | 0.000 | 0.250 | 0.022 | 0.090 | 0.010 | 0.065 | 0.186 | 0.170 | 0.256 | 0.155 | 0.197 | 0.947 |
| market_5 | heldout |  |  | 0.226 | 0.145 | 0.000 | 7.375 | 0.136 | 0.018 | 0.072 | 0.318 | 0.143 | 0.087 | 0.241 | 0.087 | 0.241 | 1.001 |
| market_6 | heldout |  |  | 0.240 | 0.175 | 0.001 | 3.202 | 0.043 | 0.013 | 0.024 | 0.181 | 0.268 | 0.278 | 0.162 | 0.283 | 0.172 | 1.014 |
| mountain_1 | train |  |  | 0.000 | 0.000 | 0.000 | 208.356 | 2.132 | 0.010 | 1.373 | 0.117 | 0.121 | 0.108 | – | 0.104 | – | 0.989 |
| shaman_2 | train | yes |  | 0.483 | 0.447 | 0.000 | 0.000 | – | – | – | – | 0.104 | 0.157 | 0.049 | 0.139 | 0.042 | 0.945 |
| shaman_3 | train |  |  | 0.098 | 0.062 | 0.001 | 0.213 | 0.007 | 0.031 | 0.004 | 0.125 | 0.093 | 0.077 | 0.237 | 0.078 | 0.238 | 0.998 |
| sleeping_1 | train |  |  | 0.000 | 0.000 | 0.000 | 0.372 | 0.015 | 0.041 | 0.010 | 0.251 | 0.046 | 0.045 | 0.059 | 0.045 | 0.060 | 1.001 |
| sleeping_2 | train |  |  | 0.000 | 0.000 | 0.000 | 0.647 | 0.006 | 0.009 | 0.005 | 0.084 | 0.020 | 0.019 | – | 0.019 | – | 0.999 |
| temple_2 | heldout |  |  | 0.048 | 0.040 | 0.000 | 8.555 | 0.054 | 0.006 | 0.045 | 0.150 | 0.176 | 0.032 | 1.596 | 0.031 | 1.593 | 0.999 |
| temple_3 | heldout |  |  | 0.326 | 0.207 | 0.002 | 2.780 | 0.530 | 0.190 | 0.326 | 1.134 | 0.606 | 0.627 | 0.610 | 0.044 | 0.440 | 0.603 |

### TUM: per sequence

| scene | partition | human motion | camera | pose degenerate | gt_path_length | ATE | RPE_trans | RPE_rot_deg | ate_rel | depth_AbsRel |
|---|---|---|---|---|---|---|---|---|---|---|
| fr3_sitting_static | train | sitting | static |  | 0.216 | 0.006 | 0.006 | 0.220 | 0.029 | 0.100 |
| fr3_sitting_xyz | heldout | sitting | moving |  | 1.157 | 0.009 | 0.011 | 0.283 | 0.008 | 0.050 |
| fr3_walking_halfsphere | train | walking | moving |  | 3.219 | 0.015 | 0.017 | 0.488 | 0.005 | 0.131 |
| fr3_walking_rpy | heldout | walking | moving |  | 1.830 | 0.023 | 0.019 | 0.551 | 0.012 | 0.107 |
| fr3_walking_static | train | walking | static |  | 0.155 | 0.006 | 0.007 | 0.210 | 0.037 | 0.075 |
| fr3_walking_xyz | train | walking | moving |  | 2.240 | 0.015 | 0.015 | 0.272 | 0.007 | 0.104 |

Figures: `figures/motion_analysis/vggt_scatter.png`, `figures/motion_analysis/vggt_static_vs_dynamic.png`, `figures/motion_analysis/vggt_bins_dyn_frac.png`, `figures/motion_analysis/vggt_bins_largest_comp_frac.png`, `figures/motion_analysis/vggt_tum.png`

## vggt4d

- mask metrics from `masks_sintel_vggt4d__vggt4d_global__tuned.csv` (also available: masks_sintel_vggt4d__dynamic_score__tuned.csv, masks_sintel_vggt4d__fused_rule_mean__tuned.csv, masks_sintel_vggt4d__geometric__tuned.csv, masks_sintel_vggt4d__vggt4d_global__t0.0452662.csv, masks_sintel_vggt4d__vggt4d_global__tuned.csv, masks_sintel_vggt4d__vggt4d_unnorm__tuned.csv; choose with --mask_csv)
- 1 depth-scale outlier(s) (depth_scale_ratio outside [0.5, 2]) left out of static-pixel-scale statistics: ambush_2
- only 0 scene(s) with comoving_frac > 0.01 (< 3): no comoving_frac correlations or bins
- 5 pose-degenerate sequence(s) left out of pose statistics: ambush_2, ambush_7, bandage_1, bandage_2, shaman_2

### Pose-degenerate sequences (excluded from all pose statistics)

GT camera path too short (or too little rotation) for the Sim(3) alignment of camera centres: raw values shown for reference only. Their depth and mask results are still used.

| dataset | scene | partition | GT path length | GT rotation (deg) | ATE (raw) | AUC@30 (raw) |
|---|---|---|---|---|---|---|
| sintel | ambush_2 | train | 0.000 | 81.094 | 0.000 | 0.806 |
| sintel | ambush_7 | train | 0.000 | 1.454 | 0.000 | 0.975 |
| sintel | bandage_1 | train | 0.000 | 0.000 | 0.000 | 0.987 |
| sintel | bandage_2 | train | 0.000 | 0.000 | 0.000 | 1.000 |
| sintel | shaman_2 | train | 0.000 | 0.000 | 0.000 | 1.000 |

### Depth scale outliers (excluded from all static-pixel-scale statistics)

depth_scale_ratio (static-pixel / all-pixel median scale) outside [0.5, 2]: the static-pixel fit is unreliable, so `depth_staticfit_*` is left out of the paired table, the gap correlation, correlations and bin means (raw values for reference only). All-pixel-fit depth, pose and mask results still count.

| scene | partition | depth_scale_ratio | staticfit AbsRel (raw) | staticfit static (raw) | staticfit dynamic (raw) |
|---|---|---|---|---|---|
| ambush_2 | train | 8.491 | 6.677 | 0.560 | 9.514 |

### Sintel: Spearman correlations

ρ over all scenes, and per partition (train / heldout). n = scenes with both values.

| motion | metric | ρ | p | n | ρ train | n | ρ heldout | n |
|---|---|---|---|---|---|---|---|---|
| dyn_frac | ATE | 0.479 | 0.044 | 18 | 0.255 | 11 | 0.536 | 7 |
| dyn_frac | RPE_trans | 0.451 | 0.06 | 18 | 0.187 | 11 | 0.571 | 7 |
| dyn_frac | RPE_rot_deg | 0.707 | 0.001 | 18 | 0.501 | 11 | 0.786 | 7 |
| dyn_frac | ate_rel | 0.686 | 0.0017 | 18 | 0.743 | 11 | 0.714 | 7 |
| dyn_frac | stage1_ATE | 0.487 | 0.04 | 18 | 0.255 | 11 | 0.536 | 7 |
| dyn_frac | stage1_ate_rel | 0.715 | 0.00086 | 18 | 0.834 | 11 | 0.714 | 7 |
| dyn_frac | depth_AbsRel | 0.655 | 0.00069 | 23 | 0.627 | 16 | 0.679 | 7 |
| dyn_frac | depth_staticfit_AbsRel | 0.548 | 0.0082 | 22 | 0.504 | 15 | 0.607 | 7 |
| dyn_frac | mask_iou | 0.621 | 0.0016 | 23 | 0.673 | 16 | 0.464 | 7 |
| dyn_frac | mask_miss_rate | -0.269 | 0.24 | 21 | -0.248 | 14 | -0.464 | 7 |
| largest_comp_frac | ATE | 0.417 | 0.085 | 18 | 0.164 | 11 | 0.571 | 7 |
| largest_comp_frac | RPE_trans | 0.385 | 0.11 | 18 | 0.105 | 11 | 0.536 | 7 |
| largest_comp_frac | RPE_rot_deg | 0.649 | 0.0035 | 18 | 0.392 | 11 | 0.821 | 7 |
| largest_comp_frac | ate_rel | 0.650 | 0.0035 | 18 | 0.670 | 11 | 0.750 | 7 |
| largest_comp_frac | stage1_ATE | 0.423 | 0.08 | 18 | 0.155 | 11 | 0.571 | 7 |
| largest_comp_frac | stage1_ate_rel | 0.684 | 0.0018 | 18 | 0.770 | 11 | 0.750 | 7 |
| largest_comp_frac | depth_AbsRel | 0.601 | 0.0024 | 23 | 0.568 | 16 | 0.643 | 7 |
| largest_comp_frac | depth_staticfit_AbsRel | 0.501 | 0.018 | 22 | 0.433 | 15 | 0.643 | 7 |
| largest_comp_frac | mask_iou | 0.612 | 0.0019 | 23 | 0.655 | 16 | 0.429 | 7 |
| largest_comp_frac | mask_miss_rate | -0.290 | 0.2 | 21 | -0.266 | 14 | -0.429 | 7 |

### Sintel: static vs dynamic depth AbsRel (paired)

Two median scale fits: all scored pixels (the standard metric) and GT-static pixels only. Static-pixel error that drops under the static-pixel fit was a scale effect of the moving object; what remains is geometry error. The static-pixel row leaves out depth-scale outliers, so its n can be smaller.

| scale fit | n scenes | mean static | median static | mean dynamic | median dynamic | mean gap | median gap | dynamic worse | Wilcoxon p | ρ(gap, dyn_frac) | p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all-pixel scale | 21 | 0.292 | 0.170 | 0.345 | 0.241 | 0.053 | 0.022 | 13/21 | 0.45 | -0.586 | 0.0053 |
| static-pixel scale | 20 | 0.220 | 0.147 | 0.335 | 0.246 | 0.115 | 0.035 | 13/20 | 0.22 | -0.483 | 0.031 |

### Sintel: bins by dyn_frac (thresholds 0.1, 0.3)

`n pose` = scenes with pose metrics (pose-degenerate scenes have none); `n static-px` = scenes with static-pixel-fit depth (depth-scale outliers have none).

| bin | range | n | train / heldout | n pose | n static-px | ate_rel | ATE | RPE_trans | RPE_rot_deg | stage1_ate_rel | stage1_ATE | depth_AbsRel | depth_staticfit_AbsRel | mask_iou | mask_miss_rate | depth_static_AbsRel | depth_dynamic_AbsRel | depth_staticfit_static_AbsRel | depth_staticfit_dynamic_AbsRel | scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small | [0, 0.1) | 8 | 7 / 1 | 8 | 8 | 0.023 | 0.284 | 0.188 | 0.138 | 0.022 | 0.281 | 0.113 | 0.113 | 0.105 | 0.612 | 0.087 | 0.455 | 0.086 | 0.456 | alley_2, bamboo_1, bamboo_2, mountain_1, shaman_3, sleeping_1, sleeping_2, temple_2 |
| moderate | [0.1, 0.3) | 6 | 3 / 3 | 5 | 6 | 0.080 | 0.073 | 0.037 | 0.221 | 0.085 | 0.076 | 0.194 | 0.191 | 0.362 | 0.375 | 0.160 | 0.300 | 0.158 | 0.291 | alley_1, ambush_4, ambush_7, market_2, market_5, market_6 |
| large | [0.3, 1] | 9 | 6 / 3 | 5 | 8 | 0.162 | 0.400 | 0.128 | 1.064 | 0.162 | 0.407 | 0.405 | 0.356 | 0.471 | 0.360 | 0.511 | 0.301 | 0.360 | 0.277 | ambush_2, ambush_5, ambush_6, bandage_1, bandage_2, cave_2, cave_4, shaman_2, temple_3 |

### Sintel: bins by largest_comp_frac (thresholds 0.1, 0.3)

`n pose` = scenes with pose metrics (pose-degenerate scenes have none); `n static-px` = scenes with static-pixel-fit depth (depth-scale outliers have none).

| bin | range | n | train / heldout | n pose | n static-px | ate_rel | ATE | RPE_trans | RPE_rot_deg | stage1_ate_rel | stage1_ATE | depth_AbsRel | depth_staticfit_AbsRel | mask_iou | mask_miss_rate | depth_static_AbsRel | depth_dynamic_AbsRel | depth_staticfit_static_AbsRel | depth_staticfit_dynamic_AbsRel | scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small | [0, 0.1) | 8 | 7 / 1 | 8 | 8 | 0.023 | 0.284 | 0.188 | 0.138 | 0.022 | 0.281 | 0.113 | 0.113 | 0.105 | 0.612 | 0.087 | 0.455 | 0.086 | 0.456 | alley_2, bamboo_1, bamboo_2, mountain_1, shaman_3, sleeping_1, sleeping_2, temple_2 |
| moderate | [0.1, 0.3) | 11 | 6 / 5 | 9 | 11 | 0.124 | 0.254 | 0.086 | 0.656 | 0.126 | 0.259 | 0.341 | 0.317 | 0.451 | 0.306 | 0.366 | 0.337 | 0.290 | 0.328 | alley_1, ambush_4, ambush_5, ambush_6, ambush_7, bandage_2, cave_2, market_2, market_5, market_6, temple_3 |
| large | [0.3, 1] | 4 | 3 / 1 | 1 | 3 | 0.091 | 0.079 | 0.048 | 0.519 | 0.101 | 0.087 | 0.265 | 0.170 | 0.362 | 0.531 | 0.382 | 0.200 | 0.213 | 0.119 | ambush_2, bandage_1, cave_4, shaman_2 |

### Sintel: scenes with the most co-moving content

| scene | partition | comoving_frac | comoving / dynamic | ATE | depth_AbsRel | depth_dynamic_AbsRel | mask_miss_rate |
|---|---|---|---|---|---|---|---|
| alley_1 | train | 0.006 | 0.035 | 0.010 | 0.247 | 0.774 | 0.316 |
| temple_3 | heldout | 0.002 | 0.007 | 0.487 | 0.606 | 0.610 | 0.013 |
| cave_4 | heldout | 0.001 | 0.003 | 0.079 | 0.251 | 0.205 | 0.819 |
| market_6 | heldout | 0.001 | 0.005 | 0.040 | 0.268 | 0.162 | 0.445 |
| ambush_5 | train | 0.001 | 0.002 | 0.044 | 0.536 | 0.204 | 0.024 |

### TUM: human motion and camera motion groups

| group | n | ATE | RPE_trans | RPE_rot_deg | ate_rel | depth_AbsRel | scenes |
|---|---|---|---|---|---|---|---|
| walking | 4 | 0.015 | 0.014 | 0.378 | 0.015 | 0.105 | fr3_walking_halfsphere, fr3_walking_rpy, fr3_walking_static, fr3_walking_xyz |
| sitting | 2 | 0.008 | 0.008 | 0.250 | 0.019 | 0.075 | fr3_sitting_static, fr3_sitting_xyz |
| static camera | 2 | 0.006 | 0.006 | 0.215 | 0.033 | 0.088 | fr3_sitting_static, fr3_walking_static |
| moving camera | 4 | 0.015 | 0.015 | 0.396 | 0.008 | 0.098 | fr3_sitting_xyz, fr3_walking_halfsphere, fr3_walking_rpy, fr3_walking_xyz |
| walking / static | 1 | 0.006 | 0.006 | 0.210 | 0.036 | 0.075 | fr3_walking_static |
| walking / moving | 3 | 0.018 | 0.017 | 0.434 | 0.008 | 0.114 | fr3_walking_halfsphere, fr3_walking_rpy, fr3_walking_xyz |
| sitting / static | 1 | 0.006 | 0.006 | 0.219 | 0.029 | 0.100 | fr3_sitting_static |
| sitting / moving | 1 | 0.009 | 0.011 | 0.281 | 0.008 | 0.050 | fr3_sitting_xyz |

### TUM vs the Sintel trend

Sintel trend = Spearman ρ(dyn_frac, metric); TUM = walking − sitting (more vs less human motion), matched within camera-motion groups where both exist. `agrees` = same sign. TUM has only a handful of sequences: read this as a direction check, not a test.

| metric | Sintel ρ | n | Sintel large − small | TUM walk − sit | TUM walk − sit (matched) | TUM moving − static cam | agreement |
|---|---|---|---|---|---|---|---|
| ATE | 0.479 | 18 | 0.116 | 0.007 | 0.004 | 0.009 | agrees |
| RPE_trans | 0.451 | 18 | -0.060 | 0.006 | 0.003 | 0.009 | agrees |
| RPE_rot_deg | 0.707 | 18 | 0.926 | 0.128 | 0.072 | 0.181 | agrees |
| ate_rel | 0.686 | 18 | 0.138 | -0.004 | 0.004 | -0.025 | agrees |
| depth_AbsRel | 0.655 | 23 | 0.292 | 0.029 | 0.020 | 0.010 | agrees |

### Sintel: per scene

Pose columns are blank (–) for pose-degenerate scenes; `depth_staticfit_*` = static-pixel scale fit, `depth_scale_ratio` = static-pixel / all-pixel median scale; `depth_staticfit_*` is blank for depth-scale outliers.

| scene | partition | pose degenerate | scale outlier | dyn_frac | largest_comp_frac | comoving_frac | gt_path_length | ATE | ate_rel | RPE_trans | RPE_rot_deg | stage1_ATE | depth_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel | depth_staticfit_static_AbsRel | depth_staticfit_dynamic_AbsRel | depth_scale_ratio | mask_iou | mask_miss_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alley_1 | train |  |  | 0.169 | 0.159 | 0.006 | 0.150 | 0.010 | 0.065 | 0.007 | 0.048 | 0.010 | 0.247 | 0.127 | 0.774 | 0.123 | 0.757 | 0.990 | 0.548 | 0.316 |
| alley_2 | train |  |  | 0.015 | 0.013 | 0.000 | 1.443 | 0.010 | 0.007 | 0.008 | 0.095 | 0.010 | 0.082 | 0.078 | 0.101 | 0.078 | 0.101 | 1.001 | 0.143 | 0.065 |
| ambush_2 | train | yes | yes | 0.450 | 0.325 | 0.000 | 0.000 | – | – | – | – | – | 0.502 | 0.880 | 0.353 | – | – | 8.491 | 0.551 | 0.314 |
| ambush_4 | train |  |  | 0.255 | 0.158 | 0.000 | 0.722 | 0.159 | 0.220 | 0.065 | 0.453 | 0.172 | 0.253 | 0.239 | 0.259 | 0.239 | 0.268 | 1.018 | 0.473 | 0.150 |
| ambush_5 | train |  |  | 0.366 | 0.275 | 0.001 | 0.827 | 0.044 | 0.053 | 0.030 | 0.614 | 0.046 | 0.536 | 0.787 | 0.204 | 0.601 | 0.349 | 0.816 | 0.594 | 0.024 |
| ambush_6 | train |  |  | 0.379 | 0.211 | 0.000 | 1.030 | 0.185 | 0.179 | 0.080 | 1.424 | 0.160 | 0.694 | 1.024 | 0.209 | 0.947 | 0.250 | 0.946 | 0.420 | 0.468 |
| ambush_7 | train | yes |  | 0.203 | 0.191 | 0.000 | 0.000 | – | – | – | – | – | 0.067 | 0.058 | 0.106 | 0.059 | 0.114 | 0.989 | 0.444 | 0.059 |
| bamboo_1 | train |  |  | 0.015 | 0.009 | 0.000 | 0.592 | 0.017 | 0.028 | 0.017 | 0.127 | 0.017 | 0.182 | 0.167 | 0.476 | 0.166 | 0.471 | 0.995 | 0.042 | 0.957 |
| bamboo_2 | train |  |  | 0.044 | 0.029 | 0.001 | 0.279 | 0.011 | 0.040 | 0.007 | 0.078 | 0.012 | 0.182 | 0.169 | 0.261 | 0.171 | 0.272 | 1.010 | 0.472 | 0.433 |
| bandage_1 | train | yes |  | 0.490 | 0.445 | 0.000 | 0.000 | – | – | – | – | – | 0.203 | 0.214 | 0.191 | 0.225 | 0.109 | 1.160 | 0.709 | 0.016 |
| bandage_2 | train | yes |  | 0.395 | 0.284 | 0.000 | 0.000 | – | – | – | – | – | 0.274 | 0.196 | 0.390 | 0.132 | 0.312 | 1.222 | 0.472 | 0.427 |
| cave_2 | heldout |  |  | 0.307 | 0.241 | 0.000 | 3.907 | 1.208 | 0.309 | 0.172 | 1.571 | 1.210 | 0.476 | 0.435 | 0.499 | 0.520 | 0.509 | 1.230 | 0.601 | 0.188 |
| cave_4 | heldout |  |  | 0.443 | 0.359 | 0.001 | 0.865 | 0.079 | 0.091 | 0.048 | 0.519 | 0.087 | 0.251 | 0.278 | 0.205 | 0.274 | 0.207 | 0.988 | 0.165 | 0.819 |
| market_2 | heldout |  |  | 0.154 | 0.104 | 0.000 | 0.250 | 0.021 | 0.083 | 0.010 | 0.065 | 0.022 | 0.186 | 0.170 | 0.256 | 0.155 | 0.197 | 0.947 | 0.189 | 0.735 |
| market_5 | heldout |  |  | 0.226 | 0.145 | 0.000 | 7.375 | 0.134 | 0.018 | 0.076 | 0.344 | 0.136 | 0.143 | 0.087 | 0.241 | 0.087 | 0.241 | 1.001 | 0.251 | 0.546 |
| market_6 | heldout |  |  | 0.240 | 0.175 | 0.001 | 3.202 | 0.040 | 0.012 | 0.025 | 0.197 | 0.043 | 0.268 | 0.278 | 0.162 | 0.283 | 0.172 | 1.014 | 0.269 | 0.445 |
| mountain_1 | train |  |  | 0.000 | 0.000 | 0.000 | 208.356 | 2.151 | 0.010 | 1.402 | 0.119 | 2.132 | 0.121 | 0.108 | – | 0.104 | – | 0.989 | 0.000 | – |
| shaman_2 | train | yes |  | 0.483 | 0.447 | 0.000 | 0.000 | – | – | – | – | – | 0.104 | 0.157 | 0.049 | 0.139 | 0.042 | 0.945 | 0.024 | 0.975 |
| shaman_3 | train |  |  | 0.098 | 0.062 | 0.001 | 0.213 | 0.007 | 0.033 | 0.003 | 0.123 | 0.007 | 0.093 | 0.077 | 0.237 | 0.078 | 0.238 | 0.998 | 0.178 | 0.223 |
| sleeping_1 | train |  |  | 0.000 | 0.000 | 0.000 | 0.372 | 0.021 | 0.056 | 0.019 | 0.329 | 0.015 | 0.046 | 0.045 | 0.059 | 0.045 | 0.060 | 1.001 | 0.000 | 1.000 |
| sleeping_2 | train |  |  | 0.000 | 0.000 | 0.000 | 0.647 | 0.005 | 0.008 | 0.004 | 0.079 | 0.006 | 0.020 | 0.019 | – | 0.019 | – | 0.999 | 0.000 | – |
| temple_2 | heldout |  |  | 0.048 | 0.040 | 0.000 | 8.555 | 0.053 | 0.006 | 0.044 | 0.151 | 0.054 | 0.176 | 0.032 | 1.596 | 0.031 | 1.593 | 0.999 | 0.005 | 0.995 |
| temple_3 | heldout |  |  | 0.326 | 0.207 | 0.002 | 2.780 | 0.487 | 0.175 | 0.309 | 1.189 | 0.530 | 0.606 | 0.627 | 0.610 | 0.044 | 0.440 | 0.603 | 0.699 | 0.013 |

### TUM: per sequence

| scene | partition | human motion | camera | pose degenerate | gt_path_length | ATE | RPE_trans | RPE_rot_deg | ate_rel | depth_AbsRel |
|---|---|---|---|---|---|---|---|---|---|---|
| fr3_sitting_static | train | sitting | static |  | 0.216 | 0.006 | 0.006 | 0.219 | 0.029 | 0.100 |
| fr3_sitting_xyz | heldout | sitting | moving |  | 1.157 | 0.009 | 0.011 | 0.281 | 0.008 | 0.050 |
| fr3_walking_halfsphere | train | walking | moving |  | 3.219 | 0.015 | 0.017 | 0.483 | 0.005 | 0.131 |
| fr3_walking_rpy | heldout | walking | moving |  | 1.830 | 0.023 | 0.019 | 0.549 | 0.012 | 0.107 |
| fr3_walking_static | train | walking | static |  | 0.155 | 0.006 | 0.006 | 0.210 | 0.036 | 0.075 |
| fr3_walking_xyz | train | walking | moving |  | 2.240 | 0.015 | 0.015 | 0.270 | 0.007 | 0.104 |

Figures: `figures/motion_analysis/vggt4d_scatter.png`, `figures/motion_analysis/vggt4d_static_vs_dynamic.png`, `figures/motion_analysis/vggt4d_bins_dyn_frac.png`, `figures/motion_analysis/vggt4d_bins_largest_comp_frac.png`, `figures/motion_analysis/vggt4d_tum.png`

## easi3r

- no dynamic_sintel_easi3r.csv: no Sintel pose / depth
- no dynamic_tum_easi3r.csv: no TUM analysis
- mask metrics from `masks_sintel_easi3r__easi3r_global__tuned.csv` (also available: masks_sintel_easi3r.csv, masks_sintel_easi3r__dynamic_mask_easi3r.csv, masks_sintel_easi3r__dynamic_score__tuned.csv, masks_sintel_easi3r__dynamic_score_unnorm__t0.07.csv, masks_sintel_easi3r__dynamic_score_unnorm__t0.09.csv, masks_sintel_easi3r__dynamic_score_unnorm__t0.11.csv, masks_sintel_easi3r__dynamic_score_unnorm__tuned.csv, masks_sintel_easi3r__easi3r_global__t0.059812.csv, masks_sintel_easi3r__easi3r_global__tuned.csv; choose with --mask_csv)
- only 0 scene(s) with comoving_frac > 0.01 (< 3): no comoving_frac correlations or bins

### Sintel: Spearman correlations

ρ over all scenes, and per partition (train / heldout). n = scenes with both values.

| motion | metric | ρ | p | n | ρ train | n | ρ heldout | n |
|---|---|---|---|---|---|---|---|---|
| dyn_frac | mask_iou | 0.358 | 0.093 | 23 | 0.428 | 16 | 0.143 | 7 |
| dyn_frac | mask_miss_rate | 0.086 | 0.71 | 21 | 0.182 | 14 | -0.107 | 7 |
| largest_comp_frac | mask_iou | 0.343 | 0.11 | 23 | 0.413 | 16 | 0.214 | 7 |
| largest_comp_frac | mask_miss_rate | 0.099 | 0.67 | 21 | 0.231 | 14 | -0.143 | 7 |

### Sintel: bins by dyn_frac (thresholds 0.1, 0.3)

`n pose` = scenes with pose metrics (pose-degenerate scenes have none); `n static-px` = scenes with static-pixel-fit depth (depth-scale outliers have none).

| bin | range | n | train / heldout | mask_iou | mask_miss_rate | scenes |
|---|---|---|---|---|---|---|
| small | [0, 0.1) | 8 | 7 / 1 | 0.120 | 0.574 | alley_2, bamboo_1, bamboo_2, mountain_1, shaman_3, sleeping_1, sleeping_2, temple_2 |
| moderate | [0.1, 0.3) | 6 | 3 / 3 | 0.323 | 0.466 | alley_1, ambush_4, ambush_7, market_2, market_5, market_6 |
| large | [0.3, 1] | 9 | 6 / 3 | 0.248 | 0.561 | ambush_2, ambush_5, ambush_6, bandage_1, bandage_2, cave_2, cave_4, shaman_2, temple_3 |

### Sintel: bins by largest_comp_frac (thresholds 0.1, 0.3)

`n pose` = scenes with pose metrics (pose-degenerate scenes have none); `n static-px` = scenes with static-pixel-fit depth (depth-scale outliers have none).

| bin | range | n | train / heldout | mask_iou | mask_miss_rate | scenes |
|---|---|---|---|---|---|---|
| small | [0, 0.1) | 8 | 7 / 1 | 0.120 | 0.574 | alley_2, bamboo_1, bamboo_2, mountain_1, shaman_3, sleeping_1, sleeping_2, temple_2 |
| moderate | [0.1, 0.3) | 11 | 6 / 5 | 0.300 | 0.473 | alley_1, ambush_4, ambush_5, ambush_6, ambush_7, bandage_2, cave_2, market_2, market_5, market_6, temple_3 |
| large | [0.3, 1] | 4 | 3 / 1 | 0.219 | 0.659 | ambush_2, bandage_1, cave_4, shaman_2 |

### Sintel: scenes with the most co-moving content

| scene | partition | comoving_frac | comoving / dynamic | mask_miss_rate |
|---|---|---|---|---|
| alley_1 | train | 0.006 | 0.035 | 0.212 |
| temple_3 | heldout | 0.002 | 0.007 | 0.531 |
| cave_4 | heldout | 0.001 | 0.003 | 0.162 |
| market_6 | heldout | 0.001 | 0.005 | 0.576 |
| ambush_5 | train | 0.001 | 0.002 | 0.405 |

### Sintel: per scene

Pose columns are blank (–) for pose-degenerate scenes; `depth_staticfit_*` = static-pixel scale fit, `depth_scale_ratio` = static-pixel / all-pixel median scale; `depth_staticfit_*` is blank for depth-scale outliers.

| scene | partition | pose degenerate | scale outlier | dyn_frac | largest_comp_frac | comoving_frac | mask_iou | mask_miss_rate |
|---|---|---|---|---|---|---|---|---|
| alley_1 | train |  |  | 0.169 | 0.159 | 0.006 | 0.554 | 0.212 |
| alley_2 | train |  |  | 0.015 | 0.013 | 0.000 | 0.182 | 0.699 |
| ambush_2 | train |  |  | 0.450 | 0.325 | 0.000 | 0.227 | 0.717 |
| ambush_4 | train |  |  | 0.255 | 0.158 | 0.000 | 0.340 | 0.311 |
| ambush_5 | train |  |  | 0.366 | 0.275 | 0.001 | 0.411 | 0.405 |
| ambush_6 | train |  |  | 0.379 | 0.211 | 0.000 | 0.346 | 0.272 |
| ambush_7 | train |  |  | 0.203 | 0.191 | 0.000 | 0.084 | 0.803 |
| bamboo_1 | train |  |  | 0.015 | 0.009 | 0.000 | 0.123 | 0.678 |
| bamboo_2 | train |  |  | 0.044 | 0.029 | 0.001 | 0.288 | 0.204 |
| bandage_1 | train |  |  | 0.490 | 0.445 | 0.000 | 0.170 | 0.775 |
| bandage_2 | train |  |  | 0.395 | 0.284 | 0.000 | 0.157 | 0.759 |
| cave_2 | heldout |  |  | 0.307 | 0.241 | 0.000 | 0.238 | 0.444 |
| cave_4 | heldout |  |  | 0.443 | 0.359 | 0.001 | 0.464 | 0.162 |
| market_2 | heldout |  |  | 0.154 | 0.104 | 0.000 | 0.410 | 0.236 |
| market_5 | heldout |  |  | 0.226 | 0.145 | 0.000 | 0.272 | 0.659 |
| market_6 | heldout |  |  | 0.240 | 0.175 | 0.001 | 0.281 | 0.576 |
| mountain_1 | train |  |  | 0.000 | 0.000 | 0.000 | 0.000 | – |
| shaman_2 | train |  |  | 0.483 | 0.447 | 0.000 | 0.015 | 0.982 |
| shaman_3 | train |  |  | 0.098 | 0.062 | 0.001 | 0.145 | 0.577 |
| sleeping_1 | train |  |  | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| sleeping_2 | train |  |  | 0.000 | 0.000 | 0.000 | 0.000 | – |
| temple_2 | heldout |  |  | 0.048 | 0.040 | 0.000 | 0.219 | 0.288 |
| temple_3 | heldout |  |  | 0.326 | 0.207 | 0.002 | 0.206 | 0.531 |

Figures: `figures/motion_analysis/easi3r_scatter.png`, `figures/motion_analysis/easi3r_bins_dyn_frac.png`, `figures/motion_analysis/easi3r_bins_largest_comp_frac.png`
