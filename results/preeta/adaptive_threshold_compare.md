# Fixed vs adaptive motion threshold (Week 4)

Week 3: under degradation the motion scores shrink, so the clean threshold misses motion while AUROC barely changes (calibration). The adaptive threshold t0 * g(d) lowers the threshold where Isha's degradation score d is high (eval/adaptive_threshold.py, fitted on train-partition Sintel, clean + seen degraded types, min miss rate s.t. static-scene FPR <= 0.1). `fused_lr_deg` is the learned alternative: the degradation score as a regression feature (eval.fusion --include_degraded). Heldout scenes and the unseen type (haze) were never used for any fit.

Conditions: `dynamic__motion_blur_1`, `dynamic__motion_blur_3`, `dynamic__motion_blur_5`, `dynamic__defocus_blur_1`, `dynamic__defocus_blur_3`, `dynamic__defocus_blur_5`, `dynamic__low_light_1`, `dynamic__low_light_3`, `dynamic__low_light_5`, `dynamic__haze_1`, `dynamic__haze_3`, `dynamic__haze_5`, `dynamic__jpeg_1`, `dynamic__jpeg_3`, `dynamic__jpeg_5`

## Adaptive fits

- `vggt4d:vggt4d_global`: t = 0.04527 * exp(-0.5722 d), d = pixel degradation (full); train fit: miss 0.531 → 0.419, static FPR 0.0523 → 0.0981
- `vggt4d:fused_rule_mean`: t = 0.7036 * exp(-0.2009 d), d = pixel degradation (full); train fit: miss 0.609 → 0.436, static FPR 0.0283 → 0.0966
- `vggt4d:fused_lr_deg`: t = 0.7176 * exp(-0.3765 d), d = pixel degradation (full); train fit: miss 0.528 → 0.319, static FPR 0.0266 → 0.0966
- `easi3r:easi3r_global`: t = 0.05981 * exp(-0.05337 d), d = pixel degradation (full); train fit: miss 0.577 → 0.555, static FPR 0.0898 → 0.1000

## train partition, moving scenes

**miss_rate** (pooled over the conditions of each severity; seen / unseen types)

| spec | threshold | clean | seen s1 | seen s3 | seen s5 | unseen s1 | unseen s3 | unseen s5 |
|---|---|---|---|---|---|---|---|---|
| `vggt4d:vggt4d_global` | fixed | 0.338 | 0.341 | 0.497 | 0.804 | 0.290 | 0.241 | 0.360 |
| `vggt4d:vggt4d_global` | adaptive | 0.235 | 0.243 | 0.368 | 0.691 | 0.161 | 0.095 | 0.195 |
| `vggt4d:fused_rule_mean` | fixed | 0.417 | 0.506 | 0.583 | 0.786 | 0.410 | 0.376 | 0.398 |
| `vggt4d:fused_rule_mean` | adaptive | 0.301 | 0.339 | 0.401 | 0.604 | 0.249 | 0.204 | 0.181 |
| `vggt4d:fused_lr_deg` | fixed | 0.360 | 0.380 | 0.486 | 0.762 | 0.305 | 0.250 | 0.232 |
| `vggt4d:fused_lr_deg` | adaptive | 0.193 | 0.216 | 0.275 | 0.498 | 0.134 | 0.058 | 0.049 |
| `easi3r:easi3r_global` | fixed | 0.643 | 0.601 | 0.581 | 0.534 | 0.632 | 0.633 | 0.656 |
| `easi3r:easi3r_global` | adaptive | 0.624 | 0.582 | 0.560 | 0.507 | 0.612 | 0.612 | 0.635 |

**fpr** (pooled over the conditions of each severity; seen / unseen types)

| spec | threshold | clean | seen s1 | seen s3 | seen s5 | unseen s1 | unseen s3 | unseen s5 |
|---|---|---|---|---|---|---|---|---|
| `vggt4d:vggt4d_global` | fixed | 0.1659 | 0.1568 | 0.1036 | 0.0454 | 0.1832 | 0.1911 | 0.1756 |
| `vggt4d:vggt4d_global` | adaptive | 0.2460 | 0.2343 | 0.1639 | 0.0789 | 0.2678 | 0.2861 | 0.2769 |
| `vggt4d:fused_rule_mean` | fixed | 0.1178 | 0.0961 | 0.0678 | 0.0439 | 0.1521 | 0.1672 | 0.1773 |
| `vggt4d:fused_rule_mean` | adaptive | 0.2193 | 0.1904 | 0.1560 | 0.1052 | 0.2774 | 0.3102 | 0.3310 |
| `vggt4d:fused_lr_deg` | fixed | 0.0801 | 0.0886 | 0.0731 | 0.0408 | 0.1760 | 0.2318 | 0.2564 |
| `vggt4d:fused_lr_deg` | adaptive | 0.2372 | 0.2457 | 0.2196 | 0.1513 | 0.4010 | 0.4684 | 0.5602 |
| `easi3r:easi3r_global` | fixed | 0.1986 | 0.1919 | 0.1665 | 0.1592 | 0.1870 | 0.1730 | 0.2164 |
| `easi3r:easi3r_global` | adaptive | 0.2140 | 0.2075 | 0.1819 | 0.1750 | 0.2039 | 0.1891 | 0.2361 |

**iou** (pooled over the conditions of each severity; seen / unseen types)

| spec | threshold | clean | seen s1 | seen s3 | seen s5 | unseen s1 | unseen s3 | unseen s5 |
|---|---|---|---|---|---|---|---|---|
| `vggt4d:vggt4d_global` | fixed | 0.439 | 0.445 | 0.382 | 0.172 | 0.455 | 0.479 | 0.416 |
| `vggt4d:vggt4d_global` | adaptive | 0.436 | 0.441 | 0.421 | 0.249 | 0.461 | 0.482 | 0.435 |
| `vggt4d:fused_rule_mean` | fixed | 0.428 | 0.382 | 0.345 | 0.189 | 0.402 | 0.413 | 0.390 |
| `vggt4d:fused_rule_mean` | adaptive | 0.418 | 0.418 | 0.406 | 0.300 | 0.406 | 0.408 | 0.407 |
| `vggt4d:fused_lr_deg` | fixed | 0.514 | 0.488 | 0.420 | 0.212 | 0.452 | 0.438 | 0.430 |
| `vggt4d:fused_lr_deg` | adaptive | 0.467 | 0.448 | 0.434 | 0.343 | 0.389 | 0.387 | 0.350 |
| `easi3r:easi3r_global` | fixed | 0.222 | 0.252 | 0.277 | 0.313 | 0.234 | 0.240 | 0.207 |
| `easi3r:easi3r_global` | adaptive | 0.227 | 0.256 | 0.283 | 0.321 | 0.239 | 0.246 | 0.212 |

## heldout partition, moving scenes

**miss_rate** (pooled over the conditions of each severity; seen / unseen types)

| spec | threshold | clean | seen s1 | seen s3 | seen s5 | unseen s1 | unseen s3 | unseen s5 |
|---|---|---|---|---|---|---|---|---|
| `vggt4d:vggt4d_global` | fixed | 0.478 | 0.491 | 0.616 | 0.781 | 0.496 | 0.465 | 0.406 |
| `vggt4d:vggt4d_global` | adaptive | 0.301 | 0.333 | 0.486 | 0.723 | 0.311 | 0.306 | 0.269 |
| `vggt4d:fused_rule_mean` | fixed | 0.287 | 0.325 | 0.460 | 0.712 | 0.269 | 0.281 | 0.242 |
| `vggt4d:fused_rule_mean` | adaptive | 0.115 | 0.143 | 0.267 | 0.572 | 0.089 | 0.112 | 0.096 |
| `vggt4d:fused_lr_deg` | fixed | 0.377 | 0.390 | 0.526 | 0.745 | 0.307 | 0.292 | 0.265 |
| `vggt4d:fused_lr_deg` | adaptive | 0.153 | 0.169 | 0.313 | 0.578 | 0.096 | 0.097 | 0.095 |
| `easi3r:easi3r_global` | fixed | 0.406 | 0.407 | 0.445 | 0.457 | 0.410 | 0.445 | 0.444 |
| `easi3r:easi3r_global` | adaptive | 0.385 | 0.386 | 0.422 | 0.434 | 0.386 | 0.421 | 0.421 |

**fpr** (pooled over the conditions of each severity; seen / unseen types)

| spec | threshold | clean | seen s1 | seen s3 | seen s5 | unseen s1 | unseen s3 | unseen s5 |
|---|---|---|---|---|---|---|---|---|
| `vggt4d:vggt4d_global` | fixed | 0.1457 | 0.1207 | 0.0761 | 0.0373 | 0.1726 | 0.2066 | 0.2494 |
| `vggt4d:vggt4d_global` | adaptive | 0.2609 | 0.2183 | 0.1392 | 0.0670 | 0.3470 | 0.3917 | 0.4371 |
| `vggt4d:fused_rule_mean` | fixed | 0.1705 | 0.1506 | 0.1135 | 0.0650 | 0.2382 | 0.2783 | 0.3200 |
| `vggt4d:fused_rule_mean` | adaptive | 0.3252 | 0.3016 | 0.2406 | 0.1441 | 0.4302 | 0.4609 | 0.5105 |
| `vggt4d:fused_lr_deg` | fixed | 0.1078 | 0.1183 | 0.0857 | 0.0464 | 0.1920 | 0.2277 | 0.2625 |
| `vggt4d:fused_lr_deg` | adaptive | 0.2763 | 0.2895 | 0.2286 | 0.1491 | 0.4275 | 0.4668 | 0.5274 |
| `easi3r:easi3r_global` | fixed | 0.2997 | 0.2933 | 0.2676 | 0.3149 | 0.3031 | 0.3037 | 0.3351 |
| `easi3r:easi3r_global` | adaptive | 0.3156 | 0.3105 | 0.2870 | 0.3345 | 0.3206 | 0.3210 | 0.3531 |

**iou** (pooled over the conditions of each severity; seen / unseen types)

| spec | threshold | clean | seen s1 | seen s3 | seen s5 | unseen s1 | unseen s3 | unseen s5 |
|---|---|---|---|---|---|---|---|---|
| `vggt4d:vggt4d_global` | fixed | 0.360 | 0.371 | 0.311 | 0.196 | 0.329 | 0.327 | 0.336 |
| `vggt4d:vggt4d_global` | adaptive | 0.388 | 0.399 | 0.360 | 0.229 | 0.333 | 0.315 | 0.312 |
| `vggt4d:fused_rule_mean` | fixed | 0.468 | 0.462 | 0.401 | 0.240 | 0.422 | 0.388 | 0.382 |
| `vggt4d:fused_rule_mean` | adaptive | 0.442 | 0.445 | 0.422 | 0.297 | 0.392 | 0.367 | 0.352 |
| `vggt4d:fused_lr_deg` | fixed | 0.468 | 0.448 | 0.375 | 0.223 | 0.436 | 0.416 | 0.407 |
| `vggt4d:fused_lr_deg` | adaptive | 0.458 | 0.440 | 0.404 | 0.289 | 0.391 | 0.371 | 0.345 |
| `easi3r:easi3r_global` | fixed | 0.309 | 0.312 | 0.305 | 0.276 | 0.306 | 0.287 | 0.274 |
| `easi3r:easi3r_global` | adaptive | 0.312 | 0.314 | 0.307 | 0.279 | 0.309 | 0.291 | 0.278 |

## Static scenes (no GT motion)

**fpr** (pooled over the conditions of each severity; seen / unseen types)

| spec | threshold | clean | seen s1 | seen s3 | seen s5 | unseen s1 | unseen s3 | unseen s5 |
|---|---|---|---|---|---|---|---|---|
| `vggt4d:vggt4d_global` | fixed | 0.0984 | 0.0932 | 0.0383 | 0.0138 | 0.1237 | 0.1209 | 0.0509 |
| `vggt4d:vggt4d_global` | adaptive | 0.1846 | 0.1709 | 0.0748 | 0.0269 | 0.2289 | 0.2454 | 0.1487 |
| `vggt4d:fused_rule_mean` | fixed | 0.0971 | 0.0455 | 0.0135 | 0.0087 | 0.0639 | 0.0715 | 0.0815 |
| `vggt4d:fused_rule_mean` | adaptive | 0.2459 | 0.1632 | 0.0581 | 0.0313 | 0.2076 | 0.2450 | 0.2996 |
| `vggt4d:fused_lr_deg` | fixed | 0.0971 | 0.0451 | 0.0114 | 0.0058 | 0.1295 | 0.0700 | 0.1559 |
| `vggt4d:fused_lr_deg` | adaptive | 0.2401 | 0.1706 | 0.0530 | 0.0303 | 0.2935 | 0.2872 | 0.5389 |
| `easi3r:easi3r_global` | fixed | 0.0985 | 0.1006 | 0.0813 | 0.0852 | 0.1063 | 0.1278 | 0.1606 |
| `easi3r:easi3r_global` | adaptive | 0.1064 | 0.1109 | 0.0915 | 0.0959 | 0.1164 | 0.1423 | 0.1808 |

## Fixed vs adaptive threshold: vggt4d (`vggt4d_global`, t0 0.0453)

Cells: degraded value at the fixed → adaptive threshold (same scenes). recovered = share of the degradation-caused misses (degraded − clean miss, fixed) recovered by the adaptive threshold. **all seen** / **all unseen** = pooled over every whole-sequence condition of that severity.

### train partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 52 | 0.341 → 0.243 | 28.183 | 0.1568 → 0.2343 | 0.445 → 0.441 | 0.2804 → 0.3629 |
| **all seen** | 3 | all | 52 | 0.497 → 0.368 | 0.809 | 0.1036 → 0.1639 | 0.382 → 0.421 | 0.2019 → 0.2791 |
| **all seen** | 5 | all | 52 | 0.804 → 0.691 | 0.243 | 0.0454 → 0.0789 | 0.172 → 0.249 | 0.0825 → 0.1356 |
| motion_blur | 1 | all | 13 | 0.369 → 0.253 | 3.729 | 0.1394 → 0.2120 | 0.442 → 0.453 | 0.2605 → 0.3437 |
| motion_blur | 3 | all | 13 | 0.700 → 0.541 | 0.437 | 0.0597 → 0.1020 | 0.254 → 0.349 | 0.1189 → 0.1898 |
| motion_blur | 5 | all | 13 | 0.928 → 0.868 | 0.101 | 0.0236 → 0.0480 | 0.067 → 0.115 | 0.0355 → 0.0686 |
| defocus_blur | 1 | all | 13 | 0.330 → 0.239 | – | 0.1853 → 0.2793 | 0.428 → 0.410 | 0.3047 → 0.3978 |
| defocus_blur | 3 | all | 13 | 0.434 → 0.289 | 1.508 | 0.1179 → 0.2004 | 0.416 → 0.441 | 0.2282 → 0.3262 |
| defocus_blur | 5 | all | 13 | 0.730 → 0.559 | 0.437 | 0.0647 → 0.1175 | 0.225 → 0.324 | 0.1152 → 0.1972 |
| low_light | 1 | all | 13 | 0.332 → 0.237 | – | 0.1563 → 0.2331 | 0.452 → 0.445 | 0.2822 → 0.3636 |
| low_light | 3 | all | 13 | 0.439 → 0.330 | 1.076 | 0.1196 → 0.1830 | 0.411 → 0.429 | 0.2283 → 0.3028 |
| low_light | 5 | all | 13 | 0.820 → 0.713 | 0.222 | 0.0425 → 0.0714 | 0.159 → 0.235 | 0.0763 → 0.1245 |
| jpeg | 1 | all | 13 | 0.334 → 0.244 | – | 0.1460 → 0.2129 | 0.460 → 0.458 | 0.2741 → 0.3466 |
| jpeg | 3 | all | 13 | 0.417 → 0.313 | 1.316 | 0.1174 → 0.1702 | 0.429 → 0.452 | 0.2320 → 0.2975 |
| jpeg | 5 | all | 13 | 0.737 → 0.623 | 0.285 | 0.0508 → 0.0786 | 0.227 → 0.303 | 0.1030 → 0.1519 |

clean, same scenes (fixed → adaptive): miss_rate 0.338 → 0.235, fpr 0.1659 → 0.2460, iou 0.439 → 0.436

### train partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 13 | 0.290 → 0.161 | – | 0.1832 → 0.2678 | 0.455 → 0.461 | 0.3130 → 0.4085 |
| **all unseen** | 3 | all | 13 | 0.241 → 0.095 | – | 0.1911 → 0.2861 | 0.479 → 0.482 | 0.3308 → 0.4384 |
| **all unseen** | 5 | all | 13 | 0.360 → 0.195 | 7.507 | 0.1756 → 0.2769 | 0.416 → 0.435 | 0.2900 → 0.4068 |
| haze (unseen) | 1 | all | 13 | 0.290 → 0.161 | – | 0.1832 → 0.2678 | 0.455 → 0.461 | 0.3130 → 0.4085 |
| haze (unseen) | 3 | all | 13 | 0.241 → 0.095 | – | 0.1911 → 0.2861 | 0.479 → 0.482 | 0.3308 → 0.4384 |
| haze (unseen) | 5 | all | 13 | 0.360 → 0.195 | 7.507 | 0.1756 → 0.2769 | 0.416 → 0.435 | 0.2900 → 0.4068 |

clean, same scenes (fixed → adaptive): miss_rate 0.338 → 0.235, fpr 0.1659 → 0.2460, iou 0.439 → 0.436

### heldout partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 28 | 0.491 → 0.333 | 12.659 | 0.1207 → 0.2183 | 0.371 → 0.399 | 0.2160 → 0.3285 |
| **all seen** | 3 | all | 28 | 0.616 → 0.486 | 0.948 | 0.0761 → 0.1392 | 0.311 → 0.360 | 0.1516 → 0.2313 |
| **all seen** | 5 | all | 28 | 0.781 → 0.723 | 0.191 | 0.0373 → 0.0670 | 0.196 → 0.229 | 0.0818 → 0.1184 |
| motion_blur | 1 | all | 7 | 0.470 → 0.296 | – | 0.1220 → 0.2226 | 0.385 → 0.418 | 0.2221 → 0.3407 |
| motion_blur | 3 | all | 7 | 0.675 → 0.589 | 0.437 | 0.0471 → 0.0873 | 0.284 → 0.324 | 0.1153 → 0.1667 |
| motion_blur | 5 | all | 7 | 0.863 → 0.802 | 0.157 | 0.0202 → 0.0382 | 0.129 → 0.177 | 0.0489 → 0.0774 |
| defocus_blur | 1 | all | 7 | 0.438 → 0.287 | – | 0.1357 → 0.2369 | 0.397 → 0.413 | 0.2403 → 0.3539 |
| defocus_blur | 3 | all | 7 | 0.551 → 0.368 | 2.523 | 0.0948 → 0.1794 | 0.348 → 0.407 | 0.1818 → 0.2905 |
| defocus_blur | 5 | all | 7 | 0.695 → 0.603 | 0.425 | 0.0547 → 0.1045 | 0.261 → 0.301 | 0.1162 → 0.1764 |
| low_light | 1 | all | 7 | 0.525 → 0.369 | 3.357 | 0.1152 → 0.2195 | 0.351 → 0.376 | 0.2036 → 0.3204 |
| low_light | 3 | all | 7 | 0.654 → 0.544 | 0.628 | 0.0747 → 0.1357 | 0.282 → 0.322 | 0.1414 → 0.2144 |
| low_light | 5 | all | 7 | 0.794 → 0.758 | 0.114 | 0.0338 → 0.0570 | 0.187 → 0.206 | 0.0761 → 0.1024 |
| jpeg | 1 | all | 7 | 0.530 → 0.379 | 2.897 | 0.1097 → 0.1943 | 0.351 → 0.389 | 0.1980 → 0.2989 |
| jpeg | 3 | all | 7 | 0.585 → 0.441 | 1.347 | 0.0876 → 0.1542 | 0.327 → 0.379 | 0.1680 → 0.2535 |
| jpeg | 5 | all | 7 | 0.774 → 0.731 | 0.147 | 0.0405 → 0.0682 | 0.201 → 0.223 | 0.0860 → 0.1176 |

clean, same scenes (fixed → adaptive): miss_rate 0.478 → 0.301, fpr 0.1457 → 0.2609, iou 0.360 → 0.388

### heldout partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 7 | 0.496 → 0.311 | 10.227 | 0.1726 → 0.3470 | 0.329 → 0.333 | 0.2538 → 0.4309 |
| **all unseen** | 3 | all | 7 | 0.465 → 0.306 | – | 0.2066 → 0.3917 | 0.327 → 0.315 | 0.2871 → 0.4660 |
| **all unseen** | 5 | all | 7 | 0.406 → 0.269 | – | 0.2494 → 0.4371 | 0.336 → 0.312 | 0.3339 → 0.5093 |
| haze (unseen) | 1 | all | 7 | 0.496 → 0.311 | 10.227 | 0.1726 → 0.3470 | 0.329 → 0.333 | 0.2538 → 0.4309 |
| haze (unseen) | 3 | all | 7 | 0.465 → 0.306 | – | 0.2066 → 0.3917 | 0.327 → 0.315 | 0.2871 → 0.4660 |
| haze (unseen) | 5 | all | 7 | 0.406 → 0.269 | – | 0.2494 → 0.4371 | 0.336 → 0.312 | 0.3339 → 0.5093 |

clean, same scenes (fixed → adaptive): miss_rate 0.478 → 0.301, fpr 0.1457 → 0.2609, iou 0.360 → 0.388

### static scenes (no GT motion)

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 12 | 1.000 → 0.750 | – | 0.0932 → 0.1709 | 0.000 → 0.000 | 0.0932 → 0.1709 |
| **all seen** | 3 | all | 12 | 1.000 → 1.000 | – | 0.0383 → 0.0748 | 0.000 → 0.000 | 0.0383 → 0.0748 |
| **all seen** | 5 | all | 12 | 1.000 → 1.000 | – | 0.0138 → 0.0269 | 0.000 → 0.000 | 0.0138 → 0.0269 |
| motion_blur | 1 | all | 3 | 1.000 → 1.000 | – | 0.0715 → 0.1402 | 0.000 → 0.000 | 0.0715 → 0.1402 |
| motion_blur | 3 | all | 3 | 1.000 → 1.000 | – | 0.0006 → 0.0043 | 0.000 → 0.000 | 0.0006 → 0.0043 |
| motion_blur | 5 | all | 3 | 1.000 → 1.000 | – | 0.0012 → 0.0058 | 0.000 → 0.000 | 0.0012 → 0.0058 |
| defocus_blur | 1 | all | 3 | 1.000 → 1.000 | – | 0.1131 → 0.2133 | 0.000 → 0.000 | 0.1131 → 0.2133 |
| defocus_blur | 3 | all | 3 | 1.000 → 1.000 | – | 0.0076 → 0.0286 | 0.000 → 0.000 | 0.0076 → 0.0286 |
| defocus_blur | 5 | all | 3 | 1.000 → 1.000 | – | 0.0031 → 0.0087 | 0.000 → 0.000 | 0.0031 → 0.0087 |
| low_light | 1 | all | 3 | 1.000 → 0.000 | – | 0.0917 → 0.1582 | 0.000 → 0.000 | 0.0917 → 0.1582 |
| low_light | 3 | all | 3 | 1.000 → 1.000 | – | 0.0678 → 0.1284 | 0.000 → 0.000 | 0.0678 → 0.1284 |
| low_light | 5 | all | 3 | 1.000 → 1.000 | – | 0.0265 → 0.0516 | 0.000 → 0.000 | 0.0265 → 0.0516 |
| jpeg | 1 | all | 3 | 1.000 → 1.000 | – | 0.0966 → 0.1717 | 0.000 → 0.000 | 0.0966 → 0.1717 |
| jpeg | 3 | all | 3 | 1.000 → 1.000 | – | 0.0774 → 0.1379 | 0.000 → 0.000 | 0.0774 → 0.1379 |
| jpeg | 5 | all | 3 | 1.000 → 1.000 | – | 0.0243 → 0.0413 | 0.000 → 0.000 | 0.0243 → 0.0413 |

clean, same scenes (fixed → adaptive): miss_rate 1.000 → 1.000, fpr 0.0984 → 0.1846, iou 0.000 → 0.000

### static scenes (no GT motion) - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 3 | 1.000 → 1.000 | – | 0.1237 → 0.2289 | 0.000 → 0.000 | 0.1237 → 0.2289 |
| **all unseen** | 3 | all | 3 | 1.000 → 1.000 | – | 0.1209 → 0.2454 | 0.000 → 0.000 | 0.1209 → 0.2454 |
| **all unseen** | 5 | all | 3 | 1.000 → 1.000 | – | 0.0509 → 0.1487 | 0.000 → 0.000 | 0.0509 → 0.1487 |
| haze (unseen) | 1 | all | 3 | 1.000 → 1.000 | – | 0.1237 → 0.2289 | 0.000 → 0.000 | 0.1237 → 0.2289 |
| haze (unseen) | 3 | all | 3 | 1.000 → 1.000 | – | 0.1209 → 0.2454 | 0.000 → 0.000 | 0.1209 → 0.2454 |
| haze (unseen) | 5 | all | 3 | 1.000 → 1.000 | – | 0.0509 → 0.1487 | 0.000 → 0.000 | 0.0509 → 0.1487 |

clean, same scenes (fixed → adaptive): miss_rate 1.000 → 1.000, fpr 0.0984 → 0.1846, iou 0.000 → 0.000

## Fixed vs adaptive threshold: vggt4d (`fused_rule_mean`, t0 0.7036)

Cells: degraded value at the fixed → adaptive threshold (same scenes). recovered = share of the degradation-caused misses (degraded − clean miss, fixed) recovered by the adaptive threshold. **all seen** / **all unseen** = pooled over every whole-sequence condition of that severity.

### train partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 52 | 0.506 → 0.339 | 1.885 | 0.0961 → 0.1904 | 0.382 → 0.418 | 0.1942 → 0.3063 |
| **all seen** | 3 | all | 52 | 0.583 → 0.401 | 1.099 | 0.0678 → 0.1560 | 0.345 → 0.406 | 0.1538 → 0.2651 |
| **all seen** | 5 | all | 52 | 0.786 → 0.604 | 0.493 | 0.0439 → 0.1052 | 0.189 → 0.300 | 0.0859 → 0.1768 |
| motion_blur | 1 | all | 13 | 0.510 → 0.345 | 1.773 | 0.0912 → 0.1788 | 0.383 → 0.423 | 0.1894 → 0.2959 |
| motion_blur | 3 | all | 13 | 0.625 → 0.434 | 0.921 | 0.0538 → 0.1380 | 0.322 → 0.398 | 0.1329 → 0.2435 |
| motion_blur | 5 | all | 13 | 0.859 → 0.698 | 0.363 | 0.0478 → 0.1067 | 0.123 → 0.227 | 0.0709 → 0.1547 |
| defocus_blur | 1 | all | 13 | 0.506 → 0.334 | 1.941 | 0.0960 → 0.1926 | 0.382 → 0.419 | 0.1941 → 0.3092 |
| defocus_blur | 3 | all | 13 | 0.584 → 0.402 | 1.087 | 0.0664 → 0.1512 | 0.346 → 0.408 | 0.1525 → 0.2611 |
| defocus_blur | 5 | all | 13 | 0.708 → 0.514 | 0.666 | 0.0521 → 0.1289 | 0.252 → 0.348 | 0.1112 → 0.2168 |
| low_light | 1 | all | 13 | 0.528 → 0.364 | 1.481 | 0.1060 → 0.2035 | 0.356 → 0.392 | 0.1962 → 0.3101 |
| low_light | 3 | all | 13 | 0.573 → 0.393 | 1.152 | 0.0815 → 0.1800 | 0.342 → 0.391 | 0.1665 → 0.2850 |
| low_light | 5 | all | 13 | 0.831 → 0.671 | 0.388 | 0.0325 → 0.0843 | 0.154 → 0.262 | 0.0660 → 0.1447 |
| jpeg | 1 | all | 13 | 0.479 → 0.312 | 2.698 | 0.0911 → 0.1868 | 0.408 → 0.438 | 0.1970 → 0.3102 |
| jpeg | 3 | all | 13 | 0.550 → 0.373 | 1.330 | 0.0694 → 0.1546 | 0.371 → 0.425 | 0.1632 → 0.2708 |
| jpeg | 5 | all | 13 | 0.745 → 0.532 | 0.649 | 0.0433 → 0.1008 | 0.225 → 0.358 | 0.0955 → 0.1912 |

clean, same scenes (fixed → adaptive): miss_rate 0.417 → 0.301, fpr 0.1178 → 0.2193, iou 0.428 → 0.418

### train partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 13 | 0.410 → 0.249 | – | 0.1521 → 0.2774 | 0.402 → 0.406 | 0.2598 → 0.3940 |
| **all unseen** | 3 | all | 13 | 0.376 → 0.204 | – | 0.1672 → 0.3102 | 0.413 → 0.408 | 0.2797 → 0.4297 |
| **all unseen** | 5 | all | 13 | 0.398 → 0.181 | – | 0.1773 → 0.3310 | 0.390 → 0.407 | 0.2818 → 0.4512 |
| haze (unseen) | 1 | all | 13 | 0.410 → 0.249 | – | 0.1521 → 0.2774 | 0.402 → 0.406 | 0.2598 → 0.3940 |
| haze (unseen) | 3 | all | 13 | 0.376 → 0.204 | – | 0.1672 → 0.3102 | 0.413 → 0.408 | 0.2797 → 0.4297 |
| haze (unseen) | 5 | all | 13 | 0.398 → 0.181 | – | 0.1773 → 0.3310 | 0.390 → 0.407 | 0.2818 → 0.4512 |

clean, same scenes (fixed → adaptive): miss_rate 0.417 → 0.301, fpr 0.1178 → 0.2193, iou 0.428 → 0.418

### heldout partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 28 | 0.325 → 0.143 | 4.791 | 0.1506 → 0.3016 | 0.462 → 0.445 | 0.2794 → 0.4381 |
| **all seen** | 3 | all | 28 | 0.460 → 0.267 | 1.116 | 0.1135 → 0.2406 | 0.401 → 0.422 | 0.2183 → 0.3616 |
| **all seen** | 5 | all | 28 | 0.712 → 0.572 | 0.330 | 0.0650 → 0.1441 | 0.240 → 0.297 | 0.1198 → 0.2139 |
| motion_blur | 1 | all | 7 | 0.269 → 0.105 | – | 0.1581 → 0.3274 | 0.492 → 0.446 | 0.2986 → 0.4667 |
| motion_blur | 3 | all | 7 | 0.565 → 0.403 | 0.583 | 0.0821 → 0.1903 | 0.348 → 0.377 | 0.1688 → 0.2902 |
| motion_blur | 5 | all | 7 | 0.785 → 0.671 | 0.229 | 0.0413 → 0.1019 | 0.191 → 0.251 | 0.0840 → 0.1577 |
| defocus_blur | 1 | all | 7 | 0.303 → 0.122 | 11.226 | 0.1646 → 0.3283 | 0.463 → 0.437 | 0.2954 → 0.4632 |
| defocus_blur | 3 | all | 7 | 0.360 → 0.135 | 3.054 | 0.1507 → 0.3245 | 0.437 → 0.433 | 0.2707 → 0.4572 |
| defocus_blur | 5 | all | 7 | 0.596 → 0.372 | 0.723 | 0.0889 → 0.2177 | 0.317 → 0.376 | 0.1661 → 0.3183 |
| low_light | 1 | all | 7 | 0.370 → 0.175 | 2.336 | 0.1473 → 0.2920 | 0.433 → 0.435 | 0.2657 → 0.4229 |
| low_light | 3 | all | 7 | 0.511 → 0.318 | 0.859 | 0.0973 → 0.2064 | 0.376 → 0.417 | 0.1934 → 0.3231 |
| low_light | 5 | all | 7 | 0.766 → 0.670 | 0.201 | 0.0546 → 0.1057 | 0.200 → 0.249 | 0.0986 → 0.1607 |
| jpeg | 1 | all | 7 | 0.356 → 0.169 | 2.698 | 0.1325 → 0.2590 | 0.458 → 0.463 | 0.2580 → 0.3994 |
| jpeg | 3 | all | 7 | 0.402 → 0.210 | 1.660 | 0.1238 → 0.2411 | 0.433 → 0.453 | 0.2402 → 0.3757 |
| jpeg | 5 | all | 7 | 0.700 → 0.574 | 0.306 | 0.0752 → 0.1512 | 0.244 → 0.291 | 0.1304 → 0.2187 |

clean, same scenes (fixed → adaptive): miss_rate 0.287 → 0.115, fpr 0.1705 → 0.3252, iou 0.468 → 0.442

### heldout partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 7 | 0.269 → 0.089 | – | 0.2382 → 0.4302 | 0.422 → 0.392 | 0.3593 → 0.5482 |
| **all unseen** | 3 | all | 7 | 0.281 → 0.112 | – | 0.2783 → 0.4609 | 0.388 → 0.367 | 0.3865 → 0.5658 |
| **all unseen** | 5 | all | 7 | 0.242 → 0.096 | – | 0.3200 → 0.5105 | 0.382 → 0.352 | 0.4276 → 0.6071 |
| haze (unseen) | 1 | all | 7 | 0.269 → 0.089 | – | 0.2382 → 0.4302 | 0.422 → 0.392 | 0.3593 → 0.5482 |
| haze (unseen) | 3 | all | 7 | 0.281 → 0.112 | – | 0.2783 → 0.4609 | 0.388 → 0.367 | 0.3865 → 0.5658 |
| haze (unseen) | 5 | all | 7 | 0.242 → 0.096 | – | 0.3200 → 0.5105 | 0.382 → 0.352 | 0.4276 → 0.6071 |

clean, same scenes (fixed → adaptive): miss_rate 0.287 → 0.115, fpr 0.1705 → 0.3252, iou 0.468 → 0.442

### static scenes (no GT motion)

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 12 | 1.000 → 0.750 | 0.250 | 0.0455 → 0.1632 | 0.000 → 0.000 | 0.0455 → 0.1632 |
| **all seen** | 3 | all | 12 | 1.000 → 0.750 | 0.250 | 0.0135 → 0.0581 | 0.000 → 0.000 | 0.0135 → 0.0581 |
| **all seen** | 5 | all | 12 | 1.000 → 1.000 | 0.000 | 0.0087 → 0.0313 | 0.000 → 0.000 | 0.0087 → 0.0313 |
| motion_blur | 1 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0335 → 0.1407 | 0.000 → 0.000 | 0.0335 → 0.1407 |
| motion_blur | 3 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0019 → 0.0109 | 0.000 → 0.000 | 0.0019 → 0.0109 |
| motion_blur | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0042 → 0.0206 | 0.000 → 0.000 | 0.0042 → 0.0206 |
| defocus_blur | 1 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0790 → 0.2249 | 0.000 → 0.000 | 0.0790 → 0.2249 |
| defocus_blur | 3 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0070 → 0.0409 | 0.000 → 0.000 | 0.0070 → 0.0409 |
| defocus_blur | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0019 → 0.0114 | 0.000 → 0.000 | 0.0019 → 0.0114 |
| low_light | 1 | all | 3 | 1.000 → 0.000 | 1.000 | 0.0268 → 0.1317 | 0.000 → 0.000 | 0.0268 → 0.1317 |
| low_light | 3 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0138 → 0.0725 | 0.000 → 0.000 | 0.0138 → 0.0725 |
| low_light | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0109 → 0.0437 | 0.000 → 0.000 | 0.0109 → 0.0437 |
| jpeg | 1 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0429 → 0.1556 | 0.000 → 0.000 | 0.0429 → 0.1556 |
| jpeg | 3 | all | 3 | 1.000 → 0.000 | 1.000 | 0.0314 → 0.1080 | 0.000 → 0.000 | 0.0314 → 0.1080 |
| jpeg | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0178 → 0.0494 | 0.000 → 0.000 | 0.0178 → 0.0494 |

clean, same scenes (fixed → adaptive): miss_rate 0.000 → 0.000, fpr 0.0971 → 0.2459, iou 0.000 → 0.000

### static scenes (no GT motion) - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 3 | 1.000 → 0.000 | 1.000 | 0.0639 → 0.2076 | 0.000 → 0.000 | 0.0639 → 0.2076 |
| **all unseen** | 3 | all | 3 | 1.000 → 0.000 | 1.000 | 0.0715 → 0.2450 | 0.000 → 0.000 | 0.0715 → 0.2450 |
| **all unseen** | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0815 → 0.2996 | 0.000 → 0.000 | 0.0815 → 0.2996 |
| haze (unseen) | 1 | all | 3 | 1.000 → 0.000 | 1.000 | 0.0639 → 0.2076 | 0.000 → 0.000 | 0.0639 → 0.2076 |
| haze (unseen) | 3 | all | 3 | 1.000 → 0.000 | 1.000 | 0.0715 → 0.2450 | 0.000 → 0.000 | 0.0715 → 0.2450 |
| haze (unseen) | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0815 → 0.2996 | 0.000 → 0.000 | 0.0815 → 0.2996 |

clean, same scenes (fixed → adaptive): miss_rate 0.000 → 0.000, fpr 0.0971 → 0.2459, iou 0.000 → 0.000

## Fixed vs adaptive threshold: vggt4d (`fused_lr_deg`, t0 0.7176)

Cells: degraded value at the fixed → adaptive threshold (same scenes). recovered = share of the degradation-caused misses (degraded − clean miss, fixed) recovered by the adaptive threshold. **all seen** / **all unseen** = pooled over every whole-sequence condition of that severity.

### train partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 52 | 0.380 → 0.216 | 8.202 | 0.0886 → 0.2457 | 0.488 → 0.448 | 0.2194 → 0.3783 |
| **all seen** | 3 | all | 52 | 0.486 → 0.275 | 1.679 | 0.0731 → 0.2196 | 0.420 → 0.434 | 0.1818 → 0.3440 |
| **all seen** | 5 | all | 52 | 0.762 → 0.498 | 0.656 | 0.0408 → 0.1513 | 0.212 → 0.343 | 0.0894 → 0.2376 |
| motion_blur | 1 | all | 13 | 0.385 → 0.213 | 6.823 | 0.0754 → 0.2184 | 0.499 → 0.472 | 0.2081 → 0.3584 |
| motion_blur | 3 | all | 13 | 0.534 → 0.280 | 1.462 | 0.0781 → 0.2248 | 0.376 → 0.427 | 0.1736 → 0.3468 |
| motion_blur | 5 | all | 13 | 0.860 → 0.506 | 0.708 | 0.0437 → 0.1835 | 0.123 → 0.316 | 0.0674 → 0.2599 |
| defocus_blur | 1 | all | 13 | 0.354 → 0.197 | – | 0.0899 → 0.2441 | 0.507 → 0.459 | 0.2270 → 0.3816 |
| defocus_blur | 3 | all | 13 | 0.428 → 0.222 | 3.021 | 0.0768 → 0.2276 | 0.463 → 0.459 | 0.1986 → 0.3631 |
| defocus_blur | 5 | all | 13 | 0.631 → 0.331 | 1.108 | 0.0672 → 0.2011 | 0.306 → 0.414 | 0.1414 → 0.3164 |
| low_light | 1 | all | 13 | 0.384 → 0.229 | 6.600 | 0.1217 → 0.3039 | 0.449 → 0.400 | 0.2435 → 0.4190 |
| low_light | 3 | all | 13 | 0.513 → 0.314 | 1.298 | 0.0829 → 0.2422 | 0.389 → 0.394 | 0.1824 → 0.3513 |
| low_light | 5 | all | 13 | 0.788 → 0.593 | 0.457 | 0.0291 → 0.1322 | 0.194 → 0.290 | 0.0740 → 0.1999 |
| jpeg | 1 | all | 13 | 0.398 → 0.224 | 4.582 | 0.0674 → 0.2163 | 0.499 → 0.467 | 0.1990 → 0.3541 |
| jpeg | 3 | all | 13 | 0.467 → 0.283 | 1.718 | 0.0547 → 0.1838 | 0.456 → 0.459 | 0.1724 → 0.3150 |
| jpeg | 5 | all | 13 | 0.768 → 0.563 | 0.502 | 0.0232 → 0.0882 | 0.217 → 0.344 | 0.0747 → 0.1741 |

clean, same scenes (fixed → adaptive): miss_rate 0.360 → 0.193, fpr 0.0801 → 0.2372, iou 0.514 → 0.467

### train partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 13 | 0.305 → 0.134 | – | 0.1760 → 0.4010 | 0.452 → 0.389 | 0.3037 → 0.5156 |
| **all unseen** | 3 | all | 13 | 0.250 → 0.058 | – | 0.2318 → 0.4684 | 0.438 → 0.387 | 0.3593 → 0.5851 |
| **all unseen** | 5 | all | 13 | 0.232 → 0.049 | – | 0.2564 → 0.5602 | 0.430 → 0.350 | 0.3823 → 0.6563 |
| haze (unseen) | 1 | all | 13 | 0.305 → 0.134 | – | 0.1760 → 0.4010 | 0.452 → 0.389 | 0.3037 → 0.5156 |
| haze (unseen) | 3 | all | 13 | 0.250 → 0.058 | – | 0.2318 → 0.4684 | 0.438 → 0.387 | 0.3593 → 0.5851 |
| haze (unseen) | 5 | all | 13 | 0.232 → 0.049 | – | 0.2564 → 0.5602 | 0.430 → 0.350 | 0.3823 → 0.6563 |

clean, same scenes (fixed → adaptive): miss_rate 0.360 → 0.193, fpr 0.0801 → 0.2372, iou 0.514 → 0.467

### heldout partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 28 | 0.390 → 0.169 | 17.304 | 0.1183 → 0.2895 | 0.448 → 0.440 | 0.2391 → 0.4224 |
| **all seen** | 3 | all | 28 | 0.526 → 0.313 | 1.429 | 0.0857 → 0.2286 | 0.375 → 0.404 | 0.1811 → 0.3411 |
| **all seen** | 5 | all | 28 | 0.745 → 0.578 | 0.453 | 0.0464 → 0.1491 | 0.223 → 0.289 | 0.0976 → 0.2160 |
| motion_blur | 1 | all | 7 | 0.315 → 0.107 | – | 0.1521 → 0.3442 | 0.467 → 0.434 | 0.2829 → 0.4790 |
| motion_blur | 3 | all | 7 | 0.596 → 0.436 | 0.731 | 0.0575 → 0.1617 | 0.344 → 0.377 | 0.1427 → 0.2605 |
| motion_blur | 5 | all | 7 | 0.812 → 0.604 | 0.478 | 0.0265 → 0.1557 | 0.174 → 0.268 | 0.0662 → 0.2148 |
| defocus_blur | 1 | all | 7 | 0.406 → 0.185 | 7.491 | 0.1161 → 0.2844 | 0.437 → 0.435 | 0.2333 → 0.4146 |
| defocus_blur | 3 | all | 7 | 0.387 → 0.164 | 20.968 | 0.1438 → 0.3560 | 0.425 → 0.399 | 0.2589 → 0.4738 |
| defocus_blur | 5 | all | 7 | 0.583 → 0.411 | 0.834 | 0.0831 → 0.2317 | 0.332 → 0.344 | 0.1650 → 0.3194 |
| low_light | 1 | all | 7 | 0.411 → 0.193 | 6.377 | 0.1212 → 0.3069 | 0.429 → 0.415 | 0.2360 → 0.4298 |
| low_light | 3 | all | 7 | 0.575 → 0.374 | 1.016 | 0.0801 → 0.2072 | 0.341 → 0.383 | 0.1647 → 0.3101 |
| low_light | 5 | all | 7 | 0.798 → 0.652 | 0.348 | 0.0376 → 0.1015 | 0.181 → 0.266 | 0.0779 → 0.1621 |
| jpeg | 1 | all | 7 | 0.426 → 0.191 | 4.755 | 0.0839 → 0.2226 | 0.456 → 0.480 | 0.2041 → 0.3664 |
| jpeg | 3 | all | 7 | 0.545 → 0.278 | 1.587 | 0.0613 → 0.1894 | 0.383 → 0.456 | 0.1580 → 0.3200 |
| jpeg | 5 | all | 7 | 0.787 → 0.647 | 0.341 | 0.0383 → 0.1074 | 0.191 → 0.266 | 0.0812 → 0.1678 |

clean, same scenes (fixed → adaptive): miss_rate 0.377 → 0.153, fpr 0.1078 → 0.2763, iou 0.468 → 0.458

### heldout partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 7 | 0.307 → 0.096 | – | 0.1920 → 0.4275 | 0.436 → 0.391 | 0.3151 → 0.5445 |
| **all unseen** | 3 | all | 7 | 0.292 → 0.097 | – | 0.2277 → 0.4668 | 0.416 → 0.371 | 0.3454 → 0.5738 |
| **all unseen** | 5 | all | 7 | 0.265 → 0.095 | – | 0.2625 → 0.5274 | 0.407 → 0.345 | 0.3784 → 0.6202 |
| haze (unseen) | 1 | all | 7 | 0.307 → 0.096 | – | 0.1920 → 0.4275 | 0.436 → 0.391 | 0.3151 → 0.5445 |
| haze (unseen) | 3 | all | 7 | 0.292 → 0.097 | – | 0.2277 → 0.4668 | 0.416 → 0.371 | 0.3454 → 0.5738 |
| haze (unseen) | 5 | all | 7 | 0.265 → 0.095 | – | 0.2625 → 0.5274 | 0.407 → 0.345 | 0.3784 → 0.6202 |

clean, same scenes (fixed → adaptive): miss_rate 0.377 → 0.153, fpr 0.1078 → 0.2763, iou 0.468 → 0.458

### static scenes (no GT motion)

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 12 | 0.750 → 0.750 | 0.000 | 0.0451 → 0.1706 | 0.000 → 0.000 | 0.0451 → 0.1706 |
| **all seen** | 3 | all | 12 | 0.750 → 0.750 | 0.000 | 0.0114 → 0.0530 | 0.000 → 0.000 | 0.0114 → 0.0530 |
| **all seen** | 5 | all | 12 | 1.000 → 1.000 | 0.000 | 0.0058 → 0.0303 | 0.000 → 0.000 | 0.0058 → 0.0303 |
| motion_blur | 1 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0460 → 0.1639 | 0.000 → 0.000 | 0.0460 → 0.1639 |
| motion_blur | 3 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0007 → 0.0099 | 0.000 → 0.000 | 0.0007 → 0.0099 |
| motion_blur | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0036 → 0.0358 | 0.000 → 0.000 | 0.0036 → 0.0358 |
| defocus_blur | 1 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0441 → 0.1881 | 0.000 → 0.000 | 0.0441 → 0.1881 |
| defocus_blur | 3 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0084 → 0.0491 | 0.000 → 0.000 | 0.0084 → 0.0491 |
| defocus_blur | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0006 → 0.0074 | 0.000 → 0.000 | 0.0006 → 0.0074 |
| low_light | 1 | all | 3 | 0.000 → 0.000 | – | 0.0599 → 0.1940 | 0.000 → 0.000 | 0.0599 → 0.1940 |
| low_light | 3 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0143 → 0.0753 | 0.000 → 0.000 | 0.0143 → 0.0753 |
| low_light | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0154 → 0.0577 | 0.000 → 0.000 | 0.0154 → 0.0577 |
| jpeg | 1 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0304 → 0.1365 | 0.000 → 0.000 | 0.0304 → 0.1365 |
| jpeg | 3 | all | 3 | 0.000 → 0.000 | – | 0.0222 → 0.0779 | 0.000 → 0.000 | 0.0222 → 0.0779 |
| jpeg | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.0036 → 0.0204 | 0.000 → 0.000 | 0.0036 → 0.0204 |

clean, same scenes (fixed → adaptive): miss_rate 0.000 → 0.000, fpr 0.0971 → 0.2401, iou 0.000 → 0.000

### static scenes (no GT motion) - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 3 | 0.000 → 0.000 | – | 0.1295 → 0.2935 | 0.000 → 0.000 | 0.1295 → 0.2935 |
| **all unseen** | 3 | all | 3 | 0.000 → 0.000 | – | 0.0700 → 0.2872 | 0.000 → 0.000 | 0.0700 → 0.2872 |
| **all unseen** | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.1559 → 0.5389 | 0.000 → 0.000 | 0.1559 → 0.5389 |
| haze (unseen) | 1 | all | 3 | 0.000 → 0.000 | – | 0.1295 → 0.2935 | 0.000 → 0.000 | 0.1295 → 0.2935 |
| haze (unseen) | 3 | all | 3 | 0.000 → 0.000 | – | 0.0700 → 0.2872 | 0.000 → 0.000 | 0.0700 → 0.2872 |
| haze (unseen) | 5 | all | 3 | 1.000 → 1.000 | 0.000 | 0.1559 → 0.5389 | 0.000 → 0.000 | 0.1559 → 0.5389 |

clean, same scenes (fixed → adaptive): miss_rate 0.000 → 0.000, fpr 0.0971 → 0.2401, iou 0.000 → 0.000

## Fixed vs adaptive threshold: easi3r (`easi3r_global`, t0 0.0598)

Cells: degraded value at the fixed → adaptive threshold (same scenes). recovered = share of the degradation-caused misses (degraded − clean miss, fixed) recovered by the adaptive threshold. **all seen** / **all unseen** = pooled over every whole-sequence condition of that severity.

### train partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 52 | 0.601 → 0.582 | – | 0.1919 → 0.2075 | 0.252 → 0.256 | 0.2430 → 0.2594 |
| **all seen** | 3 | all | 52 | 0.581 → 0.560 | – | 0.1665 → 0.1819 | 0.277 → 0.283 | 0.2286 → 0.2455 |
| **all seen** | 5 | all | 52 | 0.534 → 0.507 | – | 0.1592 → 0.1750 | 0.313 → 0.321 | 0.2347 → 0.2533 |
| motion_blur | 1 | all | 13 | 0.567 → 0.548 | – | 0.1544 → 0.1689 | 0.294 → 0.298 | 0.2230 → 0.2386 |
| motion_blur | 3 | all | 13 | 0.598 → 0.573 | – | 0.0758 → 0.0891 | 0.327 → 0.335 | 0.1562 → 0.1721 |
| motion_blur | 5 | all | 13 | 0.596 → 0.559 | – | 0.0687 → 0.0826 | 0.334 → 0.352 | 0.1513 → 0.1708 |
| defocus_blur | 1 | all | 13 | 0.575 → 0.555 | – | 0.2159 → 0.2333 | 0.256 → 0.259 | 0.2675 → 0.2854 |
| defocus_blur | 3 | all | 13 | 0.573 → 0.551 | – | 0.1600 → 0.1777 | 0.287 → 0.291 | 0.2258 → 0.2446 |
| defocus_blur | 5 | all | 13 | 0.584 → 0.555 | – | 0.1653 → 0.1837 | 0.276 → 0.285 | 0.2269 → 0.2479 |
| low_light | 1 | all | 13 | 0.617 → 0.598 | – | 0.2161 → 0.2312 | 0.230 → 0.235 | 0.2571 → 0.2732 |
| low_light | 3 | all | 13 | 0.517 → 0.494 | – | 0.2562 → 0.2719 | 0.271 → 0.276 | 0.3121 → 0.3295 |
| low_light | 5 | all | 13 | 0.534 → 0.511 | – | 0.1702 → 0.1853 | 0.307 → 0.312 | 0.2431 → 0.2602 |
| jpeg | 1 | all | 13 | 0.643 → 0.625 | – | 0.1813 → 0.1966 | 0.229 → 0.234 | 0.2245 → 0.2405 |
| jpeg | 3 | all | 13 | 0.637 → 0.621 | – | 0.1740 → 0.1889 | 0.237 → 0.240 | 0.2204 → 0.2358 |
| jpeg | 5 | all | 13 | 0.422 → 0.403 | – | 0.2326 → 0.2485 | 0.337 → 0.339 | 0.3175 → 0.3344 |

clean, same scenes (fixed → adaptive): miss_rate 0.643 → 0.624, fpr 0.1986 → 0.2140, iou 0.222 → 0.227

### train partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 13 | 0.632 → 0.612 | – | 0.1870 → 0.2039 | 0.234 → 0.239 | 0.2316 → 0.2492 |
| **all unseen** | 3 | all | 13 | 0.633 → 0.612 | – | 0.1730 → 0.1891 | 0.240 → 0.246 | 0.2208 → 0.2381 |
| **all unseen** | 5 | all | 13 | 0.656 → 0.635 | 1.662 | 0.2164 → 0.2361 | 0.207 → 0.212 | 0.2479 → 0.2678 |
| haze (unseen) | 1 | all | 13 | 0.632 → 0.612 | – | 0.1870 → 0.2039 | 0.234 → 0.239 | 0.2316 → 0.2492 |
| haze (unseen) | 3 | all | 13 | 0.633 → 0.612 | – | 0.1730 → 0.1891 | 0.240 → 0.246 | 0.2208 → 0.2381 |
| haze (unseen) | 5 | all | 13 | 0.656 → 0.635 | 1.662 | 0.2164 → 0.2361 | 0.207 → 0.212 | 0.2479 → 0.2678 |

clean, same scenes (fixed → adaptive): miss_rate 0.643 → 0.624, fpr 0.1986 → 0.2140, iou 0.222 → 0.227

### heldout partition, moving scenes

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 28 | 0.407 → 0.386 | 13.790 | 0.2933 → 0.3105 | 0.312 → 0.314 | 0.3668 → 0.3849 |
| **all seen** | 3 | all | 28 | 0.445 → 0.422 | 0.585 | 0.2676 → 0.2870 | 0.305 → 0.307 | 0.3382 → 0.3585 |
| **all seen** | 5 | all | 28 | 0.457 → 0.434 | 0.458 | 0.3149 → 0.3345 | 0.276 → 0.279 | 0.3708 → 0.3913 |
| motion_blur | 1 | all | 7 | 0.407 → 0.388 | 13.993 | 0.2704 → 0.2880 | 0.324 → 0.325 | 0.3496 → 0.3676 |
| motion_blur | 3 | all | 7 | 0.479 → 0.455 | 0.329 | 0.2169 → 0.2373 | 0.313 → 0.315 | 0.2916 → 0.3129 |
| motion_blur | 5 | all | 7 | 0.542 → 0.514 | 0.211 | 0.2109 → 0.2311 | 0.278 → 0.284 | 0.2714 → 0.2938 |
| defocus_blur | 1 | all | 7 | 0.405 → 0.384 | – | 0.3011 → 0.3189 | 0.309 → 0.311 | 0.3732 → 0.3918 |
| defocus_blur | 3 | all | 7 | 0.456 → 0.434 | 0.443 | 0.2704 → 0.2935 | 0.297 → 0.298 | 0.3375 → 0.3604 |
| defocus_blur | 5 | all | 7 | 0.489 → 0.462 | 0.319 | 0.2876 → 0.3096 | 0.271 → 0.275 | 0.3425 → 0.3656 |
| low_light | 1 | all | 7 | 0.398 → 0.377 | – | 0.3058 → 0.3223 | 0.310 → 0.313 | 0.3785 → 0.3962 |
| low_light | 3 | all | 7 | 0.413 → 0.392 | 3.001 | 0.2824 → 0.3003 | 0.314 → 0.316 | 0.3573 → 0.3759 |
| low_light | 5 | all | 7 | 0.399 → 0.381 | – | 0.3910 → 0.4085 | 0.273 → 0.274 | 0.4425 → 0.4602 |
| jpeg | 1 | all | 7 | 0.419 → 0.396 | 1.747 | 0.2957 → 0.3126 | 0.305 → 0.308 | 0.3658 → 0.3842 |
| jpeg | 3 | all | 7 | 0.430 → 0.407 | 0.953 | 0.3006 → 0.3170 | 0.296 → 0.300 | 0.3666 → 0.3848 |
| jpeg | 5 | all | 7 | 0.400 → 0.378 | – | 0.3702 → 0.3886 | 0.281 → 0.283 | 0.4266 → 0.4458 |

clean, same scenes (fixed → adaptive): miss_rate 0.406 → 0.385, fpr 0.2997 → 0.3156, iou 0.309 → 0.312

### heldout partition, moving scenes - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 7 | 0.410 → 0.386 | 5.815 | 0.3031 → 0.3206 | 0.306 → 0.309 | 0.3736 → 0.3926 |
| **all unseen** | 3 | all | 7 | 0.445 → 0.421 | 0.608 | 0.3037 → 0.3210 | 0.287 → 0.291 | 0.3653 → 0.3843 |
| **all unseen** | 5 | all | 7 | 0.444 → 0.421 | 0.602 | 0.3351 → 0.3531 | 0.274 → 0.278 | 0.3893 → 0.4086 |
| haze (unseen) | 1 | all | 7 | 0.410 → 0.386 | 5.815 | 0.3031 → 0.3206 | 0.306 → 0.309 | 0.3736 → 0.3926 |
| haze (unseen) | 3 | all | 7 | 0.445 → 0.421 | 0.608 | 0.3037 → 0.3210 | 0.287 → 0.291 | 0.3653 → 0.3843 |
| haze (unseen) | 5 | all | 7 | 0.444 → 0.421 | 0.602 | 0.3351 → 0.3531 | 0.274 → 0.278 | 0.3893 → 0.4086 |

clean, same scenes (fixed → adaptive): miss_rate 0.406 → 0.385, fpr 0.2997 → 0.3156, iou 0.309 → 0.312

### static scenes (no GT motion)

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all seen** | 1 | all | 12 | 1.000 → 1.000 | – | 0.1006 → 0.1109 | 0.000 → 0.000 | 0.1006 → 0.1109 |
| **all seen** | 3 | all | 12 | 1.000 → 1.000 | – | 0.0813 → 0.0915 | 0.000 → 0.000 | 0.0813 → 0.0915 |
| **all seen** | 5 | all | 12 | 1.000 → 1.000 | – | 0.0852 → 0.0959 | 0.000 → 0.000 | 0.0852 → 0.0959 |
| motion_blur | 1 | all | 3 | 1.000 → 1.000 | – | 0.1107 → 0.1231 | 0.000 → 0.000 | 0.1107 → 0.1231 |
| motion_blur | 3 | all | 3 | 1.000 → 1.000 | – | 0.0700 → 0.0810 | 0.000 → 0.000 | 0.0700 → 0.0810 |
| motion_blur | 5 | all | 3 | 1.000 → 1.000 | – | 0.0548 → 0.0664 | 0.000 → 0.000 | 0.0548 → 0.0664 |
| defocus_blur | 1 | all | 3 | 1.000 → 1.000 | – | 0.1145 → 0.1287 | 0.000 → 0.000 | 0.1145 → 0.1287 |
| defocus_blur | 3 | all | 3 | 1.000 → 1.000 | – | 0.0583 → 0.0694 | 0.000 → 0.000 | 0.0583 → 0.0694 |
| defocus_blur | 5 | all | 3 | 1.000 → 1.000 | – | 0.0528 → 0.0635 | 0.000 → 0.000 | 0.0528 → 0.0635 |
| low_light | 1 | all | 3 | 1.000 → 1.000 | – | 0.0968 → 0.1041 | 0.000 → 0.000 | 0.0968 → 0.1041 |
| low_light | 3 | all | 3 | 1.000 → 1.000 | – | 0.1154 → 0.1265 | 0.000 → 0.000 | 0.1154 → 0.1265 |
| low_light | 5 | all | 3 | 1.000 → 1.000 | – | 0.0418 → 0.0504 | 0.000 → 0.000 | 0.0418 → 0.0504 |
| jpeg | 1 | all | 3 | 1.000 → 1.000 | – | 0.0802 → 0.0878 | 0.000 → 0.000 | 0.0802 → 0.0878 |
| jpeg | 3 | all | 3 | 1.000 → 1.000 | – | 0.0815 → 0.0893 | 0.000 → 0.000 | 0.0815 → 0.0893 |
| jpeg | 5 | all | 3 | 1.000 → 1.000 | – | 0.1915 → 0.2032 | 0.000 → 0.000 | 0.1915 → 0.2032 |

clean, same scenes (fixed → adaptive): miss_rate 1.000 → 1.000, fpr 0.0985 → 0.1064, iou 0.000 → 0.000

### static scenes (no GT motion) - unseen type

| type | severity | mode | n | miss fixed → adaptive | recovered | fpr fixed → adaptive | iou fixed → adaptive | flagged fixed → adaptive |
|---|---|---|---|---|---|---|---|---|
| **all unseen** | 1 | all | 3 | 1.000 → 1.000 | – | 0.1063 → 0.1164 | 0.000 → 0.000 | 0.1063 → 0.1164 |
| **all unseen** | 3 | all | 3 | 1.000 → 1.000 | – | 0.1278 → 0.1423 | 0.000 → 0.000 | 0.1278 → 0.1423 |
| **all unseen** | 5 | all | 3 | 1.000 → 1.000 | – | 0.1606 → 0.1808 | 0.000 → 0.000 | 0.1606 → 0.1808 |
| haze (unseen) | 1 | all | 3 | 1.000 → 1.000 | – | 0.1063 → 0.1164 | 0.000 → 0.000 | 0.1063 → 0.1164 |
| haze (unseen) | 3 | all | 3 | 1.000 → 1.000 | – | 0.1278 → 0.1423 | 0.000 → 0.000 | 0.1278 → 0.1423 |
| haze (unseen) | 5 | all | 3 | 1.000 → 1.000 | – | 0.1606 → 0.1808 | 0.000 → 0.000 | 0.1606 → 0.1808 |

clean, same scenes (fixed → adaptive): miss_rate 1.000 → 1.000, fpr 0.0985 → 0.1064, iou 0.000 → 0.000
