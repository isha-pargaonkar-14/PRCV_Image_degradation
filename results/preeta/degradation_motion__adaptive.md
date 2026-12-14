# Degradation and motion (Week 3)

How each degraded condition changes motion detection (masks) and reconstruction (pose / depth) on the dynamic scenes, against the clean results of the same model on the same scenes. Two directions: **motion missed** (miss rate on GT-moving pixels up, IoU / AP down) and **degradation mistaken for motion** (FPR on GT-static pixels up; the static Sintel scenes are the cleanest test). Thresholds and score scales are the clean ones, never re-tuned. Train and heldout partitions are reported separately; `haze` is the unseen degradation type.

Conditions: `dynamic__motion_blur_1`, `dynamic__motion_blur_3`, `dynamic__motion_blur_5`, `dynamic__defocus_blur_1`, `dynamic__defocus_blur_3`, `dynamic__defocus_blur_5`, `dynamic__low_light_1`, `dynamic__low_light_3`, `dynamic__low_light_5`, `dynamic__haze_1`, `dynamic__haze_3`, `dynamic__haze_5`, `dynamic__jpeg_1`, `dynamic__jpeg_3`, `dynamic__jpeg_5`

## Headlines

- **easi3r**, motion missed (train, moving scenes): largest change miss_rate 0.643 -> 0.656 (+0.012) at `dynamic__haze_5`
- **easi3r**, motion missed (heldout, moving scenes): largest change miss_rate 0.406 -> 0.542 (+0.137) at `dynamic__motion_blur_5`
- **easi3r**, degradation mistaken for motion (train, moving scenes): largest change fpr 0.199 -> 0.256 (+0.058) at `dynamic__low_light_3`
- **easi3r**, degradation mistaken for motion (static scenes): largest change fpr 0.099 -> 0.191 (+0.093) at `dynamic__jpeg_5`
- **vggt4d**, motion missed (train, moving scenes): largest change miss_rate 0.338 -> 0.928 (+0.590) at `dynamic__motion_blur_5`
- **vggt4d**, motion missed (heldout, moving scenes): largest change miss_rate 0.478 -> 0.863 (+0.384) at `dynamic__motion_blur_5`
- **vggt4d**, degradation mistaken for motion (train, moving scenes): largest change fpr 0.166 -> 0.191 (+0.025) at `dynamic__haze_3`
- **vggt4d**, degradation mistaken for motion (static scenes): largest change fpr 0.098 -> 0.124 (+0.025) at `dynamic__haze_1`
- **vggt** sintel train, ate_rel: largest change 0.0618 -> 0.1521 (+0.0902) at `dynamic__motion_blur_5`
- **vggt** sintel train, depth_AbsRel: largest change 0.2254 -> 0.5371 (+0.3117) at `dynamic__motion_blur_5`
- **vggt** tum train, ate_rel: largest change 0.0193 -> 0.0567 (+0.0374) at `dynamic__motion_blur_5`
- **vggt** tum train, depth_AbsRel: largest change 0.1028 -> 0.1857 (+0.0829) at `dynamic__motion_blur_5`
- **vggt4d** sintel train, ate_rel: largest change 0.0635 -> 0.1583 (+0.0948) at `dynamic__motion_blur_5`
- **vggt4d** sintel train, depth_AbsRel: largest change 0.2254 -> 0.5371 (+0.3117) at `dynamic__motion_blur_5`
- **vggt4d** tum train, ate_rel: largest change 0.0192 -> 0.0552 (+0.0359) at `dynamic__motion_blur_5`
- **vggt4d** tum train, depth_AbsRel: largest change 0.1028 -> 0.1857 (+0.0829) at `dynamic__motion_blur_5`
- **easi3r** adaptive threshold (train, seen types, severity 1): miss 0.601 → 0.582 (clean 0.643), fpr 0.1919 → 0.2075
- **easi3r** adaptive threshold (heldout, seen types, severity 5): miss 0.457 → 0.434 (clean 0.406), fpr 0.3149 → 0.3345
- **easi3r** adaptive threshold, static scenes: worst pooled fpr 0.1006 → 0.1109 at severity 1
- **vggt4d** adaptive threshold (train, seen types, severity 5): miss 0.804 → 0.691 (clean 0.338), fpr 0.0454 → 0.0789
- **vggt4d** adaptive threshold (heldout, seen types, severity 5): miss 0.781 → 0.723 (clean 0.478), fpr 0.0373 → 0.0670
- **vggt4d** adaptive threshold, static scenes: worst pooled fpr 0.0932 → 0.1709 at severity 1

## Motion masks: vggt4d (`vggt4d_global`, clean threshold 0.0453)

### train partition, moving scenes

Cells: degraded value (change vs clean, same scenes). Pooled over scenes; ap / auroc = scene means.

| type | severity | mode | n | miss_rate | iou | fpr | ap | auroc |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 13 | 0.369 (+0.031) | 0.442 (+0.003) | 0.139 (-0.027) | 0.606 (-0.000) | 0.849 (-0.006) |
| motion_blur | 3 | all | 13 | 0.700 (+0.362) | 0.254 (-0.185) | 0.060 (-0.106) | 0.570 (-0.037) | 0.800 (-0.055) |
| motion_blur | 5 | all | 13 | 0.928 (+0.590) | 0.067 (-0.372) | 0.024 (-0.142) | 0.376 (-0.230) | 0.616 (-0.240) |
| defocus_blur | 1 | all | 13 | 0.330 (-0.008) | 0.428 (-0.012) | 0.185 (+0.019) | 0.598 (-0.009) | 0.839 (-0.017) |
| defocus_blur | 3 | all | 13 | 0.434 (+0.096) | 0.416 (-0.023) | 0.118 (-0.048) | 0.606 (-0.000) | 0.832 (-0.024) |
| defocus_blur | 5 | all | 13 | 0.730 (+0.393) | 0.225 (-0.214) | 0.065 (-0.101) | 0.508 (-0.098) | 0.746 (-0.109) |
| low_light | 1 | all | 13 | 0.332 (-0.005) | 0.452 (+0.012) | 0.156 (-0.010) | 0.593 (-0.014) | 0.834 (-0.022) |
| low_light | 3 | all | 13 | 0.439 (+0.101) | 0.411 (-0.028) | 0.120 (-0.046) | 0.578 (-0.028) | 0.809 (-0.046) |
| low_light | 5 | all | 13 | 0.820 (+0.482) | 0.159 (-0.280) | 0.043 (-0.123) | 0.461 (-0.146) | 0.724 (-0.131) |
| haze (unseen) | 1 | all | 13 | 0.290 (-0.048) | 0.455 (+0.016) | 0.183 (+0.017) | 0.585 (-0.021) | 0.833 (-0.023) |
| haze (unseen) | 3 | all | 13 | 0.241 (-0.096) | 0.479 (+0.039) | 0.191 (+0.025) | 0.599 (-0.007) | 0.838 (-0.017) |
| haze (unseen) | 5 | all | 13 | 0.360 (+0.022) | 0.416 (-0.023) | 0.176 (+0.010) | 0.600 (-0.006) | 0.841 (-0.014) |
| jpeg | 1 | all | 13 | 0.334 (-0.004) | 0.460 (+0.021) | 0.146 (-0.020) | 0.609 (+0.002) | 0.851 (-0.004) |
| jpeg | 3 | all | 13 | 0.417 (+0.079) | 0.429 (-0.010) | 0.117 (-0.048) | 0.596 (-0.010) | 0.822 (-0.033) |
| jpeg | 5 | all | 13 | 0.737 (+0.400) | 0.227 (-0.212) | 0.051 (-0.115) | 0.505 (-0.102) | 0.743 (-0.112) |

clean, same scenes: miss_rate 0.338, iou 0.439, fpr 0.166, ap 0.606, auroc 0.855

### heldout partition, moving scenes

Cells: degraded value (change vs clean, same scenes). Pooled over scenes; ap / auroc = scene means.

| type | severity | mode | n | miss_rate | iou | fpr | ap | auroc |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 7 | 0.470 (-0.008) | 0.385 (+0.025) | 0.122 (-0.024) | 0.498 (+0.015) | 0.775 (+0.029) |
| motion_blur | 3 | all | 7 | 0.675 (+0.197) | 0.284 (-0.077) | 0.047 (-0.099) | 0.480 (-0.003) | 0.723 (-0.023) |
| motion_blur | 5 | all | 7 | 0.863 (+0.384) | 0.129 (-0.231) | 0.020 (-0.125) | 0.408 (-0.074) | 0.640 (-0.106) |
| defocus_blur | 1 | all | 7 | 0.438 (-0.040) | 0.397 (+0.036) | 0.136 (-0.010) | 0.496 (+0.013) | 0.765 (+0.019) |
| defocus_blur | 3 | all | 7 | 0.551 (+0.072) | 0.348 (-0.013) | 0.095 (-0.051) | 0.497 (+0.015) | 0.763 (+0.017) |
| defocus_blur | 5 | all | 7 | 0.695 (+0.217) | 0.261 (-0.099) | 0.055 (-0.091) | 0.422 (-0.061) | 0.688 (-0.058) |
| low_light | 1 | all | 7 | 0.525 (+0.046) | 0.351 (-0.009) | 0.115 (-0.030) | 0.487 (+0.005) | 0.767 (+0.021) |
| low_light | 3 | all | 7 | 0.654 (+0.175) | 0.282 (-0.079) | 0.075 (-0.071) | 0.471 (-0.011) | 0.768 (+0.022) |
| low_light | 5 | all | 7 | 0.794 (+0.315) | 0.187 (-0.174) | 0.034 (-0.112) | 0.365 (-0.118) | 0.625 (-0.121) |
| haze (unseen) | 1 | all | 7 | 0.496 (+0.018) | 0.329 (-0.031) | 0.173 (+0.027) | 0.451 (-0.031) | 0.695 (-0.051) |
| haze (unseen) | 3 | all | 7 | 0.465 (-0.013) | 0.327 (-0.033) | 0.207 (+0.061) | 0.460 (-0.022) | 0.702 (-0.044) |
| haze (unseen) | 5 | all | 7 | 0.406 (-0.072) | 0.336 (-0.024) | 0.249 (+0.104) | 0.485 (+0.003) | 0.722 (-0.023) |
| jpeg | 1 | all | 7 | 0.530 (+0.052) | 0.351 (-0.009) | 0.110 (-0.036) | 0.496 (+0.014) | 0.760 (+0.014) |
| jpeg | 3 | all | 7 | 0.585 (+0.107) | 0.327 (-0.033) | 0.088 (-0.058) | 0.498 (+0.016) | 0.780 (+0.034) |
| jpeg | 5 | all | 7 | 0.774 (+0.296) | 0.201 (-0.160) | 0.040 (-0.105) | 0.377 (-0.106) | 0.625 (-0.121) |

clean, same scenes: miss_rate 0.478, iou 0.360, fpr 0.146, ap 0.482, auroc 0.746

### Static scenes (no GT motion): degradation mistaken for motion

Scenes: mountain_1, sleeping_1, sleeping_2. fpr = GT-static pixels flagged; flagged = all valid pixels flagged. Per-scene columns: fpr degraded (change).

| type | severity | mode | pooled fpr | pooled flagged | mountain_1 fpr | sleeping_1 fpr | sleeping_2 fpr |
|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 0.0715 (-0.0270) | 0.0715 (-0.0270) | 0.0662 (-0.0161) | 0.1453 (-0.0660) | 0.0025 (+0.0016) |
| motion_blur | 3 | all | 0.0006 (-0.0979) | 0.0006 (-0.0979) | 0.0018 (-0.0806) | 0.0000 (-0.2113) | 0.0000 (-0.0009) |
| motion_blur | 5 | all | 0.0012 (-0.0972) | 0.0012 (-0.0972) | 0.0037 (-0.0787) | 0.0000 (-0.2113) | 0.0000 (-0.0009) |
| defocus_blur | 1 | all | 0.1131 (+0.0147) | 0.1131 (+0.0147) | 0.1363 (+0.0540) | 0.2012 (-0.0101) | 0.0018 (+0.0009) |
| defocus_blur | 3 | all | 0.0076 (-0.0908) | 0.0076 (-0.0908) | 0.0160 (-0.0664) | 0.0032 (-0.2081) | 0.0037 (+0.0028) |
| defocus_blur | 5 | all | 0.0031 (-0.0954) | 0.0031 (-0.0954) | 0.0092 (-0.0732) | 0.0001 (-0.2112) | 0.0000 (-0.0009) |
| low_light | 1 | all | 0.0917 (-0.0067) | 0.0917 (-0.0067) | 0.0627 (-0.0196) | 0.2104 (-0.0009) | 0.0010 (+0.0001) |
| low_light | 3 | all | 0.0678 (-0.0307) | 0.0678 (-0.0307) | 0.0765 (-0.0058) | 0.1250 (-0.0863) | 0.0016 (+0.0007) |
| low_light | 5 | all | 0.0265 (-0.0720) | 0.0265 (-0.0720) | 0.0713 (-0.0111) | 0.0054 (-0.2059) | 0.0035 (+0.0026) |
| haze (unseen) | 1 | all | 0.1237 (+0.0253) | 0.1237 (+0.0253) | 0.0991 (+0.0168) | 0.2628 (+0.0515) | 0.0083 (+0.0074) |
| haze (unseen) | 3 | all | 0.1209 (+0.0224) | 0.1209 (+0.0224) | 0.1062 (+0.0239) | 0.2492 (+0.0379) | 0.0064 (+0.0055) |
| haze (unseen) | 5 | all | 0.0509 (-0.0476) | 0.0509 (-0.0476) | 0.1288 (+0.0465) | 0.0244 (-0.1869) | 0.0006 (-0.0003) |
| jpeg | 1 | all | 0.0966 (-0.0019) | 0.0966 (-0.0019) | 0.0968 (+0.0145) | 0.1921 (-0.0192) | 0.0004 (-0.0006) |
| jpeg | 3 | all | 0.0774 (-0.0210) | 0.0774 (-0.0210) | 0.1211 (+0.0387) | 0.1114 (-0.0999) | 0.0003 (-0.0006) |
| jpeg | 5 | all | 0.0243 (-0.0742) | 0.0243 (-0.0742) | 0.0735 (-0.0088) | 0.0000 (-0.2113) | 0.0001 (-0.0008) |

clean, same scenes: fpr 0.0984, flagged 0.0984

## Motion masks: easi3r (`easi3r_global`, clean threshold 0.0598)

### train partition, moving scenes

Cells: degraded value (change vs clean, same scenes). Pooled over scenes; ap / auroc = scene means.

| type | severity | mode | n | miss_rate | iou | fpr | ap | auroc |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 13 | 0.567 (-0.076) | 0.294 (+0.072) | 0.154 (-0.044) | 0.483 (+0.076) | 0.728 (+0.065) |
| motion_blur | 3 | all | 13 | 0.598 (-0.046) | 0.327 (+0.105) | 0.076 (-0.123) | 0.536 (+0.130) | 0.790 (+0.127) |
| motion_blur | 5 | all | 13 | 0.596 (-0.047) | 0.334 (+0.112) | 0.069 (-0.130) | 0.524 (+0.117) | 0.787 (+0.124) |
| defocus_blur | 1 | all | 13 | 0.575 (-0.069) | 0.256 (+0.034) | 0.216 (+0.017) | 0.413 (+0.006) | 0.674 (+0.011) |
| defocus_blur | 3 | all | 13 | 0.573 (-0.071) | 0.287 (+0.065) | 0.160 (-0.039) | 0.445 (+0.038) | 0.728 (+0.065) |
| defocus_blur | 5 | all | 13 | 0.584 (-0.059) | 0.276 (+0.054) | 0.165 (-0.033) | 0.409 (+0.002) | 0.715 (+0.052) |
| low_light | 1 | all | 13 | 0.617 (-0.026) | 0.230 (+0.009) | 0.216 (+0.017) | 0.403 (-0.004) | 0.655 (-0.008) |
| low_light | 3 | all | 13 | 0.517 (-0.127) | 0.271 (+0.049) | 0.256 (+0.058) | 0.440 (+0.033) | 0.692 (+0.029) |
| low_light | 5 | all | 13 | 0.534 (-0.110) | 0.307 (+0.085) | 0.170 (-0.028) | 0.517 (+0.110) | 0.779 (+0.116) |
| haze (unseen) | 1 | all | 13 | 0.632 (-0.012) | 0.234 (+0.012) | 0.187 (-0.012) | 0.399 (-0.007) | 0.675 (+0.012) |
| haze (unseen) | 3 | all | 13 | 0.633 (-0.010) | 0.240 (+0.018) | 0.173 (-0.026) | 0.418 (+0.011) | 0.683 (+0.020) |
| haze (unseen) | 5 | all | 13 | 0.656 (+0.012) | 0.207 (-0.015) | 0.216 (+0.018) | 0.384 (-0.023) | 0.628 (-0.035) |
| jpeg | 1 | all | 13 | 0.643 (-0.000) | 0.229 (+0.008) | 0.181 (-0.017) | 0.404 (-0.003) | 0.660 (-0.003) |
| jpeg | 3 | all | 13 | 0.637 (-0.006) | 0.237 (+0.015) | 0.174 (-0.025) | 0.408 (+0.001) | 0.662 (-0.001) |
| jpeg | 5 | all | 13 | 0.422 (-0.221) | 0.337 (+0.116) | 0.233 (+0.034) | 0.470 (+0.063) | 0.746 (+0.083) |

clean, same scenes: miss_rate 0.643, iou 0.222, fpr 0.199, ap 0.407, auroc 0.663

### heldout partition, moving scenes

Cells: degraded value (change vs clean, same scenes). Pooled over scenes; ap / auroc = scene means.

| type | severity | mode | n | miss_rate | iou | fpr | ap | auroc |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 7 | 0.407 (+0.001) | 0.324 (+0.014) | 0.270 (-0.029) | 0.504 (+0.034) | 0.705 (+0.029) |
| motion_blur | 3 | all | 7 | 0.479 (+0.073) | 0.313 (+0.003) | 0.217 (-0.083) | 0.484 (+0.014) | 0.721 (+0.045) |
| motion_blur | 5 | all | 7 | 0.542 (+0.137) | 0.278 (-0.032) | 0.211 (-0.089) | 0.435 (-0.035) | 0.678 (+0.002) |
| defocus_blur | 1 | all | 7 | 0.405 (-0.001) | 0.309 (-0.000) | 0.301 (+0.001) | 0.503 (+0.033) | 0.689 (+0.013) |
| defocus_blur | 3 | all | 7 | 0.456 (+0.051) | 0.297 (-0.013) | 0.270 (-0.029) | 0.479 (+0.009) | 0.717 (+0.041) |
| defocus_blur | 5 | all | 7 | 0.489 (+0.083) | 0.271 (-0.038) | 0.288 (-0.012) | 0.383 (-0.086) | 0.663 (-0.013) |
| low_light | 1 | all | 7 | 0.398 (-0.008) | 0.310 (+0.001) | 0.306 (+0.006) | 0.475 (+0.006) | 0.674 (-0.002) |
| low_light | 3 | all | 7 | 0.413 (+0.007) | 0.314 (+0.005) | 0.282 (-0.017) | 0.481 (+0.011) | 0.695 (+0.019) |
| low_light | 5 | all | 7 | 0.399 (-0.007) | 0.273 (-0.036) | 0.391 (+0.091) | 0.378 (-0.092) | 0.654 (-0.022) |
| haze (unseen) | 1 | all | 7 | 0.410 (+0.004) | 0.306 (-0.004) | 0.303 (+0.003) | 0.468 (-0.001) | 0.675 (-0.001) |
| haze (unseen) | 3 | all | 7 | 0.445 (+0.040) | 0.287 (-0.023) | 0.304 (+0.004) | 0.445 (-0.024) | 0.655 (-0.021) |
| haze (unseen) | 5 | all | 7 | 0.444 (+0.039) | 0.274 (-0.036) | 0.335 (+0.035) | 0.431 (-0.038) | 0.643 (-0.033) |
| jpeg | 1 | all | 7 | 0.419 (+0.013) | 0.305 (-0.005) | 0.296 (-0.004) | 0.463 (-0.006) | 0.676 (+0.000) |
| jpeg | 3 | all | 7 | 0.430 (+0.025) | 0.296 (-0.013) | 0.301 (+0.001) | 0.452 (-0.018) | 0.667 (-0.009) |
| jpeg | 5 | all | 7 | 0.400 (-0.006) | 0.281 (-0.029) | 0.370 (+0.071) | 0.391 (-0.079) | 0.658 (-0.018) |

clean, same scenes: miss_rate 0.406, iou 0.309, fpr 0.300, ap 0.470, auroc 0.676

### Static scenes (no GT motion): degradation mistaken for motion

Scenes: mountain_1, sleeping_1, sleeping_2. fpr = GT-static pixels flagged; flagged = all valid pixels flagged. Per-scene columns: fpr degraded (change).

| type | severity | mode | pooled fpr | pooled flagged | mountain_1 fpr | sleeping_1 fpr | sleeping_2 fpr |
|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 0.1107 (+0.0122) | 0.1107 (+0.0122) | 0.3001 (+0.0068) | 0.0001 (-0.0015) | 0.0350 (+0.0311) |
| motion_blur | 3 | all | 0.0700 (-0.0286) | 0.0700 (-0.0286) | 0.1787 (-0.1146) | 0.0001 (-0.0015) | 0.0330 (+0.0291) |
| motion_blur | 5 | all | 0.0548 (-0.0437) | 0.0548 (-0.0437) | 0.1220 (-0.1713) | 0.0002 (-0.0014) | 0.0436 (+0.0397) |
| defocus_blur | 1 | all | 0.1145 (+0.0160) | 0.1145 (+0.0160) | 0.2733 (-0.0200) | 0.0151 (+0.0135) | 0.0579 (+0.0540) |
| defocus_blur | 3 | all | 0.0583 (-0.0403) | 0.0583 (-0.0403) | 0.1398 (-0.1536) | 0.0044 (+0.0028) | 0.0321 (+0.0282) |
| defocus_blur | 5 | all | 0.0528 (-0.0457) | 0.0528 (-0.0457) | 0.1393 (-0.1540) | 0.0139 (+0.0123) | 0.0067 (+0.0028) |
| low_light | 1 | all | 0.0968 (-0.0018) | 0.0968 (-0.0018) | 0.2849 (-0.0084) | 0.0019 (+0.0003) | 0.0066 (+0.0027) |
| low_light | 3 | all | 0.1154 (+0.0169) | 0.1154 (+0.0169) | 0.2676 (-0.0257) | 0.0807 (+0.0791) | 0.0002 (-0.0037) |
| low_light | 5 | all | 0.0418 (-0.0567) | 0.0418 (-0.0567) | 0.0788 (-0.2145) | 0.0004 (-0.0012) | 0.0469 (+0.0430) |
| haze (unseen) | 1 | all | 0.1063 (+0.0078) | 0.1063 (+0.0078) | 0.2928 (-0.0005) | 0.0284 (+0.0268) | 0.0007 (-0.0032) |
| haze (unseen) | 3 | all | 0.1278 (+0.0292) | 0.1278 (+0.0292) | 0.2950 (+0.0017) | 0.0739 (+0.0723) | 0.0170 (+0.0131) |
| haze (unseen) | 5 | all | 0.1606 (+0.0621) | 0.1606 (+0.0621) | 0.3069 (+0.0136) | 0.0426 (+0.0410) | 0.1350 (+0.1311) |
| jpeg | 1 | all | 0.0802 (-0.0183) | 0.0802 (-0.0183) | 0.2317 (-0.0616) | 0.0023 (+0.0007) | 0.0092 (+0.0053) |
| jpeg | 3 | all | 0.0815 (-0.0171) | 0.0815 (-0.0171) | 0.2326 (-0.0607) | 0.0047 (+0.0031) | 0.0095 (+0.0056) |
| jpeg | 5 | all | 0.1915 (+0.0929) | 0.1915 (+0.0929) | 0.4404 (+0.1471) | 0.0964 (+0.0948) | 0.0416 (+0.0377) |

clean, same scenes: fpr 0.0985, flagged 0.0985

## Fixed vs adaptive threshold: vggt4d (`vggt4d_global`, t0 0.0453)

Adaptive: t = 0.04527 * exp(-0.5722 d), d = pixel degradation (full).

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

## Fixed vs adaptive threshold: easi3r (`easi3r_global`, t0 0.0598)

Adaptive: t = 0.05981 * exp(-0.05337 d), d = pixel degradation (full).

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

## Pose / depth: vggt on sintel

Pose-degenerate scenes (left out of ate_rel, RPE_rot_deg): ambush_2, ambush_7, bandage_1, bandage_2, shaman_2

### train partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 16 | 0.0603 (-0.0015) | 0.3360 (+0.0374) | 0.2668 (+0.0414) | 0.3128 (+0.0413) | 0.2926 (+0.0305) |
| motion_blur | 3 | all | 16 | 0.1110 (+0.0492) | 0.4504 (+0.1517) | 0.3652 (+0.1398) | 0.3820 (+0.1105) | 0.4475 (+0.1854) |
| motion_blur | 5 | all | 16 | 0.1521 (+0.0902) | 0.5618 (+0.2632) | 0.5371 (+0.3117) | 0.5559 (+0.2844) | 0.6287 (+0.3666) |
| defocus_blur | 1 | all | 16 | 0.0627 (+0.0008) | 0.3527 (+0.0541) | 0.2500 (+0.0246) | 0.2729 (+0.0014) | 0.3045 (+0.0423) |
| defocus_blur | 3 | all | 16 | 0.0713 (+0.0095) | 0.4945 (+0.1959) | 0.3195 (+0.0941) | 0.2803 (+0.0088) | 0.5296 (+0.2675) |
| defocus_blur | 5 | all | 16 | 0.1137 (+0.0519) | 0.6458 (+0.3472) | 0.2928 (+0.0674) | 0.2858 (+0.0143) | 0.4482 (+0.1861) |
| low_light | 1 | all | 16 | 0.0820 (+0.0202) | 0.4119 (+0.1132) | 0.2789 (+0.0535) | 0.2613 (-0.0103) | 0.4363 (+0.1742) |
| low_light | 3 | all | 16 | 0.1120 (+0.0501) | 0.4711 (+0.1725) | 0.3194 (+0.0940) | 0.2999 (+0.0283) | 0.4749 (+0.2128) |
| low_light | 5 | all | 16 | 0.1242 (+0.0624) | 0.5754 (+0.2768) | 0.3826 (+0.1572) | 0.3240 (+0.0525) | 0.5865 (+0.3244) |
| haze (unseen) | 1 | all | 16 | 0.0798 (+0.0180) | 0.3381 (+0.0395) | 0.3035 (+0.0781) | 0.3919 (+0.1204) | 0.2378 (-0.0243) |
| haze (unseen) | 3 | all | 16 | 0.1099 (+0.0481) | 0.3510 (+0.0524) | 0.3747 (+0.1493) | 0.4806 (+0.2090) | 0.2815 (+0.0194) |
| haze (unseen) | 5 | all | 16 | 0.1170 (+0.0552) | 0.3656 (+0.0670) | 0.5046 (+0.2792) | 0.7051 (+0.4336) | 0.2683 (+0.0062) |
| jpeg | 1 | all | 16 | 0.0576 (-0.0043) | 0.3124 (+0.0138) | 0.2560 (+0.0306) | 0.2449 (-0.0266) | 0.4095 (+0.1473) |
| jpeg | 3 | all | 16 | 0.0645 (+0.0027) | 0.3989 (+0.1002) | 0.2895 (+0.0641) | 0.2649 (-0.0066) | 0.4654 (+0.2033) |
| jpeg | 5 | all | 16 | 0.0731 (+0.0112) | 0.6380 (+0.3394) | 0.3218 (+0.0964) | 0.3381 (+0.0666) | 0.3663 (+0.1042) |

clean, same scenes: ate_rel 0.0618, RPE_rot_deg 0.2986, depth_AbsRel 0.2254, depth_static_AbsRel 0.2715, depth_dynamic_AbsRel 0.2621

### heldout partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 7 | 0.1034 (-0.0007) | 0.7400 (+0.1781) | 0.3273 (+0.0266) | 0.2943 (+0.0220) | 0.6699 (+0.1601) |
| motion_blur | 3 | all | 7 | 0.1345 (+0.0304) | 1.0461 (+0.4842) | 0.4185 (+0.1177) | 0.4022 (+0.1298) | 0.5872 (+0.0773) |
| motion_blur | 5 | all | 7 | 0.2032 (+0.0990) | 1.4368 (+0.8748) | 0.7539 (+0.4532) | 0.5973 (+0.3249) | 2.0418 (+1.5320) |
| defocus_blur | 1 | all | 7 | 0.1060 (+0.0019) | 0.6480 (+0.0861) | 0.3329 (+0.0321) | 0.3265 (+0.0541) | 0.5851 (+0.0752) |
| defocus_blur | 3 | all | 7 | 0.1142 (+0.0100) | 0.8075 (+0.2455) | 0.3401 (+0.0393) | 0.3259 (+0.0535) | 0.5293 (+0.0195) |
| defocus_blur | 5 | all | 7 | 0.1284 (+0.0242) | 0.9143 (+0.3524) | 0.4107 (+0.1099) | 0.3680 (+0.0956) | 0.5678 (+0.0579) |
| low_light | 1 | all | 7 | 0.0961 (-0.0080) | 0.7027 (+0.1407) | 0.3052 (+0.0045) | 0.2667 (-0.0057) | 0.5888 (+0.0789) |
| low_light | 3 | all | 7 | 0.1062 (+0.0020) | 0.8132 (+0.2512) | 0.3583 (+0.0575) | 0.2969 (+0.0245) | 0.7431 (+0.2332) |
| low_light | 5 | all | 7 | 0.1253 (+0.0211) | 1.6319 (+1.0700) | 0.4141 (+0.1133) | 0.3357 (+0.0634) | 0.6714 (+0.1615) |
| haze (unseen) | 1 | all | 7 | 0.1066 (+0.0024) | 0.5237 (-0.0383) | 0.3640 (+0.0632) | 0.3836 (+0.1112) | 0.4823 (-0.0276) |
| haze (unseen) | 3 | all | 7 | 0.1149 (+0.0108) | 0.4938 (-0.0681) | 0.3847 (+0.0839) | 0.4100 (+0.1376) | 0.4910 (-0.0189) |
| haze (unseen) | 5 | all | 7 | 0.1290 (+0.0249) | 0.5119 (-0.0501) | 0.4900 (+0.1892) | 0.5644 (+0.2920) | 0.5226 (+0.0127) |
| jpeg | 1 | all | 7 | 0.0936 (-0.0105) | 0.5801 (+0.0182) | 0.3133 (+0.0125) | 0.3131 (+0.0408) | 0.5025 (-0.0074) |
| jpeg | 3 | all | 7 | 0.0910 (-0.0131) | 1.1369 (+0.5750) | 0.3053 (+0.0045) | 0.3026 (+0.0302) | 0.4971 (-0.0127) |
| jpeg | 5 | all | 7 | 0.1058 (+0.0017) | 1.4048 (+0.8429) | 0.4138 (+0.1130) | 0.4015 (+0.1292) | 0.5386 (+0.0288) |

clean, same scenes: ate_rel 0.1042, RPE_rot_deg 0.5619, depth_AbsRel 0.3008, depth_static_AbsRel 0.2724, depth_dynamic_AbsRel 0.5099

## Pose / depth: vggt on tum

### train partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel |
|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 4 | 0.0191 (-0.0003) | 0.3034 (+0.0058) | 0.1121 (+0.0093) |
| motion_blur | 3 | all | 4 | 0.0277 (+0.0083) | 0.3057 (+0.0081) | 0.1263 (+0.0235) |
| motion_blur | 5 | all | 4 | 0.0567 (+0.0374) | 0.4583 (+0.1607) | 0.1857 (+0.0829) |
| defocus_blur | 1 | all | 4 | 0.0190 (-0.0004) | 0.3020 (+0.0044) | 0.1154 (+0.0126) |
| defocus_blur | 3 | all | 4 | 0.0284 (+0.0091) | 0.3310 (+0.0334) | 0.1512 (+0.0484) |
| defocus_blur | 5 | all | 4 | 0.0363 (+0.0169) | 0.3459 (+0.0483) | 0.1449 (+0.0421) |
| low_light | 1 | all | 4 | 0.0199 (+0.0005) | 0.3046 (+0.0070) | 0.1073 (+0.0045) |
| low_light | 3 | all | 4 | 0.0225 (+0.0032) | 0.3150 (+0.0174) | 0.1022 (-0.0006) |
| low_light | 5 | all | 4 | 0.0323 (+0.0130) | 0.3322 (+0.0346) | 0.0992 (-0.0037) |
| haze (unseen) | 1 | all | 4 | 0.0196 (+0.0003) | 0.3042 (+0.0066) | 0.0909 (-0.0119) |
| haze (unseen) | 3 | all | 4 | 0.0202 (+0.0009) | 0.3160 (+0.0184) | 0.1010 (-0.0019) |
| haze (unseen) | 5 | all | 4 | 0.0237 (+0.0044) | 0.3297 (+0.0321) | 0.1030 (+0.0002) |
| jpeg | 1 | all | 4 | 0.0232 (+0.0039) | 0.3324 (+0.0348) | 0.0696 (-0.0332) |
| jpeg | 3 | all | 4 | 0.0239 (+0.0045) | 0.3098 (+0.0122) | 0.0661 (-0.0368) |
| jpeg | 5 | all | 4 | 0.0300 (+0.0107) | 0.3517 (+0.0541) | 0.1175 (+0.0147) |

clean, same scenes: ate_rel 0.0193, RPE_rot_deg 0.2976, depth_AbsRel 0.1028

### heldout partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel |
|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 2 | 0.0103 (+0.0001) | 0.4152 (-0.0018) | 0.0813 (+0.0026) |
| motion_blur | 3 | all | 2 | 0.0112 (+0.0010) | 0.4199 (+0.0029) | 0.1088 (+0.0302) |
| motion_blur | 5 | all | 2 | 0.0223 (+0.0121) | 0.8186 (+0.4015) | 0.2353 (+0.1566) |
| defocus_blur | 1 | all | 2 | 0.0102 (-0.0000) | 0.4115 (-0.0055) | 0.0834 (+0.0048) |
| defocus_blur | 3 | all | 2 | 0.0140 (+0.0037) | 0.4949 (+0.0778) | 0.0934 (+0.0148) |
| defocus_blur | 5 | all | 2 | 0.0134 (+0.0032) | 0.4699 (+0.0529) | 0.1224 (+0.0437) |
| low_light | 1 | all | 2 | 0.0100 (-0.0003) | 0.4255 (+0.0084) | 0.0795 (+0.0008) |
| low_light | 3 | all | 2 | 0.0115 (+0.0013) | 0.4093 (-0.0078) | 0.0866 (+0.0080) |
| low_light | 5 | all | 2 | 0.0164 (+0.0062) | 0.4898 (+0.0727) | 0.1063 (+0.0277) |
| haze (unseen) | 1 | all | 2 | 0.0118 (+0.0016) | 0.4315 (+0.0144) | 0.0773 (-0.0014) |
| haze (unseen) | 3 | all | 2 | 0.0145 (+0.0042) | 0.4572 (+0.0401) | 0.0882 (+0.0095) |
| haze (unseen) | 5 | all | 2 | 0.0148 (+0.0046) | 0.4785 (+0.0614) | 0.1291 (+0.0504) |
| jpeg | 1 | all | 2 | 0.0137 (+0.0035) | 0.4324 (+0.0154) | 0.0820 (+0.0033) |
| jpeg | 3 | all | 2 | 0.0093 (-0.0010) | 0.3905 (-0.0265) | 0.0708 (-0.0078) |
| jpeg | 5 | all | 2 | 0.0141 (+0.0039) | 0.4696 (+0.0525) | 0.1318 (+0.0531) |

clean, same scenes: ate_rel 0.0102, RPE_rot_deg 0.4171, depth_AbsRel 0.0786

## Pose / depth: vggt4d on sintel

Pose-degenerate scenes (left out of ate_rel, RPE_rot_deg): ambush_2, ambush_7, bandage_1, bandage_2, shaman_2

### train partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 16 | 0.0593 (-0.0042) | 0.3271 (+0.0099) | 0.2668 (+0.0414) | 0.3128 (+0.0413) | 0.2926 (+0.0305) |
| motion_blur | 3 | all | 16 | 0.1066 (+0.0431) | 0.4549 (+0.1377) | 0.3652 (+0.1398) | 0.3820 (+0.1105) | 0.4475 (+0.1854) |
| motion_blur | 5 | all | 16 | 0.1583 (+0.0948) | 0.5582 (+0.2410) | 0.5371 (+0.3117) | 0.5559 (+0.2844) | 0.6287 (+0.3666) |
| defocus_blur | 1 | all | 16 | 0.0627 (-0.0008) | 0.3564 (+0.0392) | 0.2500 (+0.0246) | 0.2729 (+0.0014) | 0.3045 (+0.0423) |
| defocus_blur | 3 | all | 16 | 0.0730 (+0.0095) | 0.4744 (+0.1572) | 0.3195 (+0.0941) | 0.2803 (+0.0088) | 0.5296 (+0.2675) |
| defocus_blur | 5 | all | 16 | 0.1089 (+0.0454) | 0.6428 (+0.3256) | 0.2928 (+0.0674) | 0.2858 (+0.0143) | 0.4482 (+0.1861) |
| low_light | 1 | all | 16 | 0.0856 (+0.0221) | 0.4160 (+0.0988) | 0.2789 (+0.0535) | 0.2613 (-0.0103) | 0.4363 (+0.1742) |
| low_light | 3 | all | 16 | 0.1112 (+0.0477) | 0.4526 (+0.1354) | 0.3194 (+0.0940) | 0.2999 (+0.0283) | 0.4749 (+0.2128) |
| low_light | 5 | all | 16 | 0.1181 (+0.0546) | 0.5625 (+0.2453) | 0.3826 (+0.1572) | 0.3240 (+0.0525) | 0.5865 (+0.3244) |
| haze (unseen) | 1 | all | 16 | 0.0813 (+0.0178) | 0.3490 (+0.0318) | 0.3035 (+0.0781) | 0.3919 (+0.1204) | 0.2378 (-0.0243) |
| haze (unseen) | 3 | all | 16 | 0.1023 (+0.0388) | 0.3353 (+0.0181) | 0.3747 (+0.1493) | 0.4806 (+0.2090) | 0.2815 (+0.0194) |
| haze (unseen) | 5 | all | 16 | 0.1108 (+0.0473) | 0.3515 (+0.0343) | 0.5046 (+0.2792) | 0.7051 (+0.4336) | 0.2683 (+0.0062) |
| jpeg | 1 | all | 16 | 0.0484 (-0.0151) | 0.3071 (-0.0101) | 0.2560 (+0.0306) | 0.2449 (-0.0266) | 0.4095 (+0.1473) |
| jpeg | 3 | all | 16 | 0.0641 (+0.0006) | 0.4051 (+0.0879) | 0.2895 (+0.0641) | 0.2649 (-0.0066) | 0.4654 (+0.2033) |
| jpeg | 5 | all | 16 | 0.0691 (+0.0056) | 0.5927 (+0.2755) | 0.3218 (+0.0964) | 0.3381 (+0.0666) | 0.3663 (+0.1042) |

clean, same scenes: ate_rel 0.0635, RPE_rot_deg 0.3172, depth_AbsRel 0.2254, depth_static_AbsRel 0.2715, depth_dynamic_AbsRel 0.2621

### heldout partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel | depth_static_AbsRel | depth_dynamic_AbsRel |
|---|---|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 7 | 0.1022 (+0.0029) | 0.7384 (+0.1617) | 0.3273 (+0.0266) | 0.2943 (+0.0220) | 0.6699 (+0.1601) |
| motion_blur | 3 | all | 7 | 0.1348 (+0.0355) | 1.0148 (+0.4380) | 0.4185 (+0.1177) | 0.4022 (+0.1298) | 0.5872 (+0.0773) |
| motion_blur | 5 | all | 7 | 0.2169 (+0.1176) | 1.4163 (+0.8396) | 0.7539 (+0.4532) | 0.5973 (+0.3249) | 2.0418 (+1.5320) |
| defocus_blur | 1 | all | 7 | 0.1051 (+0.0058) | 0.6447 (+0.0679) | 0.3329 (+0.0321) | 0.3265 (+0.0541) | 0.5851 (+0.0752) |
| defocus_blur | 3 | all | 7 | 0.1141 (+0.0148) | 0.7781 (+0.2013) | 0.3401 (+0.0393) | 0.3259 (+0.0535) | 0.5293 (+0.0195) |
| defocus_blur | 5 | all | 7 | 0.1281 (+0.0288) | 0.9090 (+0.3323) | 0.4107 (+0.1099) | 0.3680 (+0.0956) | 0.5678 (+0.0579) |
| low_light | 1 | all | 7 | 0.0948 (-0.0045) | 0.7348 (+0.1581) | 0.3052 (+0.0045) | 0.2667 (-0.0057) | 0.5888 (+0.0789) |
| low_light | 3 | all | 7 | 0.1047 (+0.0054) | 0.8083 (+0.2315) | 0.3583 (+0.0575) | 0.2969 (+0.0245) | 0.7431 (+0.2332) |
| low_light | 5 | all | 7 | 0.1285 (+0.0292) | 1.7240 (+1.1473) | 0.4141 (+0.1133) | 0.3357 (+0.0634) | 0.6714 (+0.1615) |
| haze (unseen) | 1 | all | 7 | 0.1016 (+0.0023) | 0.5280 (-0.0487) | 0.3640 (+0.0632) | 0.3836 (+0.1112) | 0.4823 (-0.0276) |
| haze (unseen) | 3 | all | 7 | 0.1134 (+0.0141) | 0.4843 (-0.0925) | 0.3847 (+0.0839) | 0.4100 (+0.1376) | 0.4910 (-0.0189) |
| haze (unseen) | 5 | all | 7 | 0.1243 (+0.0250) | 0.5089 (-0.0679) | 0.4900 (+0.1892) | 0.5644 (+0.2920) | 0.5226 (+0.0127) |
| jpeg | 1 | all | 7 | 0.0899 (-0.0094) | 0.5668 (-0.0100) | 0.3133 (+0.0125) | 0.3131 (+0.0408) | 0.5025 (-0.0074) |
| jpeg | 3 | all | 7 | 0.0870 (-0.0123) | 1.1248 (+0.5481) | 0.3053 (+0.0045) | 0.3026 (+0.0302) | 0.4971 (-0.0127) |
| jpeg | 5 | all | 7 | 0.1094 (+0.0101) | 1.4339 (+0.8571) | 0.4138 (+0.1130) | 0.4015 (+0.1292) | 0.5386 (+0.0288) |

clean, same scenes: ate_rel 0.0993, RPE_rot_deg 0.5767, depth_AbsRel 0.3008, depth_static_AbsRel 0.2724, depth_dynamic_AbsRel 0.5099

## Pose / depth: vggt4d on tum

### train partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel |
|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 4 | 0.0191 (-0.0001) | 0.3023 (+0.0067) | 0.1121 (+0.0093) |
| motion_blur | 3 | all | 4 | 0.0285 (+0.0093) | 0.3063 (+0.0107) | 0.1263 (+0.0235) |
| motion_blur | 5 | all | 4 | 0.0552 (+0.0359) | 0.4405 (+0.1449) | 0.1857 (+0.0829) |
| defocus_blur | 1 | all | 4 | 0.0190 (-0.0002) | 0.3005 (+0.0050) | 0.1154 (+0.0126) |
| defocus_blur | 3 | all | 4 | 0.0289 (+0.0096) | 0.3307 (+0.0351) | 0.1512 (+0.0484) |
| defocus_blur | 5 | all | 4 | 0.0373 (+0.0180) | 0.3463 (+0.0508) | 0.1449 (+0.0421) |
| low_light | 1 | all | 4 | 0.0202 (+0.0010) | 0.3034 (+0.0078) | 0.1073 (+0.0045) |
| low_light | 3 | all | 4 | 0.0224 (+0.0031) | 0.3161 (+0.0206) | 0.1022 (-0.0006) |
| low_light | 5 | all | 4 | 0.0327 (+0.0135) | 0.3359 (+0.0403) | 0.0992 (-0.0037) |
| haze (unseen) | 1 | all | 4 | 0.0194 (+0.0002) | 0.3029 (+0.0073) | 0.0909 (-0.0119) |
| haze (unseen) | 3 | all | 4 | 0.0204 (+0.0012) | 0.3176 (+0.0220) | 0.1010 (-0.0019) |
| haze (unseen) | 5 | all | 4 | 0.0239 (+0.0047) | 0.3335 (+0.0379) | 0.1030 (+0.0002) |
| jpeg | 1 | all | 4 | 0.0234 (+0.0042) | 0.3382 (+0.0426) | 0.0696 (-0.0332) |
| jpeg | 3 | all | 4 | 0.0235 (+0.0043) | 0.3136 (+0.0181) | 0.0661 (-0.0368) |
| jpeg | 5 | all | 4 | 0.0300 (+0.0108) | 0.3581 (+0.0626) | 0.1175 (+0.0147) |

clean, same scenes: ate_rel 0.0192, RPE_rot_deg 0.2956, depth_AbsRel 0.1028

### heldout partition

Cells: degraded mean (change vs clean mean, same scenes).

| type | severity | mode | n | ate_rel | RPE_rot_deg | depth_AbsRel |
|---|---|---|---|---|---|---|
| motion_blur | 1 | all | 2 | 0.0103 (+0.0001) | 0.4123 (-0.0026) | 0.0813 (+0.0026) |
| motion_blur | 3 | all | 2 | 0.0110 (+0.0008) | 0.4211 (+0.0062) | 0.1088 (+0.0302) |
| motion_blur | 5 | all | 2 | 0.0225 (+0.0123) | 0.8171 (+0.4022) | 0.2353 (+0.1566) |
| defocus_blur | 1 | all | 2 | 0.0103 (+0.0001) | 0.4103 (-0.0046) | 0.0834 (+0.0048) |
| defocus_blur | 3 | all | 2 | 0.0142 (+0.0040) | 0.4869 (+0.0720) | 0.0934 (+0.0148) |
| defocus_blur | 5 | all | 2 | 0.0140 (+0.0038) | 0.4740 (+0.0591) | 0.1224 (+0.0437) |
| low_light | 1 | all | 2 | 0.0101 (-0.0001) | 0.4232 (+0.0083) | 0.0795 (+0.0008) |
| low_light | 3 | all | 2 | 0.0115 (+0.0013) | 0.4076 (-0.0073) | 0.0866 (+0.0080) |
| low_light | 5 | all | 2 | 0.0163 (+0.0061) | 0.4975 (+0.0826) | 0.1063 (+0.0277) |
| haze (unseen) | 1 | all | 2 | 0.0118 (+0.0016) | 0.4315 (+0.0166) | 0.0773 (-0.0014) |
| haze (unseen) | 3 | all | 2 | 0.0145 (+0.0043) | 0.4637 (+0.0488) | 0.0882 (+0.0095) |
| haze (unseen) | 5 | all | 2 | 0.0163 (+0.0061) | 0.4804 (+0.0654) | 0.1291 (+0.0504) |
| jpeg | 1 | all | 2 | 0.0136 (+0.0034) | 0.4346 (+0.0197) | 0.0820 (+0.0033) |
| jpeg | 3 | all | 2 | 0.0093 (-0.0009) | 0.3950 (-0.0199) | 0.0708 (-0.0078) |
| jpeg | 5 | all | 2 | 0.0151 (+0.0049) | 0.4861 (+0.0712) | 0.1318 (+0.0531) |

clean, same scenes: ate_rel 0.0102, RPE_rot_deg 0.4149, depth_AbsRel 0.0786

## Figures

- `figures/degradation_motion__adaptive/easi3r_miss_rate_severity.png`
- `figures/degradation_motion__adaptive/easi3r_miss_rate_heatmap.png`
- `figures/degradation_motion__adaptive/easi3r_iou_severity.png`
- `figures/degradation_motion__adaptive/easi3r_iou_heatmap.png`
- `figures/degradation_motion__adaptive/easi3r_fpr_severity.png`
- `figures/degradation_motion__adaptive/easi3r_fpr_heatmap.png`
- `figures/degradation_motion__adaptive/easi3r_ap_severity.png`
- `figures/degradation_motion__adaptive/easi3r_ap_heatmap.png`
- `figures/degradation_motion__adaptive/easi3r_auroc_severity.png`
- `figures/degradation_motion__adaptive/easi3r_auroc_heatmap.png`
- `figures/degradation_motion__adaptive/easi3r_static_fpr_severity.png`
- `figures/degradation_motion__adaptive/easi3r_static_fpr_heatmap.png`
- `figures/degradation_motion__adaptive/easi3r_static_flagged_severity.png`
- `figures/degradation_motion__adaptive/easi3r_static_flagged_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_miss_rate_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_miss_rate_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_iou_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_iou_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_fpr_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_fpr_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_ap_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_ap_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_auroc_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_auroc_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_static_fpr_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_static_fpr_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_static_flagged_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_static_flagged_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_sintel_ate_rel_severity.png`
- `figures/degradation_motion__adaptive/vggt_sintel_ate_rel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_sintel_RPE_rot_deg_severity.png`
- `figures/degradation_motion__adaptive/vggt_sintel_RPE_rot_deg_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_sintel_depth_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt_sintel_depth_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_sintel_depth_static_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt_sintel_depth_static_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_sintel_depth_dynamic_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt_sintel_depth_dynamic_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_tum_ate_rel_severity.png`
- `figures/degradation_motion__adaptive/vggt_tum_ate_rel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_tum_RPE_rot_deg_severity.png`
- `figures/degradation_motion__adaptive/vggt_tum_RPE_rot_deg_heatmap.png`
- `figures/degradation_motion__adaptive/vggt_tum_depth_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt_tum_depth_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_ate_rel_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_ate_rel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_RPE_rot_deg_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_RPE_rot_deg_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_depth_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_depth_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_depth_static_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_depth_static_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_depth_dynamic_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_sintel_depth_dynamic_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_tum_ate_rel_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_tum_ate_rel_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_tum_RPE_rot_deg_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_tum_RPE_rot_deg_heatmap.png`
- `figures/degradation_motion__adaptive/vggt4d_tum_depth_AbsRel_severity.png`
- `figures/degradation_motion__adaptive/vggt4d_tum_depth_AbsRel_heatmap.png`
- `figures/degradation_motion__adaptive/easi3r_fixed_vs_adaptive_miss_rate.png`
- `figures/degradation_motion__adaptive/easi3r_fixed_vs_adaptive_fpr.png`
- `figures/degradation_motion__adaptive/easi3r_fixed_vs_adaptive_iou.png`
- `figures/degradation_motion__adaptive/vggt4d_fixed_vs_adaptive_miss_rate.png`
- `figures/degradation_motion__adaptive/vggt4d_fixed_vs_adaptive_fpr.png`
- `figures/degradation_motion__adaptive/vggt4d_fixed_vs_adaptive_iou.png`
