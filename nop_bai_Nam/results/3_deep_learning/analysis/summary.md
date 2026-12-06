# Kết quả Type classification (Nhánh 2 – Người 2)

## T2.5 – Test macro-F1 theo chiến lược ngưỡng (ngưỡng học trên val)

| run | test_mAP | fixed | global | per_label |
|---|---|---|---|---|
| t2_2_phobert_ens3 | 0.533 | 0.462 | 0.522 | 0.534 |
| t2_4_focal_s42 | 0.531 | 0.462 | 0.527 | 0.530 |
| t2_4_asl_s42 | 0.530 | 0.489 | 0.520 | 0.528 |
| t2_2_phobert_s2026 | 0.527 | 0.462 | 0.523 | 0.525 |
| t2_2_phobert_s42 | 0.522 | 0.469 | 0.511 | 0.529 |
| t2_3_weighted_bce_s42 | 0.520 | 0.498 | 0.523 | 0.527 |
| t2_2_phobert_s13 | 0.519 | 0.443 | 0.520 | 0.528 |
| t2_2_xlmr_s42 | 0.512 | 0.443 | 0.495 | 0.514 |
| t2_6_title_s42 | 0.509 | 0.455 | 0.504 | 0.523 |
| t2_1_phobert_title_s42 | 0.503 | 0.377 | 0.494 | 0.517 |
| t2_1_xlmr_title_s42 | 0.471 | 0.374 | 0.475 | 0.497 |
| t2_1_phobert_s42 | 0.366 | 0.188 | 0.354 | 0.398 |
| t2_1_xlmr_s42 | 0.350 | 0.223 | 0.352 | 0.386 |

## Trung bình qua seed

| group | strategy | n_seeds | val_mAP_mean | test_mAP_mean | test_macro_f1_mean | test_micro_f1_mean | val_mAP_std | test_mAP_std | test_macro_f1_std | test_micro_f1_std |
|---|---|---|---|---|---|---|---|---|---|---|
| t2_2_phobert | fixed | 3 | 0.510 | 0.522 | 0.458 | 0.530 | 0.003 | 0.004 | 0.013 | 0.014 |
| t2_2_phobert | global | 3 | 0.510 | 0.522 | 0.518 | 0.555 | 0.003 | 0.004 | 0.006 | 0.009 |
| t2_2_phobert | per_label | 3 | 0.510 | 0.522 | 0.527 | 0.546 | 0.003 | 0.004 | 0.002 | 0.009 |

## Test mAP theo annotation_prompt_version

| run | fast-v1 | v4.1 |
|---|---|---|
| t2_1_phobert_s42 | 0.417 | 0.197 |
| t2_1_phobert_title_s42 | 0.547 | 0.342 |
| t2_1_xlmr_s42 | 0.399 | 0.190 |
| t2_1_xlmr_title_s42 | 0.512 | 0.313 |
| t2_2_phobert_ens3 | 0.574 | 0.378 |
| t2_2_phobert_s13 | 0.556 | 0.370 |
| t2_2_phobert_s2026 | 0.567 | 0.374 |
| t2_2_phobert_s42 | 0.564 | 0.364 |
| t2_2_xlmr_s42 | 0.553 | 0.358 |
| t2_3_weighted_bce_s42 | 0.559 | 0.368 |
| t2_4_asl_s42 | 0.568 | 0.378 |
| t2_4_focal_s42 | 0.572 | 0.375 |
| t2_6_title_s42 | 0.554 | 0.353 |

## Paired bootstrap so với t2_2_phobert_s42 (95% CI)

| run | metric | delta_mean | ci_low | ci_high | p_le_0 |
|---|---|---|---|---|---|
| t2_1_phobert_s42 | mAP | -0.156 | -0.171 | -0.140 | 1.000 |
| t2_1_phobert_s42 | tuned_macro_f1 | -0.130 | -0.144 | -0.116 | 1.000 |
| t2_1_phobert_title_s42 | mAP | -0.019 | -0.032 | -0.006 | 1.000 |
| t2_1_phobert_title_s42 | tuned_macro_f1 | -0.011 | -0.022 | -0.001 | 0.986 |
| t2_1_xlmr_s42 | mAP | -0.171 | -0.188 | -0.155 | 1.000 |
| t2_1_xlmr_s42 | tuned_macro_f1 | -0.143 | -0.157 | -0.129 | 1.000 |
| t2_1_xlmr_title_s42 | mAP | -0.050 | -0.065 | -0.036 | 1.000 |
| t2_1_xlmr_title_s42 | tuned_macro_f1 | -0.031 | -0.042 | -0.020 | 1.000 |
| t2_2_phobert_s13 | mAP | -0.003 | -0.010 | 0.005 | 0.784 |
| t2_2_phobert_s13 | tuned_macro_f1 | -0.001 | -0.010 | 0.009 | 0.548 |
| t2_2_phobert_s2026 | mAP | 0.005 | -0.003 | 0.015 | 0.104 |
| t2_2_phobert_s2026 | tuned_macro_f1 | -0.003 | -0.012 | 0.007 | 0.760 |
| t2_2_xlmr_s42 | mAP | -0.009 | -0.018 | -0.001 | 0.980 |
| t2_2_xlmr_s42 | tuned_macro_f1 | -0.015 | -0.025 | -0.006 | 0.998 |
| t2_3_weighted_bce_s42 | mAP | -0.001 | -0.010 | 0.008 | 0.584 |
| t2_3_weighted_bce_s42 | tuned_macro_f1 | -0.001 | -0.010 | 0.007 | 0.578 |
| t2_4_asl_s42 | mAP | 0.008 | 0.001 | 0.016 | 0.008 |
| t2_4_asl_s42 | tuned_macro_f1 | 0.000 | -0.008 | 0.008 | 0.486 |
| t2_4_focal_s42 | mAP | 0.009 | 0.001 | 0.016 | 0.008 |
| t2_4_focal_s42 | tuned_macro_f1 | 0.001 | -0.007 | 0.009 | 0.352 |
| t2_6_title_s42 | mAP | -0.013 | -0.021 | -0.003 | 0.996 |
| t2_6_title_s42 | tuned_macro_f1 | -0.006 | -0.015 | 0.004 | 0.886 |
| t2_2_phobert_ens3 | mAP | 0.012 | 0.007 | 0.017 | 0.000 |
| t2_2_phobert_ens3 | tuned_macro_f1 | 0.006 | -0.001 | 0.012 | 0.050 |
