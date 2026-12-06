### Bảng 1. So sánh mô hình trên validation (threshold từng nhãn, chọn trên OOF của train)

| Mã | Mô hình | Macro-F1 [95% CI] | Micro-F1 | Hamming ↓ | Subset acc | Macro AUPRC | OOF Macro-F1 (train) |
|---|---|---|---:|---:|---:|---:|---:|
| T1.0 | `t1_0_prior` | **0,147** [0,141–0,153] | 0,149 | 0,919 | 0,000 | 0,081 | 0,147 |
| T1.0-diag | `t1_0_source_only` *(chẩn đoán)* | **0,258** [0,248–0,268] | 0,275 | 0,302 | 0,449 | 0,163 | 0,259 |
| T1.1 | `t1_1_tfidf_title_br` | **0,455** [0,440–0,469] | 0,484 | 0,102 | 0,658 | 0,416 | 0,449 |
| T1.1 | `t1_1_tfidf_title_content_br` | **0,479** [0,464–0,495] | 0,508 | 0,094 | 0,679 | 0,437 | 0,469 |
| T1.2 | `t1_2_tfidf_chains` | **0,474** [0,459–0,488] | 0,502 | 0,097 | 0,688 | 0,436 | 0,465 |
| T1.2 | `t1_2_tfidf_label_powerset` | **0,450** [0,436–0,464] | 0,466 | 0,108 | 0,604 | 0,408 | 0,438 |
| T1.2 | `t1_2_tfidf_ovr_svm` | **0,476** [0,461–0,490] | 0,506 | 0,096 | 0,672 | 0,435 | 0,470 |
| T1.3 | `t1_3_hand_catboost` | **0,438** [0,425–0,451] | 0,439 | 0,122 | 0,646 | 0,378 | 0,443 |
| T1.3 | `t1_3_hand_lr` | **0,428** [0,414–0,441] | 0,431 | 0,123 | 0,649 | 0,357 | 0,434 |
| T1.4 | `t1_4_semantic_hand_catboost` | **0,476** [0,462–0,490] | 0,493 | 0,109 | 0,650 | 0,439 | 0,483 |
| T1.4 | `t1_4_semantic_lr` | **0,442** [0,427–0,456] | 0,449 | 0,110 | 0,634 | 0,396 | 0,438 |
| T1.5 | `t1_5_combined_lr` | **0,457** [0,442–0,472] | 0,479 | 0,098 | 0,663 | 0,419 | 0,452 |
| T1.5 | `t1_5_stacking` | **0,499** [0,485–0,513] | 0,519 | 0,092 | 0,695 | 0,457 | 0,495 |
| T1.5 | `t1_5_stacking_own_label` | **0,492** [0,477–0,506] | 0,510 | 0,096 | 0,688 | 0,454 | 0,496 |

### Bảng 2. F1 từng nhãn (validation)

| Mô hình | Curiosity | Exaggeration | Emotional | Question | Misleading |
|---|---:|---:|---:|---:|---:|
| `t1_0_prior` | 0,236 | 0,190 | 0,146 | 0,096 | 0,067 |
| `t1_1_tfidf_title_br` | 0,536 | 0,471 | 0,457 | 0,659 | 0,152 |
| `t1_1_tfidf_title_content_br` | 0,557 | 0,494 | 0,488 | 0,673 | 0,186 |
| `t1_2_tfidf_chains` | 0,556 | 0,486 | 0,481 | 0,656 | 0,189 |
| `t1_2_tfidf_label_powerset` | 0,530 | 0,446 | 0,481 | 0,653 | 0,141 |
| `t1_2_tfidf_ovr_svm` | 0,550 | 0,491 | 0,492 | 0,667 | 0,178 |
| `t1_3_hand_catboost` | 0,498 | 0,456 | 0,414 | 0,693 | 0,130 |
| `t1_3_hand_lr` | 0,485 | 0,436 | 0,384 | 0,693 | 0,140 |
| `t1_4_semantic_hand_catboost` | 0,552 | 0,483 | 0,497 | 0,695 | 0,154 |
| `t1_4_semantic_lr` | 0,520 | 0,463 | 0,475 | 0,619 | 0,132 |
| `t1_5_combined_lr` | 0,545 | 0,479 | 0,477 | 0,645 | 0,143 |
| `t1_5_stacking` | 0,565 | 0,508 | 0,517 | 0,697 | 0,208 |
| `t1_5_stacking_own_label` | 0,559 | 0,505 | 0,502 | 0,698 | 0,194 |

### Bảng 3. Ảnh hưởng của chiến lược threshold (Macro-F1 validation)

| Mô hình | 0,5 cố định | 1 ngưỡng chung | Ngưỡng từng nhãn |
|---|---:|---:|---:|
| `t1_0_prior` | 0,000 | 0,147 | 0,147 |
| `t1_1_tfidf_title_br` | 0,446 | 0,455 | 0,455 |
| `t1_1_tfidf_title_content_br` | 0,474 | 0,475 | 0,479 |
| `t1_2_tfidf_chains` | 0,472 | 0,471 | 0,474 |
| `t1_2_tfidf_label_powerset` | 0,420 | 0,426 | 0,450 |
| `t1_2_tfidf_ovr_svm` | 0,368 | 0,431 | 0,476 |
| `t1_3_hand_catboost` | 0,412 | 0,429 | 0,438 |
| `t1_3_hand_lr` | 0,403 | 0,427 | 0,428 |
| `t1_4_semantic_hand_catboost` | 0,464 | 0,463 | 0,476 |
| `t1_4_semantic_lr` | 0,409 | 0,439 | 0,442 |
| `t1_5_combined_lr` | 0,454 | 0,457 | 0,457 |
| `t1_5_stacking` | 0,436 | 0,492 | 0,499 |
| `t1_5_stacking_own_label` | 0,440 | 0,491 | 0,492 |

### Bảng 4. Kiểm định bootstrap ghép cặp (theo nhóm leakage, 2.000 lần)

| So sánh (A − B) | ΔMacro-F1 | 95% CI | p (A không tốt hơn) |
|---|---:|---|---:|
| `t1_5_stacking` − `t1_1_tfidf_title_br` | 0,044 | [0,033; 0,055] | 0,000 |
| `t1_1_tfidf_title_content_br` − `t1_1_tfidf_title_br` | 0,024 | [0,016; 0,032] | 0,000 |
| `t1_2_tfidf_chains` − `t1_1_tfidf_title_content_br` | -0,006 | [-0,014; 0,003] | 0,915 |
| `t1_5_combined_lr` − `t1_1_tfidf_title_content_br` | -0,022 | [-0,035; -0,010] | 1,000 |
| `t1_5_stacking` − `t1_5_combined_lr` | 0,042 | [0,031; 0,052] | 0,000 |
| `t1_5_stacking` − `t1_5_stacking_own_label` | 0,007 | [0,001; 0,014] | 0,006 |
| `t1_3_hand_catboost` − `t1_0_prior` | 0,291 | [0,279; 0,303] | 0,000 |

### Bảng 4b. Ablation theo từng nhãn (ΔF1, bootstrap ghép cặp theo nhóm leakage)

| Ablation (A − B) | Curiosity | Exaggeration | Emotional | Question | Misleading |
|---|---:|---:|---:|---:|---:|
| Thêm nội dung (`t1_1_tfidf_title_content_br` − `t1_1_tfidf_title_br`) | +0,021* | +0,022* | +0,030* | +0,014* | +0,034* |
| Logit mọi nhãn vs cùng nhãn (`t1_5_stacking` − `t1_5_stacking_own_label`) | +0,006 | +0,004 | +0,016* | 0,000 | +0,013 |

\* khoảng tin cậy 95% không chứa 0.

### Bảng 5. Mô hình tốt nhất theo từng nhãn

| Nhãn | Mô hình tốt nhất | F1 | Mô hình chung tốt nhất (`t1_5_stacking`) |
|---|---|---:|---:|
| Curiosity | `t1_5_stacking` | 0,565 | 0,565 |
| Exaggeration | `t1_5_stacking` | 0,508 | 0,508 |
| Emotional | `t1_5_stacking` | 0,517 | 0,517 |
| Question | `t1_5_stacking_own_label` | 0,698 | 0,697 |
| Misleading | `t1_5_stacking` | 0,208 | 0,208 |

Ràng buộc Detection–Type của `t1_5_stacking`: dự đoán có Type trên bài gold non-clickbait 0,134; không dự đoán Type nào trên bài gold clickbait 0,279; F1 của Detection suy ra từ Type 0,695.
