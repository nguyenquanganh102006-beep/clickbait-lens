### Bảng G1. Precision / Recall / F1 (macro) và accuracy theo mô hình (validation)

| Mô hình | Macro-P | Macro-R | Macro-F1 | Micro-F1 | Subset accuracy | Hamming ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `t1_0_prior` | 0,081 | 1,000 | 0,147 | 0,149 | 0,000 | 0,919 |
| `t1_1_tfidf_title_br` | 0,388 | 0,553 | 0,455 | 0,484 | 0,658 | 0,102 |
| `t1_1_tfidf_title_content_br` | 0,416 | 0,567 | 0,479 | 0,508 | 0,679 | 0,094 |
| `t1_2_tfidf_chains` | 0,406 | 0,572 | 0,474 | 0,502 | 0,688 | 0,097 |
| `t1_2_tfidf_label_powerset` | 0,385 | 0,554 | 0,450 | 0,466 | 0,604 | 0,108 |
| `t1_2_tfidf_ovr_svm` | 0,410 | 0,570 | 0,476 | 0,506 | 0,672 | 0,096 |
| `t1_3_hand_catboost` | 0,364 | 0,572 | 0,438 | 0,439 | 0,646 | 0,122 |
| `t1_3_hand_lr` | 0,351 | 0,559 | 0,428 | 0,431 | 0,649 | 0,123 |
| `t1_4_semantic_hand_catboost` | 0,391 | 0,621 | 0,476 | 0,493 | 0,650 | 0,109 |
| `t1_4_semantic_lr` | 0,387 | 0,533 | 0,442 | 0,449 | 0,634 | 0,110 |
| `t1_5_combined_lr` | 0,407 | 0,530 | 0,457 | 0,479 | 0,663 | 0,098 |
| `t1_5_stacking` | 0,431 | 0,598 | 0,499 | 0,519 | 0,695 | 0,092 |
| `t1_5_stacking_own_label` | 0,422 | 0,596 | 0,492 | 0,510 | 0,688 | 0,096 |

### Bảng G2. Từng nhãn của mô hình tốt nhất (`t1_5_stacking`)

| Nhãn | Ngưỡng | Số bài dương | Precision | Recall | F1 | Accuracy | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Curiosity | 0,71 | 1057 | 0,496 | 0,656 | 0,565 | 0,865 | 0,563 |
| Exaggeration | 0,75 | 828 | 0,450 | 0,583 | 0,508 | 0,882 | 0,488 |
| Emotional | 0,79 | 622 | 0,453 | 0,603 | 0,517 | 0,911 | 0,538 |
| Question | 0,83 | 397 | 0,598 | 0,836 | 0,697 | 0,964 | 0,582 |
| Misleading | 0,74 | 274 | 0,155 | 0,314 | 0,208 | 0,917 | 0,115 |

### Bảng G3. Leave-one-category-out (`category_normalized`, TF-IDF tiêu đề + nội dung + BR)

| Chuyên mục | Bài train bị bỏ | Bài val | AUPRC trong phân phối | AUPRC bỏ chuyên mục | Δ |
|---|---:|---:|---:|---:|---:|
| Thế giới | 1584 | 340 | 0,430 | 0,307 | -0,123 |
| Giải trí | 1365 | 275 | 0,438 | 0,384 | -0,054 |
| Kinh tế | 2135 | 467 | 0,251 | 0,199 | -0,052 |
| Giáo dục | 1241 | 264 | 0,281 | 0,252 | -0,029 |
| Thời sự | 1784 | 390 | 0,274 | 0,248 | -0,026 |
| Sức khỏe | 1412 | 305 | 0,330 | 0,315 | -0,015 |
| Công nghệ | 887 | 184 | 0,268 | 0,254 | -0,015 |
| Pháp luật | 1257 | 269 | 0,298 | 0,291 | -0,006 |
| Đời sống | 1710 | 400 | 0,313 | 0,310 | -0,003 |
| Thể thao | 1660 | 327 | 0,245 | 0,251 | 0,006 |

### Bảng G4. SHAP – 5 đặc trưng quan trọng nhất mỗi nhãn (`t1_3_hand_catboost`, validation)

| Nhãn | Đặc trưng (mean \|SHAP\|, chiều tác động) |
|---|---|
| Curiosity | `lex_curiosity` 0,47 ↑; `tc_title_lead_len_ratio` 0,41 ↑; `tc_title_in_lead` 0,41 ↓; `c_question_marks` 0,23 ↑; `t_upper_ratio` 0,18 ↓ |
| Exaggeration | `tc_title_lead_len_ratio` 0,40 ↑; `tc_title_in_lead` 0,35 ↓; `t_quotes` 0,23 ↑; `t_upper_ratio` 0,20 ↓; `tc_title_in_body` 0,19 ↓ |
| Emotional | `c_emotional_per_1k` 0,46 ↑; `tc_title_lead_len_ratio` 0,34 ↑; `tc_title_in_lead` 0,34 ↓; `t_upper_ratio` 0,33 ↓; `lex_emotional` 0,26 ↑ |
| Question | `t_question_mark` 1,93 ↑; `lex_question` 0,70 ↑; `t_ends_question` 0,29 ↑; `c_question_marks` 0,27 ↑; `tc_title_in_lead` 0,22 ↓ |
| Misleading | `tc_title_in_lead` 0,20 ↓; `c_log_words` 0,15 ↑; `tc_title_lead_len_ratio` 0,14 ↑; `t_upper_ratio` 0,13 ↓; `t_avg_word_len` 0,12 ↓ |

↑: giá trị đặc trưng càng lớn càng đẩy xác suất nhãn lên (Spearman giá trị–SHAP > 0).

### Bảng G5. Giải thích một bài cụ thể: bài dương đúng tự tin nhất của mỗi nhãn

| Nhãn | Bài | Xác suất | Đóng góp lớn nhất (giá trị đặc trưng → SHAP log-odds) |
|---|---|---:|---|
| Curiosity | `tuan_mt_d4c3ad554631b9888a73` | 0,98 | `lex_curiosity`=7,18 → +1,83; `t_upper_ratio`=-1,01 → +0,46; `c_question_marks`=1,28 → +0,43; `tc_title_lead_len_ratio`=0,68 → +0,35 |
| Exaggeration | `tuan_mt_3a3d903277ff9be02ea8` | 0,97 | `t_upper_ratio`=-1,27 → +0,56; `tc_title_in_body`=-2,46 → +0,54; `t_quotes`=1,75 → +0,39; `tc_title_lead_len_ratio`=1,72 → +0,39 |
| Emotional | `tuan_mt_19dbe7d97045d3829ede` | 0,99 | `lex_emotional`=7,30 → +1,30; `c_emotional_per_1k`=5,56 → +0,80; `t_upper_ratio`=-1,07 → +0,53; `lex_curiosity`=7,18 → +0,45 |
| Question | `tuan_mt_a9a9b5615d7ba6c6567a` | 0,99 | `t_question_mark`=3,46 → +3,06; `t_ends_question`=3,64 → +0,61; `tc_title_in_body`=-2,00 → +0,52; `tc_title_lead_len_ratio`=2,05 → +0,50 |
| Misleading | `tuan_mt_77841648a5a161bfae02` | 0,87 | `t_upper_ratio`=-1,05 → +0,29; `lex_curiosity`=4,67 → +0,24; `tc_title_in_body`=-1,60 → +0,24; `tc_title_lead_len_ratio`=0,53 → +0,24 |

### Bảng G6. Lỗi của `t1_5_stacking` theo pipeline gán nhãn gold (validation)

| Pipeline | Bài | Tỉ lệ dương gold | Tỉ lệ dương dự đoán | FP | FN | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| `multimodal-fast-v1-single-pass` | 3193 | 0,153 | 0,225 | 1957 | 810 | 0,521 |
| `multimodal-v4.1-reference-consensus` | 2832 | 0,026 | 0,039 | 357 | 185 | 0,346 |
| `codex_direct_one_pass_source_verified_v1` | 1708 | 0,040 | 0,027 | 98 | 205 | 0,317 |
