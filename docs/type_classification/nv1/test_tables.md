# NV1 trên tập test (dataset v2.0, nhãn AI)

Chấm một lần 7.893 bài test, mô hình và ngưỡng giữ nguyên như khi chấm validation (chọn trên OOF của train). Khoảng tin cậy 95%: bootstrap theo nhóm leakage, 1.000 lần.

### Bảng T1. 14 cấu hình: validation và test

| Mô hình | Macro-F1 val | Macro-F1 test [95% CI] | Micro-F1 test | Hamming test | Exact match test | Macro AUPRC test |
|---|---:|---:|---:|---:|---:|---:|
| Stacking chỉ logit cùng nhãn | 0,492 | 0,499 [0,485; 0,513] | 0,522 | 0,093 | 0,693 | 0,469 |
| Stacking (T1.5) | 0,499 | 0,499 [0,484; 0,513] | 0,523 | 0,091 | 0,698 | 0,467 |
| Embedding + thủ công, CatBoost | 0,476 | 0,484 [0,470; 0,497] | 0,494 | 0,109 | 0,654 | 0,457 |
| Ghép tất cả + LR (plan) | 0,457 | 0,478 [0,463; 0,491] | 0,498 | 0,095 | 0,670 | 0,440 |
| TF-IDF tiêu đề + nội dung, BR | 0,479 | 0,476 [0,461; 0,490] | 0,507 | 0,093 | 0,681 | 0,439 |
| OvR SVM | 0,476 | 0,473 [0,458; 0,487] | 0,503 | 0,096 | 0,673 | 0,437 |
| Classifier Chains | 0,474 | 0,467 [0,453; 0,481] | 0,498 | 0,098 | 0,691 | 0,435 |
| Embedding + LR | 0,442 | 0,457 [0,443; 0,471] | 0,466 | 0,106 | 0,647 | 0,416 |
| TF-IDF tiêu đề, BR (baseline) | 0,455 | 0,456 [0,443; 0,470] | 0,486 | 0,102 | 0,659 | 0,415 |
| 33 thủ công + CatBoost | 0,438 | 0,445 [0,431; 0,459] | 0,443 | 0,122 | 0,648 | 0,400 |
| Label Powerset | 0,450 | 0,444 [0,431; 0,458] | 0,462 | 0,108 | 0,606 | 0,402 |
| 33 thủ công + LR | 0,428 | 0,440 [0,426; 0,454] | 0,440 | 0,121 | 0,653 | 0,371 |
| Mốc: chỉ biết tên báo | 0,258 | 0,258 [0,248; 0,268] | 0,275 | 0,302 | 0,450 | 0,163 |
| Mốc: đoán theo tỉ lệ | 0,147 | 0,147 [0,142; 0,153] | 0,149 | 0,919 | 0,000 | 0,081 |

### Bảng T2. Stacking từng nhãn trên test

| Nhãn | Ngưỡng | Bài dương | Precision | Recall | F1 test | F1 val | AUPRC test |
|---|---:|---:|---:|---:|---:|---:|---:|
| Curiosity | 0,71 | 1057 | 0,495 | 0,665 | 0,568 | 0,565 | 0,573 |
| Exaggeration | 0,75 | 828 | 0,457 | 0,568 | 0,506 | 0,508 | 0,482 |
| Emotional | 0,79 | 622 | 0,453 | 0,592 | 0,513 | 0,517 | 0,548 |
| Question | 0,83 | 397 | 0,615 | 0,907 | 0,733 | 0,697 | 0,623 |
| Misleading | 0,74 | 274 | 0,133 | 0,248 | 0,173 | 0,208 | 0,107 |

Ràng buộc Detection–Type trên test: F1 0,705; 13,1% bài không clickbait bị gán Type; 26,7% bài clickbait không có Type nào.

### Bảng T3. Kiểm định bootstrap ghép cặp trên test (theo nhóm, 2.000 lần)

| So sánh (A − B) | ΔMacro-F1 test | 95% CI | p (A không tốt hơn) | Chênh điểm val |
|---|---:|---|---:|---:|
| Stacking (T1.5) − TF-IDF tiêu đề, BR (baseline) | 0,042 | [0,032; 0,054] | < 0,001 | 0,044 |
| TF-IDF tiêu đề + nội dung, BR − TF-IDF tiêu đề, BR (baseline) | 0,019 | [0,011; 0,027] | < 0,001 | 0,024 |
| Stacking (T1.5) − Ghép tất cả + LR (plan) | 0,021 | [0,012; 0,031] | < 0,001 | 0,042 |
| Ghép tất cả + LR (plan) − TF-IDF tiêu đề + nội dung, BR | 0,002 | [−0,011; 0,014] | 0,370 | −0,022 |
| Stacking (T1.5) − Stacking chỉ logit cùng nhãn | 0,000 | [−0,006; 0,005] | 0,553 | 0,008 |
| Classifier Chains − TF-IDF tiêu đề + nội dung, BR | −0,008 | [−0,016; 0,000] | 0,981 | −0,006 |
| 33 thủ công + CatBoost − Mốc: đoán theo tỉ lệ | 0,298 | [0,286; 0,310] | < 0,001 | 0,291 |

### Bảng T4. So với NV2 trên cùng tập test

NV1 chọn ngưỡng trên OOF của train; NV2 chọn ngưỡng trên validation. Cùng file nhãn, cùng split.

| Mô hình | Macro-F1 | Micro-F1 | Hamming | Exact match | Macro AP | AP Curiosity | AP Exaggeration | AP Emotional | AP Question | AP Misleading |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NV1 Stacking | 0,499 | 0,523 | 0,091 | 0,698 | 0,467 | 0,573 | 0,482 | 0,548 | 0,623 | 0,107 |
| NV2 T2.2 PhoBERT fine-tune + BCE (3 seed) | 0,527 | 0,546 | 0,085 | 0,706 | 0,522 | 0,637 | 0,529 | 0,595 | 0,691 | 0,160 |
| NV2 T2.4 PhoBERT + Focal | 0,530 | 0,559 | 0,081 | 0,710 | 0,531 | 0,638 | 0,543 | 0,606 | 0,693 | 0,173 |

Chênh Macro AP (NV2 PhoBERT 3 seed − NV1 Stacking) trên test: 0,056.
