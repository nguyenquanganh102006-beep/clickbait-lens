# Mô hình phân loại kiểu clickbait đã chốt

**Ensemble PhoBERT-base-v2 + SigLIP-base, pha thứ hạng 50/50**, đạt **0,5372 Macro-F1 trên validation selection** và **0,5464 trên pseudo-test**. Đầu ra là năm nhãn nhị phân độc lập cho mỗi bài. Cả hai tập dùng nhãn tham chiếu pseudo.

## Mô hình và cách huấn luyện

1. Tách từ tiếng Việt bằng VnCoreNLP. PhoBERT đọc tiêu đề, 40 từ đầu và đoạn thân bài khớp từ vựng với tiêu đề nhất, với tổng giới hạn 192 token. Lấy trung bình các vector token hợp lệ.
2. SigLIP-base patch16-224 sinh embedding ảnh cố định. Chiếu xuống 128 chiều rồi nối với embedding văn bản. Đầu phân loại dự đoán năm điểm độc lập, qua sigmoid.
3. Huấn luyện hai bản với weighted BCE, mở tám lớp cuối PhoBERT, seed 42, batch 16, LR encoder 2e-5 và tối đa bốn epoch. Bản nhãn cứng dùng nhãn gốc, chọn epoch 3. Bản nhãn mềm giữ nhãn gốc và nội suy 35% về 0,5 cho 474 quyết định nhãn mà hai lượt gán trước đó bất đồng, chọn epoch 4. Cả hai checkpoint chọn trên calibration.
4. Với mỗi nhãn, đổi điểm từng checkpoint thành percentile so với 1.728 bài calibration, lấy trung bình 50/50 rồi áp ngưỡng riêng đã chọn ở calibration. Năm ngưỡng theo thứ tự bảng bên dưới là `0.753472`, `0.765625`, `0.861400`, `0.917245`, `0.900752`. Điểm cuối dùng các giá trị đầy đủ trong tệp khóa.

## Chỉ số bản đã chốt

| Chỉ số | Validation selection (2.478 bài) | Pseudo-test (4.207 bài) |
| --- | ---: | ---: |
| Macro-F1 | **0,5372** | **0,5464** |
| Micro-F1 | 0,5606 | 0,5696 |
| Khớp đủ năm nhãn | 59,60% | 59,38% |

| Nhãn | F1 validation | F1 pseudo-test | Precision test | Recall test | Số bài dương test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Curiosity gap | 0,5906 | 0,6135 | 0,5538 | 0,6876 | 861 |
| Exaggeration | 0,5565 | 0,5635 | 0,5069 | 0,6343 | 752 |
| Emotional bait | 0,5882 | 0,5947 | 0,5732 | 0,6179 | 513 |
| Question-based | 0,6857 | 0,6880 | 0,5541 | 0,9072 | 237 |
| Misleading presentation | 0,2649 | 0,2721 | 0,2051 | 0,4040 | 198 |

## So sánh trên cùng 2.478 bài validation selection

| Mô hình | Phương pháp | Macro-F1 |
| --- | --- | ---: |
| **PhoBERT + SigLIP ensemble** | **Pha percentile 50/50, nhãn cứng và mềm** | **0,5372** |
| PhoBERT + SigLIP | Fine-tune với nhãn mềm | 0,5328 |
| PhoBERT + SigLIP | Fine-tune, thêm đoạn dẫn chứng ở một phần lượt train | 0,5321 |
| PhoBERT + SigLIP | Fine-tune với nhãn cứng | 0,5320 |
| PhoBERT + MLP/TF-IDF | Ensemble chỉ văn bản, ngưỡng từ bootstrap calibration | 0,5316 |
| PhoBERT | Một cửa sổ, đối chứng lượt ba đoạn | 0,5309 |
| PhoBERT | Chỉ tiêu đề | 0,5220 |
| PhoBERT + SigLIP | Học thêm subtype misleading | 0,5197 |
| PhoBERT + SigLIP | Giảm trọng số mẫu âm dễ, gamma 1 | 0,5184 |
| PhoBERT | Ba đoạn, loss phụ chọn đoạn có dẫn chứng | 0,5132 |
| E5-small | Fine-tune cùng tác vụ phụ nhất quán tiêu đề–nội dung | 0,5069 |
| BamiBERT + SigLIP | Fine-tune, 384 token | 0,5062 |
| E5 MLP + TF-IDF | Ensemble gốc vòng tối ưu | 0,4947 |
| Linear SVM | TF-IDF tiêu đề/nội dung và đặc trưng bề mặt | 0,4938 |
| E5 MLP | BCE cộng soft macro-F1 | 0,4929 |
| mDeBERTa MNLI/XNLI | Fine-tune encoder đã học suy luận | 0,4902 |
| E5 k-NN | Dự đoán từ bài train gần nhất | 0,4319 |
| ExtraTrees | Đặc trưng embedding | 0,3902 |

## So sánh trên cùng 4.207 bài pseudo-test

| Mô hình | Phương pháp | Macro-F1 | Micro-F1 |
| --- | --- | ---: | ---: |
| **PhoBERT + SigLIP ensemble** | **Hai checkpoint seed 42, bản khóa** | **0,5464** | **0,5696** |
| T3.1c | MLP văn bản, trung bình ba seed | 0,4935 | 0,5274 |
| T3.5 | Đa phương thức, học chung Detection và Type, trung bình ba seed | 0,4815 | 0,5070 |
| T3.6 | Học chung và thêm ràng buộc logic, trung bình ba seed | 0,4785 | 0,5037 |
| T3.4b | Attention đa phương thức theo nhãn, trung bình ba seed | 0,4770 | 0,5064 |

Bản khóa cao hơn T3.1c **5,29 điểm phần trăm Macro-F1** trên pseudo-test. Đây là chênh lệch quan sát giữa một ensemble cùng seed và trung bình ba seed của baseline. Trên validation, chênh lệch so với checkpoint nhãn cứng là +0,0052, với khoảng bootstrap ghép cặp 95% theo nhóm từ −0,0024 đến +0,0127.

## Pilot trên 120 bài calibration có nhiều ca khó

| Cấu hình | Macro-F1 | F1 misleading |
| --- | ---: | ---: |
| PhoBERT + SigLIP ensemble | 0,5783 | 0,4375 |
| Qwen3-VL 2B Instruct, có ảnh | 0,3278 | 0,4419 |
| Qwen3-VL 2B Instruct, chỉ văn bản | 0,2409 | 0,2933 |

Mẫu pilot có 40 bài misleading, trong đó 10 bài thuộc nhóm ảnh–chữ lệch. Qwen có ảnh bắt đúng 19/40 và gán thừa 27, còn PhoBERT bắt đúng 14/40 và gán thừa 10.

Các tệp đối chiếu trong `results/` gồm `type-evidence-round-frozen.json`, `type-evidence-round-pseudo-test/metrics.json`, `type-evidence-round-pseudo-test/error_summary.json`, `type-vote-blend-v1/article_exact_match.json`, `advanced-type-test-pseudo/test_summary.csv`, `type-qwen-pilot-v1/summary.json` và `type-blend-phobert-v1/REPORT.md`.
