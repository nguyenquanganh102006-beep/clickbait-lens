# Báo cáo Giai đoạn 5 – Xây dựng mô hình: Title–Image Consistency (Nhánh 3) – lần chạy `data_v2.csv` (split `new_splits`)

Giai đoạn 6 (đánh giá, phân tích) nằm ở file riêng: `REPORT_branch3_title_image_phase6_evaluation_v2.md`.

## Tóm tắt

- Lần chạy này đọc `data_v2.csv` (55.562 dòng) và lấy split từ 3 file trong thư mục `new_splits`. Có 52.620 bài nằm trong 3 file split nên được dùng (2.172 bài có nhãn nhưng không nằm trong split bị loại). Sau khi lọc trùng tiêu đề còn train 36.378, validation 7.788, test 7.893 bài; gần gấp đôi lần chạy trước (28.042 bài, train 19.179).
- Mô hình giữ nguyên: embedding CLIP đóng băng (ảnh và tiêu đề tiếng Việt chung một không gian), cache một lần rồi huấn luyện các mô hình nhẹ.
- Có 5 mô hình chính: chỉ cosine (LR), 9 đặc trưng khớp (LR, HistGB), thêm caption (T1.2), fusion MLP trên vector ghép cặp; cộng 3 ablation (chỉ tiêu đề ×2, chỉ ảnh) để phát hiện học tắt.
- Ngưỡng hai lớp hiếm được hiệu chỉnh bằng bias log-xác suất trên validation; báo cáo cả bản raw và tuned.
- Tương ứng C2.1 (similarity) và C2.2 (frozen embedding + MLP) của kế hoạch.

## 1. Bài toán, dữ liệu và thiết lập chung

**Bài toán.** Phân loại cặp (tiêu đề, ảnh đại diện) thành `consistent`, `inconsistent` hoặc `insufficient_evidence`. Nhãn là cột `consistency_ti`, do người gán (human annotated); cột `human_review_status` ở lần chạy này đều là `pending` ở cả ba split. Theo kế hoạch, ảnh có similarity thấp không đồng nghĩa với Inconsistent; cần phân biệt ảnh không liên quan, ảnh mâu thuẫn và ảnh không đủ bằng chứng.

**Dữ liệu.** `data_v2.csv`: 55.562 dòng, `article_id` duy nhất, không thiếu cột nào trong danh sách cần dùng. Nhãn thô: Consistent 53.847, Inconsistent 631, Insufficient Evidence 480, Not Available 121, thiếu nhãn 483. Sau khi áp `label_mask_json` (bỏ dòng bị đánh dấu không hợp lệ cho `consistency_ti`) và bỏ nhãn thiếu hoặc Not Available còn 54.792 dòng có nhãn hợp lệ. Đầu vào mô hình chỉ gồm `title`, ảnh, `lead` và `image_caption` (caption chỉ dùng chẩn đoán). `source`, `category`, `published_time` chỉ dùng cho phân tích cross-domain; lý do trong `annotation_grounded_json` chỉ dùng để xem mẫu và tạo bản audit, không làm đặc trưng.

**Split.** Cột `split` trong file dữ liệu trống, nên split lấy từ 3 file `train/validation/test.csv` trong `new_splits`. Trong 54.792 dòng có nhãn, 2.172 dòng không nằm trong 3 file split nên không được dùng; còn lại 52.620 dòng (train 36.834, validation 7.893, test 7.893 trước khi lọc trùng).

| Kiểm tra rò rỉ (số nhóm nằm ở nhiều hơn một split) | Kết quả |
| --- | --- |
| `leakage_group_id` | 0 / 52.183 |
| `duplicate_group_id` | 0 / 52.397 |
| `text_group_id` | 0 / 52.559 |
| `image_group_id` | 0 / 52.458 |
| `title_group_id` | 53 / 51.652 |

561 dòng thuộc 53 nhóm tiêu đề trùng bị bỏ khỏi split thấp hơn (train: 449 Consistent + 1 Inconsistent + 6 Insufficient; validation: 104 Consistent + 1 Insufficient). Test không mất mẫu nào; validation mất 1 mẫu Insufficient, train mất 7 mẫu hiếm.

| Lớp | Train | Validation | Test | Tỷ lệ |
| --- | --- | --- | --- | --- |
| consistent | 35.853 | 7.675 | 7.779 | 98,6% |
| inconsistent | 321 | 69 | 69 | 0,9% |
| insufficient_evidence | 204 | 44 | 45 | 0,6% |
| Tổng | 36.378 | 7.788 | 7.893 | 100% |

**Ảnh.** 133.614 file ảnh; 100% dòng ở mọi split và mọi lớp có ảnh, 0 ảnh lỗi khi mã hóa. Baseline luôn đoán Consistent đạt accuracy 98,6% nhưng macro-F1 chỉ 0,331, nên accuracy không được dùng làm chỉ số chính.

## 2. Giai đoạn 5 – Xây dựng mô hình

### 2.1 Nguyên tắc thiết kế

Train có 321 Inconsistent và 204 Insufficient. Ở nhánh Title–Content, các lần fine-tune cả Transformer với cỡ mẫu tương tự đều sụp về dự đoán toàn Consistent, nên ở nhiệm vụ này chọn **encoder đóng băng + đầu phân loại nhẹ**: mã hóa ảnh và tiêu đề một lần, lưu cache, rồi huấn luyện nhiều mô hình trong vài giây mỗi mô hình. Cách này khớp hướng 1 và 2 của kế hoạch.

### 2.2 Biểu diễn ảnh và tiêu đề

- **Ảnh:** `clip-ViT-B-32` (vector 512 chiều, chuẩn hóa L2). Ảnh thu nhỏ tối đa 512 px, chuyển RGB; ảnh lỗi thay bằng ảnh trắng (thực tế 0 ảnh lỗi).
- **Văn bản:** `sentence-transformers/clip-ViT-B-32-multilingual-v1`, bộ mã hóa đa ngữ (có tiếng Việt) huấn luyện để nằm cùng không gian với bộ mã hóa ảnh CLIP. Mã hóa `title`, `lead`, `image_caption`; `lead` hoặc caption trống thay bằng tiêu đề.
- **Thời gian:** mã hóa train 1.127 giây, validation 237 giây, test 241 giây (khoảng 27 phút trên GPU Kaggle). Bước dò và kiểm tra file ảnh mất khoảng 50 phút ở lần chạy này. Kết quả lưu thành `clip_tr.npz`, `clip_va.npz`, `clip_te.npz` để lần sau chạy tức thì (cache chỉ dùng lại khi danh sách `article_id` khớp từng dòng).

### 2.3 Đặc trưng khớp tiêu đề–ảnh

Cosine CLIP có thang đo khác nhau theo từng ảnh và từng tiêu đề, nên ngoài cosine thô còn dùng điểm khớp **so với 50 cặp âm ngẫu nhiên** lấy trong cùng split (không dùng nhãn để chọn).

| Đặc trưng | Ý nghĩa |
| --- | --- |
| `cos_title_img` | Cosine giữa embedding tiêu đề và ảnh |
| `rank_img2title` | Tỷ lệ trong 50 tiêu đề ngẫu nhiên mà ảnh khớp kém hơn tiêu đề thật |
| `margin_img2title` | Cosine thật trừ trung bình cosine với 50 tiêu đề ngẫu nhiên |
| `rank_title2img`, `margin_title2img` | Tương tự theo chiều ngược: một tiêu đề so với 50 ảnh ngẫu nhiên |
| `cos_lead_img` | Cosine giữa `lead` và ảnh |
| `title_words`, `title_has_digit`, `title_has_question` | Độ dài tiêu đề, có chữ số, có dấu hỏi |
| `cos_caption_img` | Chỉ dùng ở T1.2; caption trống thay bằng tiêu đề |

### 2.4 Các mô hình

| Mã | Ứng với kế hoạch | Mô hình | Chi tiết |
| --- | --- | --- | --- |
| C0 | – | Majority | Luôn dự đoán Consistent |
| T1.1a | C2.1 | cos(tiêu đề, ảnh) + LR | Một đặc trưng; chuẩn hóa + LR cân bằng lớp |
| T1.1b | C2.1 | 9 đặc trưng khớp + LR | C = 1, class_weight balanced, 3000 vòng |
| T1.1b | C2.1 | 9 đặc trưng khớp + HistGB | Độ sâu 3, learning rate 0,05, 250 vòng, L2 = 1, sample weight theo lớp |
| T1.2 | C2.1 | T1.1b + cos(caption, ảnh) + LR | Chỉ để chẩn đoán |
| T1.3 | C2.2 | Fusion CLIP embedding + MLP | Vector [t; i; \|t−i\|; t·i] (2.048 chiều) + 9 đặc trưng chuẩn hóa; Dropout 0,1, Linear 512, GELU, Dropout 0,3, Linear 3 |
| Ablation | – | Chỉ tiêu đề (TF-IDF 1–2-gram + LR) | Tối đa 100.000 đặc trưng, min_df 2; không nhìn ảnh |
| Ablation | – | Chỉ tiêu đề (CLIP-text + LR) | C = 0,1; không nhìn ảnh |
| Ablation | – | Chỉ ảnh (CLIP-img + LR) | C = 0,1; không nhìn tiêu đề |

### 2.5 Huấn luyện và hiệu chỉnh ngưỡng

- **Trọng số lớp:** loss hoặc sample weight bằng (N / (3·n_c))^0,5 cho mỗi lớp; đầu LR dùng class_weight balanced.
- **MLP:** AdamW, learning rate 1e-3, weight decay 1e-3, batch 256, 30 epoch; chọn epoch theo macro-F1 cộng 0,05 × AUC gộp trên validation (AUC đưa vào để bớt nhiễu khi chỉ có 113 mẫu hiếm).
- **Ngưỡng:** cộng bias vào log-xác suất hai lớp hiếm, tìm trên lưới −6…+6 (bước 0,25) để tối đa macro-F1 trên validation. Mọi kết quả báo cáo cả bản `raw` (argmax) và `tuned`. Test chỉ chấm một lần.
- **Seed:** 42 cho mọi mô hình; mỗi mô hình huấn luyện một lần.

### 2.6 Kết quả huấn luyện (macro-F1)

| Mô hình | Val raw | Val tuned | Test raw | Test tuned | Bias (Inc, Ins) |
| --- | --- | --- | --- | --- | --- |
| T1.1 đặc trưng khớp + LR | 0,212 | 0,360 | 0,207 | 0,334 | −0,50; −1,75 |
| T1.1 đặc trưng khớp + HistGB | 0,331 | 0,360 | 0,331 | 0,336 | +1,50; +1,25 |
| T1.1 chỉ cos(tiêu đề, ảnh) + LR | 0,237 | 0,334 | 0,236 | 0,335 | −6,00; −1,00 |
| T1.2 + cos(caption, ảnh) + LR | 0,213 | 0,361 | 0,206 | 0,334 | −0,50; −1,75 |
| T1.3 fusion CLIP + MLP | 0,388 | 0,388 | 0,370 | 0,356 | 0,00; −0,25 |
| Ablation: chỉ tiêu đề (TF-IDF + LR) | 0,352 | 0,357 | 0,350 | 0,348 | 0,00; +0,50 |
| Ablation: chỉ tiêu đề (CLIP-text + LR) | 0,283 | 0,350 | 0,282 | 0,332 | −4,00; −5,25 |
| Ablation: chỉ ảnh (CLIP-img + LR) | 0,297 | 0,362 | 0,293 | 0,343 | −3,75; −6,00 |

Hai mô hình (chỉ cosine ở lớp Inconsistent, chỉ ảnh ở lớp Insufficient) chọn bias chạm biên −6 của lưới, và CLIP-text chọn −5,25, nên ngưỡng tối ưu có thể nằm ngoài lưới. Baseline C0 đạt 0,331 trên cả hai tập. Ở fusion MLP, bản tuned và raw bằng nhau trên validation (0,388) nhưng trên test bản tuned thấp hơn raw (0,356 so với 0,370).

### 2.7 Đối chiếu với kế hoạch thí nghiệm

| Mã kế hoạch | Nội dung | Mô hình tương ứng |
| --- | --- | --- |
| C2.1 | CLIP + Similarity | T1.1a, T1.1b, T1.2 (multilingual CLIP) |
| C2.2 | Frozen Embeddings + MLP | T1.3 |

Rank/margin so với 50 cặp âm ngẫu nhiên là một dạng negative sampling dùng để chuẩn hóa điểm.
