# Báo cáo Giai đoạn 5 – Xây dựng mô hình: Title–Image Consistency (Nhánh 3) – lần chạy `data_v2.csv`

Giai đoạn 6 (đánh giá, phân tích) nằm ở file riêng: `REPORT_branch3_title_image_phase6_evaluation_v2.md`.

## Tóm tắt

- Lần chạy này đọc `data_v2.csv` (55.562 dòng). Chỉ 28.042 bài nằm trong 3 file split nên mới được dùng; sau khi lọc trùng tiêu đề, số dòng và phân bố nhãn của train/validation/test **trùng hoàn toàn** với lần chạy trên `data_v1.csv`.
- Mô hình giữ nguyên: embedding CLIP đóng băng (ảnh và tiêu đề tiếng Việt chung một không gian), cache một lần rồi huấn luyện các mô hình nhẹ.
- Có 5 mô hình chính: chỉ cosine (LR), 9 đặc trưng khớp (LR, HistGB), thêm caption (T1.2), fusion MLP trên vector ghép cặp; cộng 3 ablation (chỉ tiêu đề ×2, chỉ ảnh) để phát hiện học tắt.
- Ngưỡng hai lớp hiếm được hiệu chỉnh bằng bias log-xác suất trên validation; báo cáo cả bản raw và tuned.
- Tương ứng C2.1 (similarity) và C2.2 (frozen embedding + MLP) của kế hoạch.

## 1. Bài toán, dữ liệu và thiết lập chung

**Bài toán.** Phân loại cặp (tiêu đề, ảnh đại diện) thành `consistent`, `inconsistent` hoặc `insufficient_evidence`. Nhãn là cột `consistency_ti`, do người gán (human annotated). Theo kế hoạch, ảnh có similarity thấp không đồng nghĩa với Inconsistent; cần phân biệt ảnh không liên quan, ảnh mâu thuẫn và ảnh không đủ bằng chứng.

**Dữ liệu.** `data_v2.csv`: 55.562 dòng, `article_id` duy nhất, đủ 27 cột cần dùng. Nhãn thô: Consistent 53.847, Inconsistent 631, Insufficient Evidence 480, Not Available 121, thiếu nhãn 483; còn 54.792 dòng có nhãn hợp lệ. Đầu vào mô hình chỉ gồm `title`, ảnh, `lead` và `image_caption` (caption chỉ dùng chẩn đoán); không dùng `source`, `category`, `label_provider` hay các cột `annotation_*`.

**Split.** Cột `split` trong file dữ liệu trống, nên split lấy từ 3 file `train/validation/test.csv`. Trong 54.792 dòng có nhãn, 26.750 dòng không nằm trong 3 file split nên không được dùng; còn lại 28.042 dòng (train 19.629, validation 4.206, test 4.207 trước khi lọc trùng).

| Kiểm tra rò rỉ (số nhóm nằm ở nhiều hơn một split) | Kết quả |
| --- | --- |
| `leakage_group_id` | 0 / 27.729 |
| `duplicate_group_id` | 0 / 27.910 |
| `text_group_id` | 0 / 27.990 |
| `image_group_id` | 0 / 27.962 |
| `title_group_id` | 38 / 27.133 |

547 dòng thuộc 38 nhóm tiêu đề trùng bị bỏ khỏi split thấp hơn (train: 444 Consistent + 6 Insufficient; validation: 97 Consistent), không mất mẫu hiếm nào ở validation hay test.

| Lớp | Train | Validation | Test | Tỷ lệ |
| --- | --- | --- | --- | --- |
| consistent | 18.829 | 4.033 | 4.131 | 98,2% |
| inconsistent | 156 | 33 | 33 | 0,8% |
| insufficient_evidence | 194 | 43 | 43 | 1,0% |
| Tổng | 19.179 | 4.109 | 4.207 | 100% |

**Ảnh.** 133.614 file ảnh; 100% dòng ở mọi split và mọi lớp có ảnh, 0 ảnh lỗi khi mã hóa. Baseline luôn đoán Consistent đạt accuracy 98,2% nhưng macro-F1 chỉ 0,330, nên accuracy không được dùng làm chỉ số chính.

## 2. Giai đoạn 5 – Xây dựng mô hình

### 2.1 Nguyên tắc thiết kế

Train chỉ có 156 Inconsistent và 194 Insufficient. Ở nhánh Title–Content, các lần fine-tune cả Transformer với cỡ mẫu tương tự đều sụp về dự đoán toàn Consistent, nên ở nhiệm vụ này chọn **encoder đóng băng + đầu phân loại nhẹ**: mã hóa ảnh và tiêu đề một lần, lưu cache, rồi huấn luyện nhiều mô hình trong vài giây mỗi mô hình. Cách này khớp hướng 1 và 2 của kế hoạch.

### 2.2 Biểu diễn ảnh và tiêu đề

- **Ảnh:** `clip-ViT-B-32` (vector 512 chiều, chuẩn hóa L2). Ảnh thu nhỏ tối đa 512 px, chuyển RGB; ảnh lỗi thay bằng ảnh trắng (thực tế 0 ảnh lỗi).
- **Văn bản:** `sentence-transformers/clip-ViT-B-32-multilingual-v1`, bộ mã hóa đa ngữ (có tiếng Việt) huấn luyện để nằm cùng không gian với bộ mã hóa ảnh CLIP. Mã hóa `title`, `lead`, `image_caption`; `lead` hoặc caption trống thay bằng tiêu đề.
- **Thời gian:** mã hóa train 708 giây, validation 150 giây, test 152 giây (khoảng 17 phút trên GPU Kaggle). Bước dò và kiểm tra file ảnh mất khoảng 45 phút ở lần chạy này. Kết quả lưu thành `clip_tr.npz`, `clip_va.npz`, `clip_te.npz` để lần sau chạy tức thì.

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
- **MLP:** AdamW, learning rate 1e-3, weight decay 1e-3, batch 256, 30 epoch; chọn epoch theo macro-F1 cộng 0,05 × AUC gộp trên validation (AUC đưa vào để bớt nhiễu khi chỉ có 76 mẫu hiếm).
- **Ngưỡng:** cộng bias vào log-xác suất hai lớp hiếm, tìm trên lưới −6…+6 (bước 0,25) để tối đa macro-F1 trên validation. Mọi kết quả báo cáo cả bản `raw` (argmax) và `tuned`. Test chỉ chấm một lần.

### 2.6 Kết quả huấn luyện (macro-F1)

| Mô hình | Val raw | Val tuned | Test raw | Test tuned | Bias (Inc, Ins) |
| --- | --- | --- | --- | --- | --- |
| T1.1 đặc trưng khớp + LR | 0,206 | 0,375 | 0,205 | 0,334 | −1,00; −1,25 |
| T1.1 đặc trưng khớp + HistGB | 0,330 | 0,368 | 0,330 | 0,353 | +1,50; +1,25 |
| T1.1 chỉ cos(tiêu đề, ảnh) + LR | 0,240 | 0,331 | 0,243 | 0,326 | −6,00; −0,75 |
| T1.2 + cos(caption, ảnh) + LR | 0,210 | 0,369 | 0,208 | 0,334 | −1,00; −1,25 |
| T1.3 fusion CLIP + MLP | 0,368 | 0,371 | 0,342 | 0,343 | −0,25; +0,50 |
| Ablation: chỉ tiêu đề (TF-IDF + LR) | 0,336 | 0,371 | 0,343 | 0,358 | +0,25; +0,75 |
| Ablation: chỉ tiêu đề (CLIP-text + LR) | 0,297 | 0,335 | 0,299 | 0,333 | −3,25; −4,50 |
| Ablation: chỉ ảnh (CLIP-img + LR) | 0,325 | 0,369 | 0,319 | 0,354 | −6,00; −4,25 |

Hai mô hình (chỉ cosine, chỉ ảnh) chọn bias chạm biên −6 của lưới, nên ngưỡng tối ưu có thể nằm ngoài lưới. Baseline C0 đạt 0,330 trên cả hai tập.

### 2.7 Đối chiếu với kế hoạch thí nghiệm

| Mã kế hoạch | Nội dung | Mô hình tương ứng |
| --- | --- | --- |
| C2.1 | CLIP + Similarity | T1.1a, T1.1b, T1.2 (multilingual CLIP) |
| C2.2 | Frozen Embeddings + MLP | T1.3 |

Rank/margin so với 50 cặp âm ngẫu nhiên là một dạng negative sampling dùng để chuẩn hóa điểm.
