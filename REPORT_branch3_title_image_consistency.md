# Báo cáo sơ bộ – Title–Image Consistency (GĐ5–GĐ6)

Dec 1, 2026

## Tóm tắt

Chưa có mô hình nào nhận diện được hai lớp hiếm đáng tin cậy: macro-F1 tốt nhất trên test là 0,358 so với baseline "luôn đoán Consistent" là 0,330, và khoảng tin cậy chỉ chớm vượt baseline.

- **Có tín hiệu nhưng yếu:** AUC khi gộp hai lớp hiếm thành "có vấn đề" đạt 0,59–0,63 (ngẫu nhiên = 0,5); AP gấp 1,4–2,1 lần tỷ lệ nền 1,8%. Mức này tương tự nhánh Title–Content.
- **Chưa chứng minh được mô hình đối chiếu tiêu đề với ảnh:** mô hình chỉ nhìn ảnh có AUC Insufficient 0,713, bằng đúng mô hình ghép cặp tiêu đề–ảnh (0,713); mô hình chỉ nhìn tiêu đề đạt macro-F1 0,358, bằng mô hình chỉ nhìn ảnh.
- **Có tín hiệu khớp thật nhưng nhỏ:** cặp tiêu đề–ảnh của mẫu hiếm có điểm khớp CLIP thấp hơn (cosine trung bình 0,244–0,255 so với 0,262 của Consistent, độ lệch chuẩn ~0,036).
- **Rất ít mẫu hiếm:** toàn bộ dữ liệu chỉ có 222 Inconsistent và 286 Insufficient; test và validation mỗi tập 76 mẫu hiếm, nên chênh lệch dưới ~0,03 macro-F1 giữa các mô hình không có ý nghĩa thống kê.

## Bài toán và dữ liệu

Bài toán là phân loại cặp (tiêu đề, ảnh đại diện) thành `consistent`, `inconsistent` hoặc `insufficient_evidence`; nhãn là cột `consistency_ti`, do LLM (gemini-3.1-flash-lite, hai lượt đánh giá mù) gán. Toàn bộ bài còn `human_review_status = pending`. Dữ liệu dùng là `data/data.csv` (28.042 bài, đã gán nhãn).

| Lớp | Train | Validation | Test | Tỷ lệ |
| --- | --- | --- | --- | --- |
| consistent | 18.829 | 4.033 | 4.131 | 98,2% |
| inconsistent | 156 | 33 | 33 | 0,8% |
| insufficient_evidence | 194 | 43 | 43 | 1,0% |
| Tổng | 19.179 | 4.109 | 4.207 | 100% |

- Toàn bộ dữ liệu chỉ có 222 Inconsistent và 286 Insufficient. Baseline luôn đoán Consistent đã đạt accuracy 98,2% nhưng macro-F1 chỉ 0,330, nên accuracy không được dùng làm chỉ số chính.
- Cột `split` trong `data.csv` trống, nên split lấy từ 3 file `train/validation/test.csv` (id khớp 100%, 28.042 bài).
- Kiểm tra rò rỉ qua `leakage_group_id`, `duplicate_group_id`, `text_group_id`, `image_group_id`: không nhóm nào nằm ở hai split. `title_group_id` có 38 nhóm trùng giữa các split; 547 dòng đã bị bỏ khỏi split thấp hơn (train: 444 Consistent, 6 Insufficient; validation: 97 Consistent). Không mất mẫu hiếm nào ở validation hay test.
- Ảnh: tìm thấy 133.614 file ảnh; 100% dòng có file ảnh, không ảnh nào lỗi khi mã hóa.
- Đầu vào mô hình chỉ gồm `title`, ảnh, `lead` và `image_caption` (caption chỉ dùng chẩn đoán). Không dùng `source`, `category`, `label_provider` hay các cột `annotation_*`.

## Phương pháp

Nhóm không fine-tune mô hình lớn (bài học từ Title–Content: fine-tune với vài trăm mẫu hiếm dễ sụp về một lớp). Thay vào đó, ảnh và tiêu đề được mã hóa một lần bằng CLIP đóng băng, rồi huấn luyện các mô hình nhẹ trên embedding. Ảnh dùng `clip-ViT-B-32`; văn bản tiếng Việt dùng `clip-ViT-B-32-multilingual-v1` (cùng không gian vector với ảnh). Mã hóa đủ ba tập mất khoảng 8 phút trên GPU và được lưu cache.

| Mã | Mô hình | Ý tưởng |
| --- | --- | --- |
| C0 | Majority | Luôn dự đoán Consistent |
| T1.1a | cos(tiêu đề, ảnh) + LR | Một đặc trưng: cosine CLIP |
| T1.1b | 9 đặc trưng khớp + LR / HistGB | cosine, rank và margin so với 50 cặp ngẫu nhiên (cả hai chiều), cosine lead–ảnh, độ dài tiêu đề, có số, có dấu hỏi |
| T1.2 | T1.1b + cos(caption, ảnh) + LR | Chỉ để chẩn đoán vì caption thường trống hoặc trùng tiêu đề |
| T1.3 | Fusion CLIP embedding + MLP | Vector [t; i; \|t−i\|; t·i] ghép với đặc trưng khớp |
| Ablation | Chỉ tiêu đề (TF-IDF + LR; CLIP-text + LR) | Không nhìn ảnh |
| Ablation | Chỉ ảnh (CLIP-img + LR) | Không nhìn tiêu đề |

Hai ablation dùng để phát hiện "học tắt": nếu chỉ nhìn một phía mà đã bằng hoặc hơn mô hình ghép cặp thì mô hình chưa thực sự đối chiếu tiêu đề với ảnh.

**Thiết lập đánh giá**

- Loss hoặc sample weight theo trọng số lớp; chọn epoch của MLP theo macro-F1 cộng AUC gộp trên validation.
- Ngưỡng: cộng bias vào log-xác suất hai lớp hiếm, tìm trên lưới −6…+6 để tối đa macro-F1 trên validation. Báo cáo cả bản `raw` (argmax) lẫn `tuned`.
- Chỉ số: macro-F1 và F1 từng lớp kèm khoảng tin cậy bootstrap 95%; AUC và AP không phụ thuộc ngưỡng; thêm chỉ số gộp "có vấn đề" (hai lớp hiếm so với Consistent, 76 mẫu dương mỗi tập) ổn định hơn từng lớp riêng (33 và 43).

## Kết quả trên test

Mô hình tốt nhất trên test đạt macro-F1 0,358 (chỉ nhìn ảnh hoặc chỉ nhìn tiêu đề) so với baseline 0,330; cận dưới khoảng tin cậy của hai mô hình đó (0,334 và 0,337) chỉ nhỉnh hơn cận trên của baseline (0,331). Số liệu là bản `tuned`, sắp theo macro-F1.

| Mô hình | macro-F1 | CI 95% | F1 Inconsistent | F1 Insufficient | AUC Inconsistent | AUC Insufficient | AUC gộp | AP gộp (nền 0,018) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Ablation: chỉ ảnh (CLIP-img + LR) | 0,358 | 0,334–0,391 | 0,029 | 0,065 | 0,604 | 0,713 | 0,596 | 0,026 |
| Ablation: chỉ tiêu đề (TF-IDF + LR) | 0,358 | 0,337–0,383 | 0,028 | 0,077 | 0,534 | 0,689 | 0,617 | 0,032 |
| T1.3 fusion CLIP + MLP | 0,347 | 0,331–0,367 | 0,000 | 0,067 | 0,611 | 0,713 | 0,627 | 0,037 |
| T1.1 đặc trưng khớp + LR | 0,333 | 0,323–0,346 | 0,000 | 0,036 | 0,577 | 0,699 | 0,624 | 0,028 |
| Ablation: chỉ tiêu đề (CLIP-text + LR) | 0,333 | 0,322–0,348 | 0,012 | 0,019 | 0,502 | 0,667 | 0,591 | 0,023 |
| T1.2 + cos(caption, ảnh) + LR | 0,332 | 0,322–0,345 | 0,000 | 0,036 | 0,550 | 0,693 | 0,613 | 0,029 |
| T1.1 đặc trưng khớp + HistGB | 0,331 | 0,319–0,347 | 0,021 | 0,036 | 0,678 | 0,654 | 0,622 | 0,032 |
| C0 luôn đoán Consistent | 0,330 | 0,330–0,331 | 0,000 | 0,000 | – | – | – | – |
| T1.1 chỉ cos(tiêu đề, ảnh) + LR | 0,326 | 0,325–0,327 | 0,000 | 0,000 | 0,343 | 0,563 | 0,611 | 0,026 |

- Bản `raw` (argmax) của T1.1-HistGB ra 0,330 (toàn Consistent); fusion MLP `raw` ra 0,339 và chỉ nhỉnh hơn baseline sau khi chỉnh ngưỡng lên 0,347.
- Trên validation, macro-F1 `tuned` cao nhất là 0,371 (fusion, chỉ tiêu đề TF-IDF, đặc trưng khớp + LR, chỉ ảnh đều quanh mức này), cao hơn test do bias được chọn trên chính validation.
- AUC Inconsistent của mô hình chỉ dùng cosine là 0,343 (<0,5): xác suất lớp Inconsistent của mô hình này đảo chiều trên test, nên không nên đọc theo từng lớp; chỉ số gộp (0,611) ổn định hơn.

## Phân tích

Ghép cặp tiêu đề–ảnh chưa vượt rõ các mô hình chỉ nhìn một phía, dù một đặc trưng độ khớp có chứa tín hiệu thật.

- **Ablation cho thấy cả hai phía đều đủ để đoán:** chỉ nhìn ảnh đạt AUC Insufficient 0,713 (bằng fusion), chỉ nhìn tiêu đề đạt 0,689; AUC gộp của fusion (0,627) chỉ hơn mô hình chỉ ảnh (0,596) và chỉ tiêu đề (0,617) vài phần trăm. Có thể ảnh chung chung (ảnh minh họa, logo) làm LLM hay gán "không đủ bằng chứng"; điều này cần kiểm chứng bằng audit.
- **Đặc trưng khớp có ý nghĩa nhưng nhỏ:** trên train, `margin_img2title` có AUC 0,329 cho Insufficient và 0,444 cho Inconsistent (đảo chiều là 0,67 và 0,56): cặp có nhãn hiếm khớp kém hơn. Cosine trung bình 0,262 (Consistent), 0,255 (Inconsistent), 0,244 (Insufficient), độ lệch chuẩn ~0,036, nên phân bố chồng lên nhau nhiều.
- **Độ dài tiêu đề cũng có tín hiệu:** `title_words` có AUC 0,596 cho Insufficient (tiêu đề dài hơn thì dễ Insufficient hơn).
- **`image_caption` không dùng được:** trống ở 83,7% dòng và giống hệt tiêu đề ở 6,2%. Notebook điền tiêu đề vào chỗ trống, nên `cos_caption_img` bằng `cos_title_img` ở hầu hết dòng và dòng T1.2 không phải một kết quả riêng.
- **Cross-domain không ổn định:** AUC gộp khi bỏ từng nguồn dao động 0,34–0,73, phần lớn 0,5–0,65; nhiều nguồn chỉ có 8–19 mẫu hiếm (ví dụ tuoitre.vn 8 mẫu, AUC 0,336) nên không kết luận được. Khi tách theo thời gian (30% mới nhất, 178 mẫu hiếm) AUC gộp 0,608, gần mức test.
- **So với Title–Content:** macro-F1 tốt nhất tương đương (0,358 và 0,388) và AUC gộp cùng mức ~0,6; cả hai nhánh đều chưa vượt baseline một cách đáng tin.

## Chất lượng nhãn và kiểm tra thủ công

Nhãn `consistency_ti` là pseudo-label do LLM gán (hai lượt đánh giá mù), toàn bộ còn `pending`, chưa có người duyệt. Nhóm chưa xem lại lý do (reason) của các mẫu hiếm ở task này, nên chưa có bằng chứng trực tiếp về nhãn nhiễu. Hai quan sát gián tiếp:

- Mô hình chỉ nhìn ảnh đoán Insufficient tốt ngang mô hình ghép cặp. Nếu nhãn này phản ánh "ảnh chung chung" hơn là "ảnh không khớp tiêu đề", nhãn đang đo một thứ khác với định nghĩa bài toán.
- Chỉ có việc đọc mẫu được mới phân biệt được Inconsistent (ảnh mâu thuẫn với tiêu đề) với Insufficient (ảnh không đủ để kết luận); chưa biết hai lớp này có được gán nhất quán không.

**Kiểm tra thủ công (đã chuẩn bị):** notebook sinh `audit_sheet_BLIND.csv` gồm 272 dòng (136 validation + 136 test): toàn bộ 76 mẫu hiếm mỗi tập cộng 60 mẫu Consistent ngẫu nhiên, ẩn nhãn AI và lý do. Ảnh thu nhỏ nằm trong `audit_images.zip` (tên file là `article_id`); đáp án AI ở `audit_key_AI.csv`. Hàm `audit_agreement()` tính độ đồng thuận Cohen kappa giữa người và AI sau khi điền.

## Hạn chế và rủi ro

- **Rất ít mẫu hiếm ở test:** 33 Inconsistent và 43 Insufficient. Một vài mẫu đoán đúng hay sai làm F1 từng lớp nhảy mạnh, nên chênh lệch dưới ~0,03 macro-F1 giữa các mô hình không có ý nghĩa thống kê.
- **Nhãn là pseudo-label chưa duyệt:** điểm số đo mức khớp với LLM chứ chưa chắc khớp với sự thật.
- **Bias chọn trên validation nhiễu:** validation cũng chỉ có 33 và 43 mẫu hiếm, nên ngưỡng được chọn có thể chỉ khớp ngẫu nhiên; macro-F1 `tuned` trên validation (0,371) cao hơn test.
- **CLIP đóng băng có độ phân giải thấp cho bài toán này:** cosine tiêu đề–ảnh có độ lệch chuẩn chỉ ~0,036, khó phân biệt các kiểu "tiêu đề nói quá so với ảnh".
- **`image_caption` gần như trống** (83,7%), nên không dùng được làm nguồn văn bản thứ hai.
- **Cross-domain nhiễu** vì số mẫu hiếm theo nguồn và chuyên mục rất nhỏ (8–144).
