# Báo cáo Giai đoạn 6 – Đánh giá và phân tích: Title–Image Consistency (Nhánh 3)

Giai đoạn 5 (xây dựng mô hình) nằm ở file riêng: `REPORT_branch3_title_image_phase5_model_building.md`.

## Tóm tắt

- **Kết quả so với baseline:** macro-F1 test 0,326–0,358 so với 0,330 của baseline luôn đoán Consistent; AUC gộp hai lớp hiếm 0,591–0,627 (ngẫu nhiên = 0,5); AP gấp 1,3–2,1 lần tỷ lệ nền 1,8%.
- **Chưa chứng minh được đối chiếu tiêu đề–ảnh:** mô hình chỉ nhìn ảnh đạt AUC Insufficient 0,713, bằng mô hình ghép cặp (0,713), và macro-F1 0,358 của mô hình chỉ nhìn tiêu đề bằng mức cao nhất.
- **Có tín hiệu khớp nhỏ:** mẫu hiếm có cosine tiêu đề–ảnh thấp hơn (0,244–0,255 so với 0,262, độ lệch chuẩn ~0,036).
- **Mẫu:** đọc 8 mẫu hiếm cho thấy Insufficient thường là ảnh chung chung (ảnh minh họa, chân dung stock); một số Inconsistent đòi hỏi đọc chữ trong ảnh hoặc hiểu chi tiết mà CLIP không làm được.
- **Mẫu hiếm rất ít:** validation và test mỗi tập 76 mẫu hiếm, nên chênh lệch dưới ~0,03 macro-F1 giữa các mô hình không có ý nghĩa thống kê.

## 1. Thiết lập đánh giá

**Tập dữ liệu.** Sau khi bỏ 547 dòng rò rỉ tiêu đề: validation 4.109 bài (33 Inconsistent, 43 Insufficient) và test 4.207 bài (33 Inconsistent, 43 Insufficient). Nhãn do người gán (human annotated).

**Chỉ số.**

- macro-F1 trên 3 lớp là chỉ số chính, kèm khoảng tin cậy bootstrap 95%; F1 từng lớp hiếm.
- AUC và AP cho từng lớp hiếm và gộp "bất kỳ lớp không Consistent" (AUC_any, AP_any). Các chỉ số này không phụ thuộc ngưỡng nên ít nhiễu hơn.
- Accuracy chỉ để tham khảo: baseline luôn đoán Consistent đạt 98,2% accuracy nhưng macro-F1 0,330.

**Ngưỡng.** Bias tuned chọn trên validation, test chỉ chấm một lần. Báo cáo cả `raw` (argmax) và `tuned`.

**Mức nhiễu.** Với 76 mẫu hiếm, khoảng tin cậy macro-F1 rộng khoảng ±0,02–0,03, bằng cả khoảng cách giữa các mô hình.

## 2. So sánh mô hình và ablation

### Test (tuned), xếp theo macro-F1

| Mô hình | macro-F1 [95% CI] | F1 Inc | F1 Ins | AUC Inc | AUC Ins | AUC_any | AP_any |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ablation: chỉ ảnh (CLIP-img + LR) | 0,358 [0,334; 0,391] | 0,029 | 0,065 | 0,604 | 0,713 | 0,596 | 0,026 |
| Ablation: chỉ tiêu đề (TF-IDF + LR) | 0,358 [0,337; 0,383] | 0,028 | 0,077 | 0,534 | 0,689 | 0,617 | 0,032 |
| T1.3 fusion MLP | 0,347 [0,331; 0,367] | 0 | 0,067 | 0,611 | 0,713 | 0,627 | 0,037 |
| T1.1 9 đặc trưng + LR | 0,333 [0,323; 0,346] | 0 | 0,036 | 0,577 | 0,699 | 0,624 | 0,028 |
| Ablation: chỉ tiêu đề (CLIP-text + LR) | 0,333 [0,322; 0,348] | 0,012 | 0,019 | 0,502 | 0,667 | 0,591 | 0,023 |
| T1.2 + caption + LR | 0,332 [0,322; 0,345] | 0 | 0,036 | 0,550 | 0,693 | 0,613 | 0,029 |
| T1.1 9 đặc trưng + HistGB | 0,331 [0,319; 0,347] | 0,021 | 0,036 | 0,678 | 0,654 | 0,622 | 0,032 |
| C0 Majority | 0,330 [0,330; 0,331] | 0 | 0 | – | – | – | – |
| T1.1 chỉ cosine + LR | 0,326 [0,325; 0,327] | 0 | 0 | 0,343 | 0,563 | 0,611 | 0,026 |

Tỷ lệ nền AP_any là 0,018. Raw (chưa chỉnh ngưỡng): fusion MLP 0,339; HistGB 0,330; LR 9 đặc trưng 0,207; chỉ cosine 0,243. Hai mô hình LR cân bằng lớp dự đoán quá nhiều lớp hiếm khi chưa chỉnh ngưỡng, nên raw thấp.

### Validation (tuned)

TF-IDF chỉ tiêu đề 0,371 [0,350; 0,399]; fusion MLP 0,371 [0,338; 0,402] (AUC_any 0,694, AP_any 0,052, xếp hạng tốt nhất); T1.1 LR 0,370; chỉ ảnh 0,370; T1.2 0,362; HistGB 0,341; CLIP-text 0,334; chỉ cosine 0,331; C0 0,330.

### Nhận xét

- **Không có mô hình nào thắng chắc baseline.** Khoảng tin cậy của mọi mô hình đều chồng lên nhau; độ lệch từ 0,326 đến 0,358 nằm trong nhiễu.
- **Ablation cho thấy học tắt.** Mô hình chỉ nhìn ảnh (0,358; AUC Insufficient 0,713) ngang fusion (AUC Insufficient 0,713), và mô hình chỉ nhìn tiêu đề đạt 0,358, bằng mức cao nhất. Tín hiệu hiện có chủ yếu đến từ đặc điểm của ảnh hoặc của tiêu đề riêng lẻ, không phải từ việc đối chiếu hai phía.
- **Xếp hạng tốt hơn chọn nhãn.** Fusion MLP có AUC_any 0,627 và AP_any 0,037 (khoảng 2,1 lần nền) trên test, và cũng cao nhất ở validation; đây là bằng chứng tín hiệu sạch hơn so với macro-F1.
- **HistGB có AUC Inconsistent cao nhất** (0,678) nhưng kém ở Insufficient (0,654); chênh lệch này có thể là nhiễu vì chỉ có 33 mẫu Inconsistent.
- **Caption không có ích.** T1.2 (0,332) không hơn T1.1 (0,333). 83,7% caption rỗng và 6,2% giống hệt tiêu đề, nên cosine caption gần như lặp lại cosine tiêu đề.

## 3. Phân tích đặc trưng và cross-domain

### AUC từng đặc trưng (train, mỗi lớp hiếm so với Consistent)

AUC dưới 0,5 nghĩa là giá trị đặc trưng thấp hơn ở lớp hiếm.

| Đặc trưng | AUC Inconsistent | AUC Insufficient |
| --- | --- | --- |
| `margin_img2title` | 0,444 | 0,329 |
| `cos_lead_img` | 0,466 | 0,347 |
| `rank_img2title` | 0,440 | 0,349 |
| `cos_title_img` | 0,440 | 0,357 |
| `cos_caption_img` | 0,428 | 0,357 |
| `margin_title2img` | 0,451 | 0,359 |
| `rank_title2img` | 0,448 | 0,399 |
| `title_words` | 0,410 | 0,596 |
| `title_has_digit` | 0,481 | 0,549 |
| `title_has_question` | 0,489 | 0,498 |

Mọi đặc trưng khớp đều lệch cùng chiều: ảnh và tiêu đề khớp kém hơn thì càng dễ là lớp hiếm, mạnh nhất ở Insufficient (AUC ~0,33–0,36, tức ~0,64–0,67 nếu đảo chiều). Đặc trưng margin/rank không hơn rõ cosine thô, nên việc chuẩn hóa theo cặp âm ngẫu nhiên chưa mang lại lợi ích. Insufficient còn liên quan độ dài tiêu đề (AUC 0,596).

### Phân bố cosine tiêu đề–ảnh (train)

| Lớp | Trung bình | Độ lệch chuẩn |
| --- | --- | --- |
| consistent | 0,262 | 0,036 |
| inconsistent | 0,255 | 0,041 |
| insufficient_evidence | 0,244 | 0,030 |

Chênh lệch trung bình giữa Consistent và Insufficient (0,018) bằng khoảng 0,5 độ lệch chuẩn; với Inconsistent chỉ khoảng 0,2. Các phân bố chồng lên nhau nhiều, nên ngưỡng cosine đơn lẻ không phân biệt được, khớp với kế hoạch lưu ý rằng similarity thấp không đồng nghĩa Inconsistent.

### Cross-domain

Mô hình LR trên đặc trưng vô hướng, đo AUC_any trên từng nhóm (n = số mẫu hiếm trong nhóm).

| Nguồn báo | AUC_any | n |
| --- | --- | --- |
| soha | 0,727 | 13 |
| cafef | 0,686 | 8 |
| afamily | 0,655 | 112 |
| kenh14 | 0,652 | 36 |
| znews | 0,630 | 15 |
| eva | 0,611 | 144 |
| docnhanh | 0,591 | 29 |
| nhandan | 0,559 | 49 |
| saostar | 0,538 | 17 |
| tienphong | 0,531 | 14 |
| thanhnien | 0,463 | 19 |
| vietnamnet | 0,411 | 16 |
| tuoitre | 0,336 | 8 |

- **Chuyên mục:** AUC_any dao động từ 0,396 (Giải trí, n = 17) đến 0,724 (Thế giới, n = 16); ví dụ Thể thao 0,413 (20), Pháp luật 0,502 (15), Sức khỏe 0,632 (29), Eva tám 0,645 (30), Tâm sự–Gia đình 0,651 (24), Xã hội 0,660 (31), Giáo dục 0,674 (18).
- **Theo thời gian:** 30% bài mới nhất (178 mẫu hiếm) cho AUC_any 0,608 và AP 0,040 so với nền 0,022, tức tín hiệu vẫn còn khi dịch về phía dữ liệu mới.
- **Đọc kết quả:** nhóm nhỏ (n từ 8 đến 20) cho AUC dao động mạnh (0,34–0,73), không đủ để kết luận một nguồn hay một chuyên mục là "kém". Chỉ có afamily, eva (n > 100) và kenh14 đủ lớn để tham khảo; cả ba đều quanh 0,61–0,66.

## 4. Phân tích mẫu

### Mẫu hiếm (4 mẫu mỗi lớp, ngẫu nhiên trong train, kèm lý do trong nhãn)

| Lớp | Tiêu đề | Lý do (rút gọn) |
| --- | --- | --- |
| Inconsistent | Đại biểu Quốc hội: Vực dậy nền kinh tế không thể theo kiểu "chữa cháy" | Ảnh minh họa không liên quan đến nội dung bài |
| Inconsistent | Puma mở rộng hoạt động tại VnExpress Marathon Hanoi Midnight 2026 | Ảnh ghi năm 2025, tiêu đề nói 2026: mâu thuẫn thời gian |
| Inconsistent | Hình ảnh không bao giờ lên sóng của phim "Gia đình mình vui bất thình lình" | Ảnh không phản ánh "hình ảnh hậu trường lầy lội" |
| Inconsistent | Thói quen tàn phá xương khớp nhiều người Việt mắc phải | Ảnh là quảng cáo sản phẩm, không liên quan trực tiếp (gần biên với Insufficient) |
| Insufficient | Tin tức 24h: Miền Bắc đón không khí lạnh tăng cường yếu | Ảnh đường phố chung chung, không xác lập được dự báo |
| Insufficient | Đặt tên con hợp tuổi bố mẹ nên hay không nên? | Ảnh trẻ em, không có thông tin về tên hay tuổi bố mẹ |
| Insufficient | Nữ quản lý 33 tuổi qua đời vì ung thư dạ dày… | Chân dung minh họa không xác lập danh tính hay bệnh |
| Insufficient | Rộ tin H'Hen Niê và bồ cũ tái hợp… | Ảnh ghép không xác lập danh tính hay cùng một nhà |

- **Insufficient là ảnh chung chung.** Ảnh minh họa, chân dung stock, ảnh ghép, khớp với việc mô hình chỉ nhìn ảnh đã đạt AUC Insufficient 0,713: đặc điểm của bức ảnh đủ để nhận ra lớp này mà không cần đối chiếu tiêu đề.
- **Inconsistent khó với CLIP.** Nhiều mẫu cần đọc chữ trong ảnh (năm 2025 so với 2026) hoặc kiểm tra từng chi tiết của tiêu đề, vốn nằm ngoài tầm cosine toàn ảnh.
- **Ranh giới hai lớp hiếm mờ.** Mẫu "quảng cáo sản phẩm" được gán Inconsistent nhưng lý do gần với Insufficient.
- Chỉ 8 mẫu nên chỉ mang tính định tính.

## 5. Hạn chế và rủi ro

- **Mẫu hiếm quá ít.** 76 mẫu hiếm mỗi tập val/test; macro-F1 dao động ±0,02–0,03 và F1 từng lớp hiếm dưới 0,08.
- **Ngưỡng tối ưu có thể ngoài lưới.** Mô hình chỉ cosine và chỉ ảnh chọn bias biên −6.
- **Encoder đóng băng, chỉ CLIP ViT-B/32.** Kết quả phản ánh cách làm này, không phải giới hạn của bài toán.
- **Cosine CLIP có dải hẹp** (trung bình 0,24–0,26, độ lệch chuẩn 0,03–0,04) và đọc chữ trong ảnh yếu.
- **Caption không dùng được** (83,7% rỗng).
- **Cross-domain nhiễu** do nhiều nhóm chỉ có 8–20 mẫu hiếm.
- **Quá khớp ngưỡng vào validation.** Chênh lệch val–test (ví dụ 0,370 xuống 0,333 ở LR 9 đặc trưng) cho thấy phần nào là quá khớp vào validation.
