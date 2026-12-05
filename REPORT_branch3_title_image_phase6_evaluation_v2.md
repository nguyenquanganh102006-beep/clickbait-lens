# Báo cáo Giai đoạn 6 – Đánh giá và phân tích: Title–Image Consistency (Nhánh 3) – lần chạy `data_v2.csv`

Giai đoạn 5 (xây dựng mô hình) nằm ở file riêng: `REPORT_branch3_title_image_phase5_model_building_v2.md`.

## Tóm tắt

- **Kết quả so với baseline:** macro-F1 test 0,326–0,358 so với 0,330 của baseline luôn đoán Consistent; AUC gộp hai lớp hiếm 0,588–0,626 (ngẫu nhiên = 0,5); AP gộp gấp 1,3–2,3 lần tỷ lệ nền 1,8%.
- **Chưa chứng minh được đối chiếu tiêu đề–ảnh:** mô hình chỉ nhìn ảnh đạt AUC Insufficient 0,712, gần bằng mô hình ghép cặp (0,719), và macro-F1 0,358 của mô hình chỉ nhìn tiêu đề là mức cao nhất.
- **Có tín hiệu khớp nhỏ:** mẫu hiếm có cosine tiêu đề–ảnh thấp hơn (0,244–0,255 so với 0,262, độ lệch chuẩn ~0,036).
- **So với lần chạy `data_v1.csv`:** dữ liệu sau lọc trùng hoàn toàn, kết luận không đổi; hầu hết chỉ số lệch ≤ 0,004 macro-F1. HistGB lệch nhiều nhất (macro-F1 test 0,331 lên 0,353, AUC Inconsistent 0,678 xuống 0,572).
- **Mẫu:** đọc 8 mẫu hiếm cho thấy Insufficient thường là ảnh không cho thấy chi tiết mà tiêu đề nhắc đến (nhẫn cưới, ba lô cứu hộ, cảnh thuở nhỏ) hoặc ảnh minh họa; Inconsistent là ảnh sai chủ thể hoặc không liên quan.
- **Mẫu hiếm rất ít:** validation và test mỗi tập 76 mẫu hiếm, nên chênh lệch dưới ~0,03 macro-F1 giữa các mô hình không có ý nghĩa thống kê.

## 1. Thiết lập đánh giá

**Tập dữ liệu.** Sau khi bỏ 547 dòng rò rỉ tiêu đề: validation 4.109 bài (33 Inconsistent, 43 Insufficient) và test 4.207 bài (33 Inconsistent, 43 Insufficient), trùng với lần chạy `data_v1.csv`. Nhãn do người gán (human annotated).

**Chỉ số.**

- macro-F1 trên 3 lớp là chỉ số chính, kèm khoảng tin cậy bootstrap 95%; F1 từng lớp hiếm.
- AUC và AP cho từng lớp hiếm (Inconsistent, Insufficient) và gộp "bất kỳ lớp không Consistent" (AUC_any, AP_any). Các chỉ số này không phụ thuộc ngưỡng nên ít nhiễu hơn. Tỷ lệ nền AP: Inconsistent 0,008, Insufficient 0,010, gộp 0,018.
- Accuracy chỉ để tham khảo: baseline luôn đoán Consistent đạt 98,2% accuracy nhưng macro-F1 0,330.

**Ngưỡng.** Bias tuned chọn trên validation, test chỉ chấm một lần. Báo cáo cả `raw` (argmax) và `tuned`.

**Mức nhiễu.** Với 76 mẫu hiếm, khoảng tin cậy macro-F1 rộng khoảng ±0,02–0,03, bằng cả khoảng cách giữa các mô hình.

## 2. So sánh mô hình và ablation

### Test (tuned), xếp theo macro-F1

| Mô hình | macro-F1 [95% CI] | F1 Inc | F1 Ins | AUC Inc | AUC Ins | AUC_any | AP_any |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ablation: chỉ tiêu đề (TF-IDF + LR) | 0,358 [0,336; 0,384] | 0,028 | 0,077 | 0,534 | 0,689 | 0,617 | 0,032 |
| Ablation: chỉ ảnh (CLIP-img + LR) | 0,354 [0,331; 0,386] | 0,029 | 0,053 | 0,605 | 0,712 | 0,596 | 0,026 |
| T1.1 9 đặc trưng + HistGB | 0,353 [0,330; 0,379] | 0,051 | 0,034 | 0,572 | 0,660 | 0,588 | 0,031 |
| T1.3 fusion MLP | 0,343 [0,330; 0,358] | 0 | 0,058 | 0,597 | 0,719 | 0,626 | 0,036 |
| T1.1 9 đặc trưng + LR | 0,334 [0,323; 0,351] | 0 | 0,031 | 0,558 | 0,696 | 0,618 | 0,035 |
| T1.2 + caption + LR | 0,334 [0,323; 0,350] | 0 | 0,031 | 0,535 | 0,691 | 0,608 | 0,042 |
| Ablation: chỉ tiêu đề (CLIP-text + LR) | 0,333 [0,322; 0,348] | 0,012 | 0,019 | 0,501 | 0,666 | 0,591 | 0,023 |
| C0 Majority | 0,330 [0,330; 0,331] | 0 | 0 | – | – | – | – |
| T1.1 chỉ cosine + LR | 0,326 [0,325; 0,327] | 0 | 0 | 0,343 | 0,563 | 0,611 | 0,026 |

Raw (chưa chỉnh ngưỡng): fusion MLP 0,342; HistGB 0,330; LR 9 đặc trưng 0,205; chỉ cosine 0,243. Hai mô hình LR cân bằng lớp dự đoán quá nhiều lớp hiếm khi chưa chỉnh ngưỡng, nên raw thấp.

### Validation (tuned)

T1.1 LR 0,375 [0,347; 0,402]; fusion MLP 0,371 [0,337; 0,408] (AUC_any 0,692, AP_any 0,049, xếp hạng tốt nhất); TF-IDF chỉ tiêu đề 0,371; T1.2 0,369; chỉ ảnh 0,369; HistGB 0,368; CLIP-text 0,335; chỉ cosine 0,331; C0 0,330.

### So với lần chạy `data_v1.csv` (test, tuned)

| Mô hình | data_v1 | data_v2 |
| --- | --- | --- |
| Chỉ tiêu đề (TF-IDF) | 0,358 | 0,358 |
| Chỉ ảnh | 0,358 | 0,354 |
| HistGB | 0,331 | 0,353 |
| Fusion MLP | 0,347 | 0,343 |
| LR 9 đặc trưng | 0,333 | 0,334 |
| T1.2 + caption | 0,332 | 0,334 |
| Chỉ tiêu đề (CLIP-text) | 0,333 | 0,333 |
| Chỉ cosine | 0,326 | 0,326 |

Số dòng và phân bố nhãn sau lọc không đổi nên khác biệt đến từ chính các lần huấn luyện. HistGB đổi nhiều nhất, và cũng là mô hình có AUC từng lớp lệch lớn (Inconsistent 0,678 xuống 0,572; AUC_any 0,622 xuống 0,588). Các mô hình khác lệch không quá 0,004 macro-F1.

### Nhận xét

- **Không có mô hình nào thắng chắc baseline.** Khoảng tin cậy của mọi mô hình đều chồng lên nhau; độ lệch từ 0,326 đến 0,358 nằm trong nhiễu.
- **Ablation cho thấy học tắt.** Mô hình chỉ nhìn ảnh (AUC Insufficient 0,712) gần bằng fusion (0,719), và mô hình chỉ nhìn tiêu đề đạt 0,358, mức cao nhất. Tín hiệu hiện có chủ yếu đến từ đặc điểm của ảnh hoặc của tiêu đề riêng lẻ, không phải từ việc đối chiếu hai phía.
- **Xếp hạng tốt hơn chọn nhãn.** Fusion MLP có AUC_any 0,626 (cao nhất ở test) và 0,692 (cao nhất ở validation); T1.2 có AP_any 0,042, gấp 2,3 lần nền. Đây là bằng chứng tín hiệu sạch hơn so với macro-F1.
- **Caption không có ích rõ.** T1.2 (0,334) bằng T1.1 (0,334); 83,7% caption rỗng và 6,2% giống hệt tiêu đề, nên cosine caption gần như lặp lại cosine tiêu đề. AP_any cao hơn (0,042 so với 0,035) nhưng AUC_any thấp hơn (0,608 so với 0,618), nên không đủ để coi là cải thiện.

## 3. Phân tích đặc trưng và cross-domain

### AUC từng đặc trưng (train, mỗi lớp hiếm so với Consistent)

AUC dưới 0,5 nghĩa là giá trị đặc trưng thấp hơn ở lớp hiếm.

| Đặc trưng | AUC Inconsistent | AUC Insufficient |
| --- | --- | --- |
| `margin_img2title` | 0,448 | 0,330 |
| `cos_lead_img` | 0,466 | 0,347 |
| `rank_img2title` | 0,439 | 0,350 |
| `cos_title_img` | 0,440 | 0,357 |
| `cos_caption_img` | 0,428 | 0,357 |
| `margin_title2img` | 0,448 | 0,363 |
| `rank_title2img` | 0,448 | 0,394 |
| `title_words` | 0,410 | 0,596 |
| `title_has_digit` | 0,481 | 0,549 |
| `title_has_question` | 0,489 | 0,498 |

Mọi đặc trưng khớp đều lệch cùng chiều: ảnh và tiêu đề khớp kém hơn thì càng dễ là lớp hiếm, mạnh nhất ở Insufficient (AUC ~0,33–0,36, tức ~0,64–0,67 nếu đảo chiều). Đặc trưng margin/rank không hơn rõ cosine thô, nên việc chuẩn hóa theo cặp âm ngẫu nhiên chưa mang lại lợi ích. Insufficient còn liên quan độ dài tiêu đề (AUC 0,596).

### Phân bố cosine tiêu đề–ảnh (train)

| Lớp | Trung bình | Độ lệch chuẩn | Trung vị |
| --- | --- | --- | --- |
| consistent | 0,262 | 0,036 | 0,260 |
| inconsistent | 0,255 | 0,041 | 0,246 |
| insufficient_evidence | 0,244 | 0,030 | 0,243 |

Chênh lệch trung bình giữa Consistent và Insufficient (0,018) bằng khoảng 0,5 độ lệch chuẩn; với Inconsistent chỉ khoảng 0,2. Các phân bố chồng lên nhau nhiều, nên ngưỡng cosine đơn lẻ không phân biệt được, khớp với kế hoạch lưu ý rằng similarity thấp không đồng nghĩa Inconsistent.

### Cross-domain

Mô hình LR trên đặc trưng vô hướng, giữ lại từng nhóm làm tập đánh giá; n_rare là số mẫu hiếm trong nhóm.

| Nguồn báo | AUC_any | AP_any (nền) | n_rare |
| --- | --- | --- | --- |
| soha | 0,743 | 0,011 (0,003) | 13 |
| cafef | 0,740 | 0,196 (0,046) | 8 |
| afamily | 0,652 | 0,066 (0,027) | 112 |
| znews | 0,632 | 0,043 (0,026) | 15 |
| kenh14 | 0,629 | 0,013 (0,008) | 36 |
| eva | 0,610 | 0,057 (0,034) | 144 |
| docnhanh | 0,601 | 0,031 (0,019) | 29 |
| nhandan | 0,558 | 0,046 (0,027) | 49 |
| tienphong | 0,541 | 0,033 (0,024) | 14 |
| saostar | 0,517 | 0,019 (0,011) | 17 |
| thanhnien | 0,458 | 0,034 (0,033) | 19 |
| vietnamnet | 0,436 | 0,029 (0,028) | 16 |
| tuoitre | 0,320 | 0,014 (0,014) | 8 |

- **Chuyên mục:** AUC_any dao động từ 0,416 (Giải trí, n_rare = 17) đến 0,732 (Thế giới, 16). Một số nhóm: Thể thao 0,435 (20), Phim ảnh 0,463 (8), Pháp luật 0,511 (15), Lifestyle 0,529 (9), Tin tức 0,573 (28), Hậu trường 0,597 (28), Bà bầu 0,598 (15), Yêu 0,615 (21), Sức khỏe 0,627 (29), Tâm sự–Gia đình 0,625 (24), Eva tám 0,635 (30), Giáo dục 0,660 (18), Xã hội 0,661 (31), Yêu con 0,699 (16).
- **Theo thời gian:** 30% bài mới nhất (178 mẫu hiếm) cho AUC_any 0,610 và AP 0,041 so với nền 0,022, tức tín hiệu vẫn còn khi dịch về phía dữ liệu mới.
- **Đọc kết quả:** nhóm nhỏ (n_rare từ 8 đến 20) cho AUC dao động mạnh (0,32–0,74), không đủ để kết luận một nguồn hay một chuyên mục là "kém". Chỉ có afamily, eva (n_rare > 100) và kenh14 đủ lớn để tham khảo; cả ba quanh 0,61–0,65.

## 4. Phân tích mẫu

### Mẫu hiếm (4 mẫu mỗi lớp, ngẫu nhiên trong train, kèm lý do trong nhãn, dịch rút gọn)

| Lớp | Tiêu đề | Lý do (rút gọn) |
| --- | --- | --- |
| Inconsistent | 3 "thứ cũ" người khôn ngoan tuyệt đối buông bỏ ở tuổi trung niên… | Ảnh hoa không liên quan đến bài khuyên |
| Inconsistent | Đại diện Việt Nam ở Hoa hậu Chuyển giới gặp sự cố | Ảnh minh họa không thể hiện sự cố nêu trong tiêu đề |
| Inconsistent | Những người trí tuệ thường làm 11 điều này, bạn thì sao? | Ảnh tập trung vào tiền, không đại diện cho danh sách hành vi |
| Inconsistent | Nữ diễn viên Việt giấu con kín bưng, 15 năm sau mới công khai… | Ảnh là phụ nữ trưởng thành che mặt, không phải cậu bé mà tiêu đề hứa hẹn |
| Insufficient | Ngỡ ngàng nhan sắc thuở "chân đất" của loạt hoa hậu Việt… | Ảnh ghép là hình ảnh hiện tại, không có cảnh thuở nhỏ mà tiêu đề nhấn mạnh |
| Insufficient | Lý do Công nương Kate không đeo nhẫn cưới | Ảnh chân dung không cho biết có đeo nhẫn hay không |
| Insufficient | Khệ nệ bụng bầu đi xin việc, biết danh tính người trực tiếp phỏng vấn… | Ảnh minh họa, không xác định người hay bối cảnh phỏng vấn |
| Insufficient | Vật cứu mạng cần thủ khi bị trôi dạt 32 tiếng kinh hoàng trên biển | Ảnh bệnh viện không cho thấy chiếc ba lô hay xốp cứu sống |

- **Insufficient là ảnh không cho thấy chi tiết tiêu đề nhắc đến.** Tiêu đề nói về một chi tiết cụ thể (nhẫn, ba lô, cảnh thuở nhỏ) mà bức ảnh chung chung hoặc minh họa không chứng minh được. Điều này khớp với việc mô hình chỉ nhìn ảnh đã đạt AUC Insufficient 0,712: đặc điểm của bức ảnh đủ để nhận ra lớp này mà không cần đối chiếu tiêu đề.
- **Inconsistent là ảnh sai chủ thể hoặc không liên quan** (hoa, tiền, người lớn thay vì cậu bé). Với tiêu đề dạng liệt kê chung chung, CLIP khó phân biệt "không liên quan" với "tượng trưng".
- **Ranh giới hai lớp hiếm mờ.** Mẫu "phụ nữ che mặt thay vì cậu bé" (Inconsistent) và mẫu "ảnh bệnh viện không có ba lô" (Insufficient) cùng dạng ảnh không cho thấy điều tiêu đề hứa hẹn.
- Chỉ 8 mẫu nên chỉ mang tính định tính.

## 5. Hạn chế và rủi ro

- **Mẫu hiếm quá ít.** 76 mẫu hiếm mỗi tập val/test; macro-F1 dao động ±0,02–0,03 và F1 từng lớp hiếm dưới 0,08.
- **Kết quả dao động giữa các lần chạy.** Cùng dữ liệu sau lọc, HistGB đổi 0,022 macro-F1 giữa hai lần chạy.
- **Ngưỡng tối ưu có thể ngoài lưới.** Mô hình chỉ cosine và chỉ ảnh chọn bias biên −6.
- **Encoder đóng băng, chỉ CLIP ViT-B/32.** Kết quả phản ánh cách làm này, không phải giới hạn của bài toán.
- **Cosine CLIP có dải hẹp** (trung bình 0,24–0,26, độ lệch chuẩn 0,03–0,04).
- **Caption không dùng được** (83,7% rỗng).
- **Cross-domain nhiễu** do nhiều nhóm chỉ có 8–20 mẫu hiếm.
- **Chọn ngưỡng trên validation có xu hướng cho số tuned cao hơn trên test.** Chênh lệch val–test (ví dụ 0,375 xuống 0,334 ở LR 9 đặc trưng) cho thấy phần nào là quá khớp vào validation.
