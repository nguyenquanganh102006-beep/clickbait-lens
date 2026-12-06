# Báo cáo Giai đoạn 6 – Đánh giá và phân tích: Title–Image Consistency (Nhánh 3) – lần chạy `data_v2.csv` (split `new_splits`)

Giai đoạn 5 (xây dựng mô hình) nằm ở file riêng: `REPORT_branch3_title_image_phase5_model_building_v2.md`.

## Tóm tắt

- **Kết quả so với baseline:** macro-F1 test (tuned) 0,332–0,356 so với 0,331 của baseline luôn đoán Consistent. Chỉ fusion MLP có khoảng tin cậy nằm trên baseline (tuned 0,356 [0,334; 0,383]; raw 0,370 [0,345; 0,399]); các mô hình còn lại có khoảng tin cậy chứa hoặc sát 0,331. AUC gộp hai lớp hiếm 0,546–0,671 (ngẫu nhiên = 0,5); AP gộp gấp 1,5–2,9 lần tỷ lệ nền 1,4%.
- **Tín hiệu đối chiếu tiêu đề–ảnh bắt đầu xuất hiện nhưng chưa chắc:** fusion MLP xếp hạng tốt hơn mô hình chỉ nhìn ảnh (AUC_any 0,671 so với 0,641; AUC Insufficient 0,795 so với 0,756) và hơn hẳn mô hình chỉ nhìn tiêu đề (TF-IDF 0,546), cùng chiều ở validation (0,668 so với 0,636). Chênh 0,03 AUC xấp xỉ một sai số chuẩn nên mới ở mức gợi ý. Mô hình chỉ nhìn ảnh vẫn đã đạt phần lớn tín hiệu.
- **Có tín hiệu khớp nhỏ:** mẫu hiếm có cosine tiêu đề–ảnh thấp hơn (0,245–0,256 so với 0,264, độ lệch chuẩn ~0,036).
- **Insufficient dễ nhận hơn Inconsistent:** AUC Insufficient 0,650–0,795 so với AUC Inconsistent 0,425–0,599; F1 Inconsistent không mô hình nào vượt 0,048, F1 Insufficient không vượt 0,077.
- **So với lần chạy trước (split nhỏ, test 4.207 bài):** kết luận chung giống nhau (chênh lệch macro-F1 nằm trong nhiễu) nhưng thứ hạng đổi: fusion MLP lên đầu (macro-F1 0,343 lên 0,356; AUC_any 0,626 lên 0,671), TF-IDF chỉ tiêu đề tụt về xếp hạng (AUC_any 0,617 xuống 0,546).
- **Mẫu:** đọc 8 mẫu hiếm cho thấy Insufficient thường là ảnh chung chung hoặc minh họa, không xác định được người, vụ việc hay chi tiết mà tiêu đề nhắc đến; Inconsistent là ảnh sai đối tượng, sai dự án hoặc không thể hiện sự kiện.
- **Mẫu hiếm vẫn ít:** validation 113 và test 114 mẫu hiếm, nên chênh lệch dưới ~0,03 macro-F1 giữa các mô hình không có ý nghĩa thống kê.

## 1. Thiết lập đánh giá

**Tập dữ liệu.** Sau khi bỏ 561 dòng rò rỉ tiêu đề: validation 7.788 bài (69 Inconsistent, 44 Insufficient) và test 7.893 bài (69 Inconsistent, 45 Insufficient); train 36.378 bài (321 Inconsistent, 204 Insufficient). Nhãn do người gán (human annotated); cột `human_review_status` đều là `pending` ở cả ba split.

**Chỉ số.**

- macro-F1 trên 3 lớp là chỉ số chính, kèm khoảng tin cậy bootstrap 95% (1.000 lần cho test, 200 lần cho validation); F1 từng lớp hiếm.
- AUC và AP cho từng lớp hiếm (Inconsistent, Insufficient) và gộp "bất kỳ lớp không Consistent" (AUC_any, AP_any). Các chỉ số này không phụ thuộc ngưỡng nên ít nhiễu hơn. Tỷ lệ nền AP trên test: Inconsistent 0,009, Insufficient 0,006, gộp 0,014.
- Accuracy chỉ để tham khảo: baseline luôn đoán Consistent đạt 98,6% accuracy nhưng macro-F1 0,331.

**Ngưỡng.** Bias tuned chọn trên validation, test chỉ chấm một lần. Báo cáo cả `raw` (argmax) và `tuned`.

**Mức nhiễu.** Với 113–114 mẫu hiếm, khoảng tin cậy macro-F1 rộng khoảng ±0,01–0,03, bằng hoặc hơn khoảng cách giữa phần lớn các mô hình. Với AUC_any ~0,67 và 114 mẫu dương, sai số chuẩn ước lượng thô theo công thức Hanley–McNeil khoảng 0,03 (ước lượng riêng của báo cáo này, notebook không bootstrap AUC).

## 2. So sánh mô hình và ablation

### Test (tuned), xếp theo macro-F1

| Mô hình | macro-F1 [95% CI] | F1 Inc | F1 Ins | AUC Inc | AUC Ins | AUC_any | AP_any |
| --- | --- | --- | --- | --- | --- | --- | --- |
| T1.3 fusion MLP | 0,356 [0,334; 0,383] | 0,048 | 0,033 | 0,599 | 0,795 | 0,671 | 0,042 |
| Ablation: chỉ tiêu đề (TF-IDF + LR) | 0,348 [0,332; 0,370] | 0,017 | 0,043 | 0,474 | 0,653 | 0,546 | 0,025 |
| Ablation: chỉ ảnh (CLIP-img + LR) | 0,343 [0,330; 0,360] | 0,022 | 0,028 | 0,563 | 0,756 | 0,641 | 0,030 |
| T1.1 9 đặc trưng + HistGB | 0,336 [0,326; 0,350] | 0,010 | 0,017 | 0,519 | 0,676 | 0,587 | 0,025 |
| T1.1 chỉ cosine + LR | 0,335 [0,329; 0,348] | 0 | 0,016 | 0,425 | 0,650 | 0,599 | 0,025 |
| T1.1 9 đặc trưng + LR | 0,334 [0,322; 0,351] | 0,005 | 0,034 | 0,454 | 0,706 | 0,611 | 0,034 |
| T1.2 + caption + LR | 0,334 [0,321; 0,350] | 0,005 | 0,032 | 0,453 | 0,707 | 0,614 | 0,035 |
| Ablation: chỉ tiêu đề (CLIP-text + LR) | 0,332 [0,326; 0,342] | 0 | 0,014 | 0,497 | 0,686 | 0,576 | 0,021 |
| C0 Majority | 0,331 [0,330; 0,331] | 0 | 0 | – | – | – | – |

Raw (chưa chỉnh ngưỡng): fusion MLP 0,370 [0,345; 0,399] (F1 Inc 0,048, F1 Ins 0,077; cao nhất toàn bảng); TF-IDF chỉ tiêu đề 0,350; HistGB 0,331 (bằng baseline, dự đoán toàn Consistent); chỉ ảnh 0,293; CLIP-text 0,282; chỉ cosine 0,236; LR 9 đặc trưng 0,207; T1.2 0,206. Các mô hình LR dùng class_weight balanced dự đoán quá nhiều lớp hiếm khi chưa chỉnh ngưỡng (F1 Consistent chỉ 0,58–0,82), nên raw thấp.

### Validation (tuned)

Fusion MLP 0,388 [0,357; 0,419] (AUC_any 0,668, AP_any 0,043, xếp hạng tốt nhất); chỉ ảnh 0,362 (AUC_any 0,636); T1.2 0,361; T1.1 LR 0,360; HistGB 0,360 (AUC_any 0,664); TF-IDF chỉ tiêu đề 0,357 (AUC_any 0,605); CLIP-text 0,350; chỉ cosine 0,334; C0 0,331.

### So với lần chạy trước (test, tuned)

Lần chạy trước dùng split nhỏ hơn (train 19.179, test 4.207 bài với 76 mẫu hiếm); hai lần không chấm trên cùng một tập test nên chỉ so xu hướng.

| Mô hình | macro-F1 trước | macro-F1 nay | AUC_any trước | AUC_any nay |
| --- | --- | --- | --- | --- |
| Fusion MLP | 0,343 | 0,356 | 0,626 | 0,671 |
| Chỉ tiêu đề (TF-IDF) | 0,358 | 0,348 | 0,617 | 0,546 |
| Chỉ ảnh | 0,354 | 0,343 | 0,596 | 0,641 |
| HistGB | 0,353 | 0,336 | 0,588 | 0,587 |
| Chỉ cosine | 0,326 | 0,335 | 0,611 | 0,599 |
| LR 9 đặc trưng | 0,334 | 0,334 | 0,618 | 0,611 |
| T1.2 + caption | 0,334 | 0,334 | 0,608 | 0,614 |
| Chỉ tiêu đề (CLIP-text) | 0,333 | 0,332 | 0,591 | 0,576 |

Thay đổi lớn nhất: AUC_any của TF-IDF chỉ tiêu đề giảm 0,071 (0,617 xuống 0,546), fusion MLP tăng 0,045, chỉ ảnh tăng 0,045, HistGB giảm 0,017 macro-F1. Các mô hình LR trên đặc trưng khớp gần như không đổi. Vì đổi cả dữ liệu lẫn tập test (và mỗi mô hình chỉ huấn luyện một lần với seed 42), báo cáo không tách được phần do dữ liệu và phần do ngẫu nhiên huấn luyện.

### Nhận xét

- **Chỉ fusion MLP tách khỏi baseline.** Khoảng tin cậy macro-F1 của fusion (tuned và raw) nằm hoàn toàn trên 0,331; TF-IDF chạm sát (cận dưới 0,332); các mô hình còn lại chứa baseline. Mức tăng tuyệt đối nhỏ: F1 từng lớp hiếm của fusion chỉ 0,048 (Inconsistent) và 0,033–0,077 (Insufficient).
- **Ablation: ảnh chiếm phần lớn tín hiệu, tiêu đề đóng góp thêm khi ghép cặp.** Mô hình chỉ nhìn ảnh đạt AUC Insufficient 0,756 và AUC_any 0,641; fusion cao hơn 0,039 và 0,030, cùng chiều ở validation (0,824 so với 0,762; 0,668 so với 0,636). Mô hình chỉ nhìn tiêu đề xếp hạng yếu nhất (AUC_any 0,546 với TF-IDF, 0,576 với CLIP-text), dù TF-IDF đứng thứ hai về macro-F1 (0,348), cho thấy macro-F1 ở ngưỡng đã chọn không phản ánh đúng chất lượng xếp hạng. Các mô hình chỉ dùng đặc trưng khớp (không nhìn nội dung ảnh hay tiêu đề riêng lẻ, trừ độ dài tiêu đề) đạt AUC_any 0,587–0,614, cao hơn mô hình chỉ nhìn tiêu đề, nên điểm khớp cặp có mang thông tin. Chênh lệch giữa fusion và chỉ ảnh vẫn trong khoảng một sai số chuẩn.
- **Xếp hạng tốt hơn chọn nhãn.** Fusion MLP có AUC_any 0,671 (cao nhất ở test) và 0,668 (cao nhất ở validation), AP_any 0,042 gấp 2,9 lần nền. Chỉnh ngưỡng không giúp fusion ở test: tuned 0,356 thấp hơn raw 0,370, trong khi validation hai bản bằng nhau (0,388); bias nhỏ −0,25 làm F1 Insufficient trên test giảm từ 0,077 xuống 0,033.
- **Inconsistent gần như chưa nhận được.** AUC Inconsistent chỉ 0,425–0,599, và ba mô hình LR trên đặc trưng khớp có AUC Inconsistent dưới 0,5 (chỉ cosine 0,425; 9 đặc trưng 0,454; T1.2 0,453), tức xếp hạng theo xác suất lớp Inconsistent bị đảo; AUC_any của chúng vẫn trên 0,5 (0,599–0,614) vì dựa vào xác suất không phải Consistent. Chưa điều tra nguyên nhân.
- **Caption không có ích rõ.** T1.2 (0,334) bằng T1.1 (0,334); AUC_any 0,614 so với 0,611, AP_any 0,035 so với 0,034. 71,2% caption rỗng và 6,8% giống hệt tiêu đề, nên cosine caption gần như lặp lại cosine tiêu đề.

## 3. Phân tích đặc trưng và cross-domain

### AUC từng đặc trưng (train, mỗi lớp hiếm so với Consistent)

AUC dưới 0,5 nghĩa là giá trị đặc trưng thấp hơn ở lớp hiếm.

| Đặc trưng | AUC Inconsistent | AUC Insufficient |
| --- | --- | --- |
| `cos_lead_img` | 0,439 | 0,329 |
| `title_words` | 0,454 | 0,659 |
| `cos_caption_img` | 0,437 | 0,345 |
| `margin_img2title` | 0,450 | 0,346 |
| `cos_title_img` | 0,437 | 0,351 |
| `margin_title2img` | 0,442 | 0,354 |
| `rank_img2title` | 0,462 | 0,382 |
| `rank_title2img` | 0,441 | 0,397 |
| `title_has_digit` | 0,480 | 0,566 |
| `title_has_question` | 0,503 | 0,504 |

Mọi đặc trưng khớp đều lệch cùng chiều: ảnh và tiêu đề khớp kém hơn thì càng dễ là lớp hiếm, mạnh nhất ở Insufficient (năm đặc trưng cosine và margin có AUC 0,33–0,35, tức ~0,65–0,67 nếu đảo chiều; đặc trưng mạnh nhất là `cos_lead_img` 0,329). Với Inconsistent tín hiệu yếu hơn nhiều (AUC 0,437–0,462). Đặc trưng margin/rank không hơn rõ cosine thô (rank còn kém hơn: 0,382–0,397), nên việc chuẩn hóa theo cặp âm ngẫu nhiên chưa mang lại lợi ích. Insufficient còn liên quan độ dài tiêu đề (AUC 0,659: tiêu đề dài hơn thì dễ là Insufficient) và có chữ số trong tiêu đề (0,566).

### Phân bố cosine tiêu đề–ảnh (train)

| Lớp | Trung bình | Độ lệch chuẩn | Trung vị |
| --- | --- | --- | --- |
| consistent | 0,264 | 0,036 | 0,262 |
| inconsistent | 0,256 | 0,037 | 0,252 |
| insufficient_evidence | 0,245 | 0,031 | 0,244 |

Chênh lệch trung bình giữa Consistent và Insufficient (0,019) bằng khoảng 0,5 độ lệch chuẩn; với Inconsistent (0,008) chỉ khoảng 0,2. Các phân bố chồng lên nhau nhiều, nên ngưỡng cosine đơn lẻ không phân biệt được, khớp với kế hoạch lưu ý rằng similarity thấp không đồng nghĩa Inconsistent.

### Cross-domain

Mô hình LR trên 9 đặc trưng vô hướng, huấn luyện trên toàn bộ dữ liệu của train, validation và test gộp lại, trừ nhóm được giữ lại làm tập đánh giá. Chỉ xét nhóm có ít nhất 50 bài và 8 mẫu hiếm; n_rare là số mẫu hiếm trong nhóm.

| Nguồn báo | AUC_any | AP_any (nền) | n_rare |
| --- | --- | --- | --- |
| afamily | 0,659 | 0,052 (0,027) | 110 |
| kenh14 | 0,654 | 0,013 (0,008) | 36 |
| phunuvietnam | 0,649 | 0,053 (0,013) | 22 |
| soha | 0,647 | 0,005 (0,003) | 13 |
| cafef | 0,639 | 0,050 (0,014) | 19 |
| nhandan | 0,611 | 0,051 (0,026) | 66 |
| vnexpress | 0,604 | 0,016 (0,004) | 13 |
| tienphong | 0,591 | 0,018 (0,012) | 38 |
| docnhanh | 0,588 | 0,028 (0,019) | 29 |
| eva | 0,578 | 0,044 (0,034) | 144 |
| nguoiduatin | 0,554 | 0,045 (0,017) | 10 |
| znews | 0,546 | 0,014 (0,013) | 41 |
| thanhnien | 0,545 | 0,030 (0,015) | 46 |
| vietnamnet | 0,533 | 0,012 (0,011) | 31 |
| giadinh.suckhoedoisong | 0,528 | 0,035 (0,028) | 30 |
| dantri | 0,524 | 0,013 (0,012) | 36 |
| tuoitre | 0,515 | 0,009 (0,007) | 23 |
| baochinhphu | 0,514 | 0,015 (0,015) | 19 |
| saostar | 0,489 | 0,013 (0,011) | 17 |

- **Chuyên mục:** AUC_any dao động từ 0,439 (Công nghệ, n_rare = 8) đến 0,707 (Giáo dục, 32). Các nhóm có n_rare từ 30 trở lên: Giáo dục 0,707 (32), Sức khỏe 0,702 (36), Thế giới 0,672 (32), Xã hội 0,626 (45), Eva tám 0,598 (30), Thể thao 0,518 (37), Giải trí 0,450 (31). Một số nhóm nhỏ hơn: Bà bầu 0,664 (15), Yêu 0,663 (23), Yêu con 0,641 (16), Thời sự 0,636 (18), Tâm sự–Gia đình 0,636 (24), Du lịch 0,633 (13), Kinh doanh 0,619 (17), Giới trẻ 0,613 (9), Kinh tế 0,611 (12), Pháp luật 0,570 (19), Lifestyle 0,570 (11), Tin tức 0,560 (28), Hậu trường 0,559 (28), Chính trị 0,490 (19), Phim ảnh 0,469 (8), Đời sống 0,516 (9).
- **Theo thời gian:** 30% bài mới nhất (15.299 bài, 274 mẫu hiếm) cho AUC_any 0,593 và AP 0,027 so với nền 0,018, tức tín hiệu vẫn còn khi dịch về phía dữ liệu mới.
- **Đọc kết quả:** 18 trong 19 nguồn có AUC_any trên 0,5 (chỉ saostar 0,489, n_rare = 17), nên tín hiệu cùng chiều ở hầu hết nguồn. Nhưng nhiều nhóm có n_rare chỉ 8–25 nên AUC dao động mạnh, không đủ để kết luận một nguồn hay một chuyên mục là "kém". Chỉ afamily (110) và eva (144) có n_rare trên 100: 0,659 và 0,578. Trong các chuyên mục có n_rare từ 30 trở lên, Giải trí (0,450) là nhóm duy nhất dưới 0,5, và Thể thao (0,518) sát 0,5.

## 4. Phân tích mẫu

### Mẫu hiếm (4 mẫu mỗi lớp, ngẫu nhiên trong train, kèm lý do trong nhãn, dịch rút gọn)

| Lớp | Tiêu đề | Lý do (rút gọn) |
| --- | --- | --- |
| Inconsistent | Đầu tư Vinhomes Làng Vân - 5 lợi thế vàng hiếm có | Chữ trong ảnh nêu Vinhomes Hai Van Bay, một dự án khác với dự án trong bài |
| Inconsistent | MU dùng 8 chuyên viên phân tích ở trận gặp Barca | Ảnh minh họa hai huấn luyện viên đang trao đổi, không phản ánh nội dung về đội ngũ phân tích |
| Inconsistent | Isaac khoe nhan sắc điển trai tựa 'tổng tài', có chi tiết liên quan đến Đông Nhi | Ảnh tập trung vào một phụ nữ, không thấy rõ Isaac hay Đông Nhi |
| Inconsistent | Truyền thông Indonesia nói lời chế nhạo U22 Việt Nam | Ảnh cầu thủ U22 Việt Nam ăn mừng, không liên quan trực tiếp đến việc truyền thông Indonesia chế nhạo |
| Insufficient | Tiến sĩ Đặng Anh Quân trong vụ án Nguyễn Phương Hằng hiện nay thế nào? | Ảnh cảnh công an, không xác định được vị tiến sĩ hay vụ án cụ thể |
| Insufficient | Trong bữa cơm, vợ bỗng nói một chuyện khiến tôi bàng hoàng… | Chữ và ảnh chưa đủ để xác lập rõ mối quan hệ trong tiêu đề |
| Insufficient | Trẻ bị sốt phát ban cần tránh những thực phẩm nào? | Ảnh cho trẻ ăn chung chung, không cho thấy trẻ bị sốt phát ban hay các thực phẩm trong bài |
| Insufficient | Honda City 2026 "lột xác" mạnh, chốt lịch ra mắt… | Ảnh xe phù hợp, nhưng chữ hiển thị ghi năm 2027 khác tiêu đề và không chứng minh được thông tin ra mắt |

- **Insufficient là ảnh không đủ để xác nhận điều tiêu đề nói.** Ảnh chung chung hoặc minh họa (cảnh công an, ảnh cho trẻ ăn) không xác định được người, vụ việc hay chi tiết cụ thể; một mẫu có ảnh đúng chủ đề nhưng chữ trong ảnh lệch năm với tiêu đề. Điều này khớp với việc mô hình chỉ nhìn ảnh đã đạt AUC Insufficient 0,756 và fusion đạt 0,795: đặc điểm của bức ảnh đủ để nhận ra lớp này, và việc ghép với tiêu đề cải thiện thêm.
- **Inconsistent là ảnh sai đối tượng, sai dự án hoặc không thể hiện sự kiện** (dự án Hai Van Bay thay cho Làng Vân, hai huấn luyện viên thay cho đội ngũ phân tích, cầu thủ ăn mừng thay cho truyền thông chế nhạo). Hai mẫu (Vinhomes, Isaac–Đông Nhi) cần đọc chữ trong ảnh hoặc nhận diện người cụ thể, việc mà CLIP ViT-B/32 đóng băng có thể khó làm; chưa kiểm chứng trên dữ liệu này.
- **Ranh giới hai lớp hiếm mờ.** Mẫu MU (ảnh hai huấn luyện viên, Inconsistent) và mẫu sốt phát ban (ảnh cho trẻ ăn, Insufficient) đều là ảnh minh họa không thể hiện nội dung tiêu đề; nhãn khác nhau ở chỗ ảnh Inconsistent có chủ thể hoặc chi tiết rõ ràng khác với bài, còn ảnh Insufficient chỉ chung chung.
- Chỉ 8 mẫu nên chỉ mang tính định tính.

## 5. Hạn chế và rủi ro

- **Mẫu hiếm vẫn ít.** 113 mẫu hiếm ở validation và 114 ở test; macro-F1 dao động ±0,01–0,03 và F1 từng lớp hiếm đều dưới 0,08.
- **Thứ hạng mô hình không ổn định giữa các lần chạy.** Khi đổi split, AUC_any của TF-IDF chỉ tiêu đề giảm 0,071 và macro-F1 của HistGB giảm 0,017; mỗi mô hình chỉ huấn luyện một lần (seed 42), nên không tách được ảnh hưởng của dữ liệu và của ngẫu nhiên.
- **Ngưỡng tối ưu có thể ngoài lưới.** Mô hình chỉ cosine (Inconsistent −6) và chỉ ảnh (Insufficient −6) chọn bias chạm biên, CLIP-text chọn −5,25.
- **Encoder đóng băng, chỉ CLIP ViT-B/32.** Kết quả phản ánh cách làm này, không phải giới hạn của bài toán.
- **Cosine CLIP có dải hẹp** (trung bình 0,245–0,264, độ lệch chuẩn 0,031–0,037).
- **Caption không dùng được** (71,2% rỗng).
- **Cross-domain nhiễu** do nhiều nhóm chỉ có 8–25 mẫu hiếm.
- **Chọn ngưỡng trên validation có xu hướng cho số tuned cao hơn trên test.** Chênh lệch val–test (ví dụ 0,360 xuống 0,334 ở LR 9 đặc trưng; 0,388 xuống 0,356 ở fusion MLP) cho thấy phần nào là quá khớp vào validation.
- **Chưa có độ đồng thuận nhãn.** Bản audit mù 347 dòng đã xuất (validation 173, test 174: toàn bộ mẫu hiếm cộng 60 mẫu Consistent mỗi tập) nhưng chưa có dòng nào được gán lại hợp lệ, nên chưa tính được mức đồng thuận giữa nhãn và người kiểm tra.
