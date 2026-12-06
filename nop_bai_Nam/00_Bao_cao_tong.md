# Báo cáo tổng – Công việc cá nhân

**Đề tài nhóm:** Phát hiện và phân loại tiêu đề clickbait trên báo điện tử tiếng Việt
**Người thực hiện:** Nam

**Phạm vi phụ trách:**
- Giai đoạn dữ liệu: cào và tiền xử lý dữ liệu **Mức 2** (7 báo), gồm văn bản và ảnh đại diện.
- Giai đoạn mô hình: **Nhánh 2 – Phân loại kiểu clickbait (Người 2)** bằng Transformer.

Báo cáo này chỉ tóm tắt kết quả nổi bật và kết luận. Chi tiết nằm ở ba báo cáo con:

| Báo cáo con | Nội dung |
|---|---|
| [01 – Cào và tiền xử lý văn bản](01_Cao_text_va_tien_xu_ly.md) | Quy trình cào, 3 phiên bản crawler, phễu dữ liệu, làm sạch |
| [02 – Cào và tiền xử lý ảnh](02_Cao_anh_va_tien_xu_ly.md) | Trích link và tải ảnh, chuẩn hoá, ảnh mặc định, ảnh trùng, các hằng số |
| [03 – Deep learning](03_Deep_learning_phan_loai_kieu.md) | Mô hình, các thí nghiệm T2.1–T2.6 và A/B/C, phân tích lỗi, đánh giá đủ chỉ số, cross-domain, explainability |

---

## 1. Kết quả nổi bật

| Phần việc | Kết quả |
|---|---|
| Cào văn bản | Tìm 533.115 URL → tải 39.703 bài → chọn **28.000 bài** (7 báo × 4.000), cân bằng theo năm (01/2022 – 10/2026) và 10 chuyên mục |
| Tiền xử lý văn bản | **27.935 bài × 35 cột**. Mọi bước sửa và loại đều có nhật ký; tiêu đề không bị sửa chữ |
| Cào ảnh | **27.889 ảnh đại diện** (99,9%, 8,7 GB) trong 49 phút, không bị báo nào chặn |
| Tiền xử lý ảnh | **27.798 ảnh dùng được** (99,53% số bài), chuẩn hoá về JPEG/RGB, cạnh dài ≤ 800 px, còn 2,2 GB |
| Phân loại kiểu clickbait | Fine-tune PhoBERT + ngưỡng riêng từng nhãn: **mAP 0,522, macro-F1 0,527** (3 seed). Ensemble 3 seed: **0,533 / 0,534**, macro-P 0,48, macro-R 0,61 |
| Đánh giá mô hình | macro-F1 theo nguồn báo từ 0,15 đến 0,59; kém nhất ở báo chính thống (0,355). Mô hình dựa chủ yếu vào tiêu đề: bỏ tiêu đề thì macro-F1 giảm từ 0,528 xuống 0,249 |

![Sơ đồ cào](figures/cao_text/so_do_cao.png)

## 2. Tóm tắt từng phần

### 2.1. Cào và tiền xử lý văn bản

- **Tìm URL bài cũ** bằng sitemap theo thời gian, trang lưu trữ theo ngày và lật trang có nội suy. Crawler qua 3 phiên bản; số báo PASS test mode tăng từ 2/5 lên 7/7.
- **Lấy mẫu phân tầng** năm × chuyên mục, để mô hình học *cách đặt tiêu đề* chứ không học *chủ đề*.
- **Cào có trách nhiệm:** tuân thủ `robots.txt`, tự giảm tốc khi bị 429, lưu HTML gốc để sửa parser mà không phải tải lại.
- **Làm sạch:** chuẩn hoá ký tự, bỏ dòng rác (boilerplate) và chữ ký tác giả, chuẩn hoá tác giả, khử trùng, thêm 20 cột đặc trưng. Trung vị độ dài nội dung gần như không đổi (2.536 → 2.538 ký tự), tức không cắt mất nội dung thật.

### 2.2. Cào và tiền xử lý ảnh

- Trích link ảnh từ HTML đã lưu, nên không tốn thêm request.
- Tải song song 7 báo, có giới hạn tốc độ. Sửa header để CDN không tự nén ảnh sang WebP.
- Chuẩn hoá 5 định dạng và 4 chế độ màu về JPEG/RGB. Phát hiện 91 ảnh mặc định/logo bằng sha1 và dHash. Gom ảnh trùng vào `image_group` để chống rò rỉ khi chia train/test.
- Độ sáng và độ tương phản **không** phân biệt được clickbait. Muốn dùng ảnh thì cần đặc trưng ở mức nội dung (CNN, CLIP).

### 2.3. Deep learning – phân loại 5 kiểu clickbait (đa nhãn)

| Câu hỏi | Kết quả |
|---|---|
| Đóng băng encoder hay fine-tune? | Fine-tune hơn **+0,156 mAP** (cùng đầu vào tiêu đề + nội dung) |
| PhoBERT hay XLM-R? | **PhoBERT** hơn +0,015 macro-F1 (có ý nghĩa thống kê), lại nhẹ hơn (135M so với 278M tham số) |
| Hàm loss nào? | Focal/ASL chỉ tăng mAP nhẹ (+0,009). Sau khi chọn ngưỡng, mọi loss cách nhau ≤ 0,003 macro-F1 |
| Chọn ngưỡng thế nào? | Ngưỡng riêng từng nhãn học trên validation: **+0,07 macro-F1**, cải tiến lớn nhất |
| Chỉ tiêu đề hay cả nội dung? | Khi đóng băng: **chỉ tiêu đề** tốt hơn hẳn (+0,137 mAP). Khi fine-tune: thêm nội dung chỉ +0,013 mAP, macro-F1 không khác biệt có ý nghĩa, mà chậm hơn 3,3 lần |
| Train lâu hơn có tốt hơn? | Không. Mô hình overfit sau epoch 2; chạy 8 epoch kém hơn 4 epoch có ý nghĩa (−0,009 mAP) |
| Cần bao nhiêu dữ liệu? | Fine-tune chỉ vượt "đóng băng + chỉ tiêu đề" khi có từ khoảng 8–9 nghìn bài trở lên |
| Đổi siêu tham số? | Trong 7 biến thể, không biến thể nào tốt hơn mốc. lr 5e-5, mean pooling và batch 64 kém hơn có ý nghĩa. `max_length` 128 kém không đáng kể (−0,004 mAP) mà nhanh hơn 1,75 lần |
| Precision hay recall? | Mô hình thiên về recall (0,61 so với 0,48). Exact match không dùng để chọn mô hình được: đoán toàn 0 đã đạt 0,726 |
| Tổng quát hóa giữa các nguồn báo? | Kém ở báo chính thống (macro-F1 0,355 so với 0,557 ở báo giải trí). Nguyên nhân gồm cả prompt gán nhãn lẫn văn phong của nguồn báo |
| Mô hình dựa vào đâu? | Occlusion: chủ yếu tiêu đề, đúng các từ của định nghĩa nhãn (`?`, bí ẩn, bất ngờ, sốc, khóc). `misleading` không có từ nào quyết định |

## 3. Kết luận

1. Đã xây dựng bộ dữ liệu Mức 2 gồm **27.935 bài sạch** cân bằng theo năm và chuyên mục, kèm **27.798 ảnh đại diện** đã chuẩn hoá. Mọi bước đều tái lập được và có nhật ký.
2. **Mô hình phân loại kiểu clickbait:**
   - Điểm cao nhất: fine-tune PhoBERT, đầu vào tiêu đề + nội dung, BCE, ngưỡng riêng từng nhãn (mAP 0,522, macro-F1 0,527).
   - Khi triển khai hoặc khi ít dữ liệu: **chỉ dùng tiêu đề**. Kết quả gần như ngang mà nhanh hơn 3,3 lần.
3. **Chọn ngưỡng trên validation quan trọng hơn chọn hàm loss.**
4. **Điểm nghẽn hiện tại là chất lượng nhãn**, không phải lượng dữ liệu hay siêu tham số:
   - Nhãn `misleading_presentation` chỉ đạt AP khoảng 0,16, recall 29%.
   - Mô hình kém hẳn trên phần dữ liệu gán bằng prompt `v4.1` (mAP 0,38 so với 0,57 trên phần `fast-v1`).
   - Explainability củng cố điều này: nhiều lỗi "nặng nhất" là tiêu đề tin tức bình thường nhưng lại mang nhãn clickbait, và các tiêu đề cùng dạng câu hỏi lúc có nhãn lúc không.
5. **Khả năng tổng quát hóa còn hạn chế ở báo chính thống**, nơi clickbait hiếm và kín đáo. Đánh giá hiện mới theo nhóm trên cùng một mô hình, chưa train trên nhóm báo này rồi test trên nhóm báo khác.

## 4. Điểm mạnh và điểm yếu

**Điểm mạnh**
- Dữ liệu cân bằng ngay từ khâu lấy mẫu. Pipeline cào chia bước, có test mode bắt buộc, cào có trách nhiệm.
- Mọi ngưỡng tiền xử lý (văn bản và ảnh) đều chốt từ phân bố dữ liệu thật và đều truy vết được.
- Thí nghiệm có kiểm soát: mỗi lần chỉ đổi một yếu tố, cùng tập test, có kiểm định paired bootstrap. Kết luận lặp lại được qua hai đợt dữ liệu (28 nghìn và 52 nghìn bài).
- Đưa ra được khuyến nghị thực tế: chọn ngưỡng, dùng mô hình chỉ tiêu đề khi triển khai, ngưỡng dữ liệu tối thiểu để fine-tune.
- Đánh giá mô hình đủ chỉ số, theo nguồn báo và chuyên mục, có explainability chạy trên chính mô hình nộp.

**Điểm yếu**
- Chuyên mục chưa cân bằng hết (VietNamNet thiếu Pháp luật và Giải trí). Parser của Dân Trí cần đối chiếu lại.
- Ảnh mới được làm sạch, chưa có thí nghiệm nào chứng minh ảnh giúp phân loại.
- Phần lớn thí nghiệm chỉ chạy 1 seed. Mô hình chỉ đọc 256 token đầu và hiệu chỉnh xác suất kém.
- Nhãn do LLM sinh bằng hai prompt lệch nhau; chưa có người gán lại nhãn để đo độ nhiễu.
- Cross-domain mới là đánh giá theo nhóm. Explainability chỉ bỏ từng từ một (occlusion), chưa dùng SHAP đầy đủ.

## 5. Hướng phát triển

- Đo độ đồng thuận giữa hai prompt gán nhãn trên khoảng 100–200 bài; cân nhắc gộp hoặc bỏ nhãn `misleading_presentation`.
- Xây mô hình đối chiếu tiêu đề với nội dung cho nhãn `misleading`.
- Dùng ảnh đã chuẩn hoá cho hướng đa phương thức (đặc trưng CLIP/CNN), chia tập theo `image_group`.
- Chạy thêm seed, thử các cách chống overfit (weight decay, layer-wise lr decay).
