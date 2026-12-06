# Báo cáo chi tiết 2 – Cào và tiền xử lý ảnh đại diện

**Người thực hiện:** Nam
**Bộ dữ liệu:** 27.929 bài đã làm sạch văn bản và có nhãn, lấy từ 7 báo Mức 2
**Đầu ra chính:** 27.798 ảnh dùng được (99,53% số bài), JPEG/RGB, cạnh dài ≤ 800 px, tổng 2,2 GB
**Mã nguồn:** `crawler/images.py`, `crawler/image_download.py` · notebook `notebooks/2_clean_image.ipynb`

---

## 1. Mục tiêu và quy trình

Lấy **ảnh đại diện** của mỗi bài để phục vụ hướng đa phương thức (ảnh + văn bản).

| Bước | Công cụ | Việc làm | Đầu ra |
|---|---|---|---|
| 1. Trích link ảnh | `python -m crawler.images extract` | Đọc lại HTML đã lưu khi cào văn bản, **không gửi thêm request nào**. Ảnh đại diện lấy từ `og:image`; không có thì lấy ảnh đầu tiên trong bài. Chỉ lấy chú thích nếu nó khớp đúng ảnh đại diện | `image_meta.csv` |
| 2. Tải ảnh | `python -m crawler.images download` | Mỗi bài 1 ảnh, giữ nguyên file gốc. Chạy song song 7 báo, mỗi báo 3 kết nối, tối đa 3 ảnh/giây (Dân Trí 2 ảnh/giây). Đuôi file đặt theo nội dung thật của file. Chạy tiếp được sau khi bị ngắt | `images/files/<báo>/<id>_1.<đuôi>` |
| 3. Làm sạch | `2_clean_image.ipynb` | Khảo sát dữ liệu để chốt hằng số; đánh dấu ảnh hỏng, ảnh mặc định, ảnh trùng; chuẩn hoá định dạng và kích thước | `images_clean/…/<id>_1.jpg`, `image_clean.csv` |
| 4. Thống kê | Phần 4 của notebook | Tổng hợp số liệu, vẽ biểu đồ | `thong_ke_anh.xlsx`, `figures/*.png` |

Sơ đồ chung của cả hai luồng văn bản và ảnh: `figures/cao_text/so_do_cao.png` (nhánh màu tím).

**Nguyên tắc:**
- Không sửa ảnh gốc. Ảnh sạch được ghi ra thư mục riêng.
- Không loại bài vì lỗi ảnh. Ảnh lỗi chỉ bị đánh dấu `image_ok = 0`, kèm lý do.
- Mọi ngưỡng đều chốt sau khi xem phân bố dữ liệu thật.

## 2. Kết quả cào ảnh

| Chỉ số | Giá trị |
|---|---|
| Bài có link ảnh | 27.907 / 27.929 (99,92%) |
| Tải thành công | 27.889 ảnh (99,9%), 8,7 GB |
| Thời gian | 49 phút, trung bình 9,4 ảnh/giây, **0 lỗi 429/403** (không báo nào chặn) |
| Tải lỗi | 18 ảnh: 12 link chết (404), 6 ảnh GIF của VietNamNet nặng trên 15 MB |
| Có chú thích khớp ảnh | 30,3% số bài, từ 5% ở VietNamNet đến 59% ở Znews |

**Định dạng gốc rất lẫn lộn:**
- JPEG 73%, WebP 15% (gần như toàn bộ Tiền Phong), PNG 11%, GIF 0,7% (149 ảnh động), AVIF 4 ảnh.
- Chế độ màu: RGB 25.104, RGBA 2.535, P 233, L (xám) 17.

**Vấn đề kỹ thuật:** CDN của Dân Trí và VnExpress tự nén ảnh sang WebP nếu request khai báo là trình duyệt nhận được WebP. Tôi sửa header để không khai báo WebP, nhờ đó tải được file JPEG gốc.

![Phễu ảnh](figures/anh/pheu_anh.png)

## 3. Tiền xử lý ảnh

Notebook chia phần giống notebook văn bản: 0 Chuẩn bị · 1 Lỗi · 2 Trùng lặp · 3 Chuẩn hoá và xuất file · 4 Thống kê.

| Bước | Vấn đề | Xử lý | Số ảnh |
|---|---|---|---:|
| Thiếu ảnh | Bài không có ảnh hoặc tải lỗi | Đánh dấu không dùng được | 40 |
| File hỏng | Giải mã đầy đủ toàn bộ ảnh | Không phát hiện file hỏng | 0 |
| Định dạng | 5 định dạng khác nhau | Ghi lại thành JPEG chất lượng 90 | 7.437 |
| Ảnh động | Khung đầu có thể đen hoặc mờ | Lấy khung giữa | 149 |
| Màu | RGBA, P, L; vùng trong suốt sẽ thành nền đen nếu chuyển thẳng | Ghép lên nền trắng rồi chuyển về RGB | 2.785 |
| Kích thước | Cạnh dài từ 240 đến 6.240 px | Thu nhỏ giữ tỉ lệ, cạnh dài ≤ 800 px | 25.006 |
| Ảnh mặc định / logo | Ảnh xám mặc định của VnExpress, 5 bản logo VietNamNet, ảnh giữ chỗ của Thanh Niên | Nhận diện bằng sha1 và dHash, đánh dấu không dùng được | 91 |
| Ảnh trống một màu | Độ lệch chuẩn điểm ảnh < 5 | Chỉ gặp ảnh mặc định, đã đánh dấu ở bước trên | 0 |
| Trùng lặp | Cùng link / cùng sha1 / dHash cách ≤ 2 bit | Gắn cờ, gom vào `image_group` | 180 / 165 |
| Gắn cờ khác | Ảnh nhỏ < 224 px; tỉ lệ khung ngoài 1,0–2,2 | Gắn cờ, ảnh vẫn được dùng | 66 / 12 |

**Cách nhận ra ảnh logo / ảnh mặc định:**
- Cùng một sha1 xuất hiện ở nhiều bài có **chủ đề lung tung** thì đó là logo hoặc ảnh mặc định.
- Nhiều bài **cùng chủ đề** (World Cup, xổ số) dùng chung ảnh thì đó là ảnh minh hoạ chung, giữ lại.
- Kết hợp thêm tên file trong URL, độ lệch chuẩn thấp và xem tận mắt.
- Không tin vào chữ `logo` trong URL: Tuổi Trẻ đặt tên ảnh thật là `logo-…`. Cờ cũ của crawler dựa vào chữ này đã bắt nhầm khoảng 50 ảnh thật.

**sha1 và dHash:**
- **sha1** là "vân tay" của file. Hai file chỉ cùng sha1 khi giống nhau đến từng byte.
- **dHash** so hình ảnh, cho khoảng cách 0–64 bit. Nhờ đó bắt được các bản đã đổi cỡ hoặc nén lại, ví dụ 5 bản logo khác nhau của VietNamNet.

### 3.1. Hằng số đã chốt

Cách chốt chung: xem phân bố (p1 / p5 / trung vị / p95 / p99) → đếm số ảnh bị cắt ở từng giá trị ứng viên → xem tận mắt các ảnh quanh ngưỡng → chốt.

| Hằng số | Giá trị | Lý do |
|---|---|---|
| `MAX_SIDE` | 800 | Ảnh gốc chủ yếu 1200×630. Thu về 800 thì cạnh ngắn còn khoảng 420 px, lớn hơn cỡ đầu vào 224 / 336 / 384 của CNN và ViT |
| `JPEG_QUALITY` | 90 | Khoảng 80 KB/ảnh, PSNR trung vị 39,1 dB. Lên 95 thì dung lượng tăng 40% mà PSNR chỉ thêm khoảng 2 dB |
| `MIN_W, MIN_H` | 224 | Ảnh nhỏ hơn cỡ đầu vào nhỏ nhất của mô hình sẽ phải phóng to |
| `RATIO_MIN, RATIO_MAX` | 1,0 – 2,2 | Chỉ bắt ảnh dọc và banner; tỉ lệ phổ biến nhất là 1,90 và 1,78 |
| `BLANK_STD` | 5 | Ảnh thật có độ lệch chuẩn thấp nhất là 5,6. Ảnh giữ chỗ (6–7,4) không tách được bằng ngưỡng này nên bắt bằng sha1 |
| `NEAR_DUP_BITS` | 2 | Xem tận mắt: các cặp cách 0–2 bit đều là cùng ảnh; từ 3 bit bắt đầu ghép nhầm |

### 3.2. Kết quả

| | Trước | Sau |
|---|---|---|
| Ảnh dùng được | 27.889 | **27.798 (99,53% số bài)** |
| Định dạng / màu | 5 định dạng, 4 chế độ màu, có ảnh động | JPEG, RGB, ảnh tĩnh |
| Kích thước trung vị | 1200×630 | 800×420 |
| Dung lượng | 8,7 GB | **2,2 GB** (giảm khoảng 4 lần) |

![Kích thước trước và sau](figures/anh/kich_thuoc_truoc_sau.png)

### 3.3. Quan sát cho bước mô hình

- **Tỉ lệ có ảnh cân bằng giữa hai nhãn** (nhãn 0: 99,51%, nhãn 1: 99,63%), nên mô hình ảnh không bị lệch nhãn vì thiếu ảnh.
- **Độ sáng và độ tương phản không phân biệt được clickbait.** Trung vị độ sáng 122,6 so với 122,0; độ tương phản 59,8 ở cả hai nhãn. Muốn khai thác ảnh thì cần đặc trưng ở mức nội dung (CNN, CLIP).
- **Rủi ro rò rỉ thông tin:**
  - Tỉ lệ khung gần như cho biết ảnh thuộc báo nào (VnExpress 98,6% là 16:9). Khi train nên center crop hoặc resize thẳng, không thêm viền (letterbox).
  - Khi chia train/test phải chia theo `image_group` (27.599 nhóm), để cùng một ảnh không nằm ở cả hai tập.

![Độ sáng và độ tương phản theo nhãn](figures/anh/do_sang_tuong_phan_theo_nhan.png)

## 4. Đánh giá

**Điểm mạnh**
- Tận dụng HTML đã lưu để trích link nên không tốn thêm request. Tải nhanh (49 phút) mà không bị báo nào chặn.
- Gần như không mất dữ liệu (99,53%). Giảm dung lượng 4 lần mà vẫn đủ độ phân giải cho các mô hình phổ biến.
- Mọi hằng số đều có căn cứ từ dữ liệu thật. Ảnh gốc được giữ nguyên, nên làm lại với ngưỡng khác được.
- Chỉ ra trước các rủi ro rò rỉ (tỉ lệ khung, ảnh trùng) để người làm mô hình đa phương thức tránh.

**Điểm yếu**
- Chỉ lấy 1 ảnh đại diện mỗi bài; ảnh trong thân bài chưa được dùng.
- Chú thích ảnh chỉ có ở 30% số bài, nên khó dùng làm đặc trưng chung.
- `NEAR_DUP_BITS = 2` là ngưỡng chặt, trong khi chỗ trũng của phân bố nằm ở khoảng 4–5 bit. Vì `image_group` dùng để chống rò rỉ, nên cân nhắc nới lên 4.
- Nhận diện ảnh mặc định dựa vào kiểm tra bằng mắt; có thể còn sót logo của báo khác chưa gặp.
- Chưa có thí nghiệm nào chứng minh ảnh giúp phân loại clickbait. Thống kê ở mức điểm ảnh chỉ cho tín hiệu rất yếu.
- Một số chỗ trong notebook chưa khớp với code: phần chữ của mục 3.5 ghi "≤ 640" trong khi code dùng 800; tiêu chí JPEG ghi "≥ 40 dB" trong khi mức 90 chỉ đạt 39,1 dB.

## 5. File kèm theo

| File | Nội dung |
|---|---|
| `figures/anh/*.png` | Phễu ảnh, định dạng theo báo, kích thước trước và sau, độ sáng / độ tương phản theo nhãn |
| `results/2_anh/download_report.txt`, `image_meta_report.txt` | Báo cáo trích link và tải ảnh |
| `results/2_anh/nhat_ky_lam_sach_anh.csv` | Nhật ký từng bước làm sạch |
| `results/2_anh/image_unusable.csv` | Danh sách ảnh không dùng được, kèm lý do |
| `results/2_anh/thong_ke_anh.xlsx` | Bảng thống kê ảnh |
| `notebooks/2_clean_image.ipynb` | Notebook làm sạch ảnh (đã chạy, có output) |
