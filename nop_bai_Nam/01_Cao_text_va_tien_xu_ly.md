# Báo cáo chi tiết 1 – Cào và tiền xử lý văn bản (Mức 2)

**Người thực hiện:** Nam · **Thời gian:** cào 16–17/10/2026, tiền xử lý 18/10/2026
**Đầu ra chính:** 28.000 bài thô (7 báo × 4.000), 27.935 bài sạch × 35 cột, giai đoạn 01/2022 – 10/2026
**Mã nguồn:** `crawler/` (cào, gộp, thống kê) · notebook `notebooks/1_clean_text.ipynb` (làm sạch)

---

## 1. Mục tiêu

Nhóm chia 20 báo thành 3 mức theo mức độ "câu view" thường gặp. Mức này chỉ dùng để **lấy mẫu cho đa dạng**, không phải nhãn: nhãn clickbait được gán cho từng tiêu đề. Tôi phụ trách **Mức 2 (nửa clickbait)** với 5 nguồn chính (VnExpress, Tuổi Trẻ, Thanh Niên, Dân Trí, VietNamNet) và 2 nguồn dự phòng (Znews, Tiền Phong).

| Tiêu chí | Mục tiêu | Lý do |
|---|---|---|
| Quy mô | 28.000 bài = 7 nguồn × 4.000 | Đủ để gán nhãn và còn dữ liệu cho các bước sau |
| Thời gian | 01/2022 – 10/2026, chia đều theo năm; 2026 lấy trọng số 0,8 vì mới có khoảng 10 tháng | Tránh lệch về một giai đoạn hay một sự kiện lớn |
| Chủ đề | Chia đều 10 chuyên mục chuẩn hoá | Để mô hình học **cách đặt tiêu đề**, không học **chủ đề** |
| Chất lượng | Có tiêu đề, ngày đăng nằm trong khoảng, nội dung ≥ 300 ký tự, không trùng | Loại trang video, phóng sự ảnh, tỉ số bóng đá |
| Đạo đức | Tuân thủ `robots.txt`, giãn cách 1–5 giây/request, không lách chặn | Dữ liệu chỉ dùng cho môn học |

**Định dạng.** Mỗi bài thô có 15 trường:

`id, source, url, category, published_date, author, title, sapo, content, crawl_time, ghi_chu, og_title, og_title_diff, category_norm, source_level`

Các quy ước:
- `id` = 16 ký tự đầu của SHA-1 trên URL đã chuẩn hoá. Nhờ vậy ba người cào riêng mà không trùng id.
- Văn bản ở dạng Unicode NFC. Ngày giờ theo ISO 8601, giờ Việt Nam. CSV ghi UTF-8 có BOM.
- `ghi_chu` chứa các cờ chất lượng: `sapo_from_meta`, `content_fallback`, `media_page`, `retitled`, …
- `og_title` là tiêu đề khi chia sẻ lên mạng xã hội. Bài nào có `og_title` khác `title` cho ta một cặp tiêu đề tự nhiên của cùng một nội dung.

## 2. Quy trình cào

![Sơ đồ cào](figures/cao_text/so_do_cao.png)

Pipeline có 4 bước. Mỗi bước ghi kết quả ra file riêng, nên chạy lại được từng bước:

1. **Tìm URL bài cũ.** RSS chỉ có khoảng 50 bài mới nhất nên không dùng được. Cách tìm URL tuỳ báo:
   - Sitemap theo thời gian: Tuổi Trẻ, Thanh Niên, Dân Trí, Tiền Phong; riêng Znews phải tự ghép URL sitemap theo ngày.
   - Trang lưu trữ theo ngày: VnExpress.
   - Lật trang chuyên mục kết hợp nội suy số trang theo tháng: VietNamNet.
2. **Lấy mẫu phân tầng** theo năm × chuyên mục, seed 42. Lấy dư (4.800–6.500 URL mỗi báo) rồi cắt về 4.000 khi gộp.
3. **Tải HTML** qua `PoliteSession`:
   - Đọc `robots.txt`, giãn cách theo từng domain.
   - Bị 429/403 thì delay ×2 (tối đa ×8). Lỗi thì thử lại sau 5 / 15 / 45 giây.
   - HTML gốc được lưu nén, nên khi sửa parser **chỉ cần parse lại, không phải tải lại**.
4. **Parse** theo thứ tự ưu tiên: JSON-LD (`NewsArticle`) → thẻ meta `og:*` → CSS selector riêng của từng báo. Trường nào phải lấy bằng cách dự phòng thì ghi cờ vào `ghi_chu`.

**Test mode bắt buộc.** Trước khi chạy thật, crawler cào thử 10 bài rải đều 2022–2026. Báo chỉ PASS khi `robots.txt` cho phép, ≥ 80% bài hợp lệ và có URL ở ≥ 4/5 năm. Báo chưa PASS thì không được chạy thật.

### 2.1. Ba phiên bản crawler

| | v1 | v2 | v3 |
|---|---|---|---|
| Tìm URL | Phân trang chuyên mục, nội suy số trang | **Sitemap theo thời gian** (khai báo trong `robots.txt`, có từ 2011) | Sitemap + tự ghép URL sitemap theo ngày |
| Nguồn PASS | 2/5 | 5/5 | 7/7 |
| Giãn cách | Cố định 1–2 s | Tự giảm tốc khi bị 429, delay riêng từng báo | Như v2 |
| Tách lỗi parser khỏi bài không có chữ | Không | Không | Có (cờ `media_page`) |

**Vì sao v1 thất bại:**
- Tuổi Trẻ và Thanh Niên đọc nhầm mã chuyên mục: mọi chuyên mục ra cùng một danh sách.
- Dân Trí chỉ phân trang được khoảng 30 trang, và `robots.txt` cấm một phần trang danh sách.
- Wayback Machine trả 503/504 liên tục.

Test mode bắt được các lỗi này trước khi tốn hàng giờ chạy thật. Parser không có lỗi: Tuổi Trẻ và Dân Trí đạt 10/10 bài hợp lệ. Lỗi chỉ nằm ở khâu tìm URL.

### 2.2. Khó khăn khi chạy thật và cách xử lý

| Vấn đề | Xử lý |
|---|---|
| Sitemap của Tuổi Trẻ, Thanh Niên không cho biết chuyên mục | Lấy dư 6.500 URL theo năm; sau khi parse mới cân bằng chuyên mục và cắt về 4.000 |
| Dân Trí trả 429 | Tự giảm tốc theo domain; Dân Trí đặt riêng 3–5 giây/request |
| Phải tắt máy giữa chừng | Mọi bước chạy tiếp được; ghi file tạm rồi đổi tên để không để lại file hỏng |
| Index sitemap của Znews chỉ liệt kê từ 12/2023 | File sitemap ngày cũ vẫn tải được, nên crawler tự ghép URL cho 2 ngày mỗi tháng |
| Bài cũ của Znews chuyển hướng sang `*.zingnews.vn` | Chuẩn hoá về `znews.vn`; gắn cờ `retitled` cho bài Znews đặt lại tiêu đề |
| Thanh Niên có 0 bài Pháp luật | Breadcrumb có hai cấp, sửa để lấy cấp 2; parse lại từ HTML đã lưu được 248 bài |
| Tiền Phong test chỉ 7/10 bài hợp lệ | Bỏ khối bài liên quan và quảng cáo; thêm cờ `media_page` cho trang ảnh/video |
| `og_title` còn đuôi tên báo ("- VnExpress") | Cắt đuôi theo từ khoá của từng báo; thêm cột `og_title_diff` |

## 3. Kết quả cào

### 3.1. Phễu cào theo nguồn

| Nguồn | Cách tìm URL | URL tìm được | Lấy mẫu | Tải OK | Hợp lệ | % hợp lệ |
|---|---|---:|---:|---:|---:|---:|
| vnexpress.net | Lưu trữ theo ngày | 33.784 | 4.800 | 4.800 | 4.588 | 95,6% |
| tuoitre.vn | Sitemap 5 ngày | 92.634 | 6.500 | 6.500 | 6.380 | 98,2% |
| thanhnien.vn | Sitemap 5 ngày | 157.090 | 6.500 | 6.500 | 6.142 | 94,5% |
| dantri.com.vn | Sitemap tháng | 165.000 | 4.800 | 4.799 | 4.724 | 98,4% |
| vietnamnet.vn | Phân trang | 23.381 | 4.800 | 4.800 | 4.561 | 95,0% |
| znews.vn | Sitemap ngày | 13.283 | 6.500 | 5.804 | 5.283 | 91,0% |
| tienphong.vn | Sitemap tháng | 47.943 | 6.500 | 6.500 | 5.653 | 87,0% |
| **Tổng** | | **533.115** | **40.400** | **39.703** | **37.331** | **94,0%** |

**Lý do bị loại:**
- Nội dung < 300 ký tự: 1.063 bài.
- Trang ảnh/video: 1.267 bài.
- Ngoài khoảng thời gian: 30 bài.
- Không có ngày: 12 bài.

Ngoài ra Znews có 696 bài đã bị báo gỡ (trả về 404).

### 3.2. Bản gộp 28.000 bài

Mỗi nguồn có đúng **834 / 833 / 833 / 833 / 667** bài cho các năm 2022 → 2026, khớp tỉ lệ đặt ra.

![Nguồn × chuyên mục](figures/cao_text/nguon_x_chuyen_muc.png)

| Nguồn | Thời sự | Thế giới | Kinh tế | Pháp luật | Giáo dục | Sức khỏe | Đời sống | Giải trí | Thể thao | Công nghệ | Khác |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dantri | 403 | 403 | 403 | 400 | 399 | 399 | 399 | 398 | 398 | 398 | 0 |
| thanhnien | 471 | 470 | 462 | 248 | 323 | 338 | 466 | 463 | 463 | 296 | 0 |
| tienphong | 533 | 399 | 531 | 477 | 232 | 313 | 520 | 442 | 435 | 118 | 0 |
| tuoitre | 467 | 467 | 465 | 415 | 309 | 335 | 459 | 457 | 457 | 169 | 0 |
| vietnamnet | 522 | 521 | 520 | **16** | 515 | 515 | 515 | **26** | 482 | 368 | 0 |
| vnexpress | 436 | 436 | 435 | 432 | 424 | 428 | 428 | 427 | 427 | 127 | 0 |
| znews | 476 | 225 | **1.126** | 324 | 149 | 234 | 383 | 260 | 378 | 184 | 261 |

**Nhận xét:**
- Dân Trí gần như chia đều, vì chuyên mục có sẵn trong URL.
- VietNamNet gần như không có Pháp luật và Giải trí: phân trang của hai chuyên mục này chỉ đi được trang 1.
- Znews lệch về Kinh tế.
- Công nghệ thấp ở mọi nguồn, vì các báo vốn đăng ít bài mảng này.

### 3.3. Chất lượng trường dữ liệu (bản thô)

| Chỉ số | Giá trị |
|---|---|
| Thiếu tác giả | 1.669 bài (6,0%); nhiều nhất ở VietNamNet (1.042) |
| `og_title` khác `title` | 580 bài (2,1%), chủ yếu Dân Trí (6,5%) và VietNamNet (5,2%) |
| Sapo / nội dung phải lấy bằng cách dự phòng | 3.938 / 3.793 bài, gần hết là Dân Trí |
| Trung vị độ dài | Tiêu đề 13 từ; nội dung 2.536 ký tự |

## 4. Tiền xử lý văn bản

Làm trong `notebooks/1_clean_text.ipynb`, gồm 3 phần:
- **Lỗi**: 11 nhóm kiểm tra.
- **Trùng lặp**: 6 mức (toàn dòng, URL, tiêu đề cùng/khác nguồn, nội dung cùng/khác nguồn).
- **Hoàn thiện**: tạo đặc trưng, kiểm tra cuối, xuất file.

Các bước chính:
1. Chuẩn hoá ký tự: Unicode NFC, nháy cong → nháy thẳng, gạch dài → `-`, gom khoảng trắng.
2. Bỏ tiền tố tên báo trong sapo (`TTO -`, `(Dân trí) -`).
3. Bỏ dòng rác trong nội dung:
   - Dòng lặp nguyên văn ở ≥ 10 bài cùng nguồn (boilerplate).
   - Chữ ký tác giả ở cuối bài (dòng ≤ 6 từ).
4. Chuẩn hoá tác giả: bỏ kiểu VIẾT HOA toàn bộ, tách phần nguồn "Theo …", lấy lại tác giả từ chữ ký cuối bài, gắn cờ bài PR.
5. Điền ô thiếu, kèm cờ `*_imputed`. Không bịa dữ liệu.
6. Khử trùng nội dung, dò gần trùng bằng 50 từ đầu bài. Trùng trong cùng báo thì loại; trùng khác báo thì giữ và gắn cờ.
7. Thêm 20 cột đặc trưng, gồm:
   - Thời gian: `year, month, weekday, hour`.
   - Độ dài: `title_words, title_chars, sapo_words, content_chars, n_paragraphs`.
   - Các cờ: `is_pr, author_missing, dup_title_cross_source, …`.

**Nguyên tắc:**
- **Tiêu đề chỉ được chuẩn hoá ký tự, không sửa chữ**, vì đây là đối tượng gán nhãn.
- Bài bị loại được ghi ra `muc2_removed.csv` kèm lý do.
- Mọi bước đều ghi số lượng vào `nhat_ky_lam_sach.csv`.

**"Chuẩn hoá" ở đây là chuẩn hoá ký tự**, không phải chuẩn hoá số (min-max, z-score). Dữ liệu đầu vào cho mô hình là văn bản. Chuẩn hoá số chỉ cần cho các đặc trưng số khi đưa vào mô hình ML truyền thống; với Transformer, việc này do LayerNorm bên trong mô hình đảm nhận.

| Chỉ số | Thô | Sạch |
|---|---:|---:|
| Số bài | 28.000 | **27.935** (bỏ 65 bài trùng nội dung trong cùng nguồn) |
| Số cột | 15 | 35 |
| Không rõ cả tác giả lẫn nguồn bài | 1.669 | 943 (lấy lại 566 tác giả từ chữ ký cuối bài) |
| Bài PR được gắn cờ | – | 203 |
| Tác giả VIẾT HOA toàn bộ | 3.658 | 17 |
| Sapo có tiền tố tên báo | 737 | 0 |
| Nội dung còn dòng boilerplate | 802 | 0 |
| Nội dung còn chữ ký cuối bài | 842 | 11 |
| Tiêu đề còn nháy cong / gạch dài | 927 | 0 |
| Trung vị độ dài nội dung | 2.536 ký tự | 2.538 ký tự |

Trung vị độ dài nội dung gần như không đổi, cho thấy làm sạch không cắt mất nội dung thật.

## 5. Đánh giá

**Điểm mạnh**
- Dữ liệu cân bằng theo năm và chuyên mục ngay từ lúc lấy mẫu, giảm nguy cơ mô hình học chủ đề thay vì cách đặt tiêu đề.
- Pipeline chia bước, lưu HTML gốc, có test mode. Sửa parser chỉ cần parse lại (đã dùng thật cho Thanh Niên). Test mode chặn được v1 trước khi tốn hàng giờ chạy thật.
- Cào có trách nhiệm: tuân thủ `robots.txt`, tự giảm tốc khi bị giới hạn, không lách chặn.
- Tiền xử lý truy vết được hoàn toàn: có nhật ký từng bước, có file bài bị loại, và không sửa chữ trong tiêu đề.

**Điểm yếu**
- Chuyên mục chưa cân bằng hết: VietNamNet thiếu Pháp luật và Giải trí; Znews lệch về Kinh tế và có 261 bài "Khác"; Công nghệ thấp ở mọi nguồn.
- Selector của Dân Trí có thể đã lỗi thời (3.749/4.000 bài lấy sapo từ thẻ meta). Chưa đối chiếu tay đủ nhiều bài.
- Lỗi chuyên mục của VnExpress (mảng Khoa học/Số hoá phải lật trang, chỉ về tới 02/2025) không bị test mode phát hiện, vì test không thử hai chuyên mục đó.
- Các ngưỡng làm sạch (10 bài cho boilerplate, 6 từ cho chữ ký) chọn theo kinh nghiệm và kiểm tra bằng mắt, chưa đo sai số.
- Chưa khử trùng giữa các mức nguồn: cùng một tin TTXVN có thể có ở cả Mức 1 và Mức 2.

## 6. File kèm theo

| File | Nội dung |
|---|---|
| `figures/cao_text/so_do_cao.png` | Sơ đồ luồng cào |
| `figures/cao_text/*.png` | Thống kê bản gộp: nguồn × năm, nguồn × chuyên mục, theo tháng, độ dài, trường thiếu |
| `results/1_cao_text/test_mode/<báo>.json` | Kết quả test mode của 7 báo |
| `results/1_cao_text/quality_report.csv` | Báo cáo chất lượng bản gộp |
| `results/1_cao_text/thong_ke_muc2.xlsx` | Bảng thống kê bản gộp |
| `results/1_cao_text/nhat_ky_lam_sach.csv`, `muc2_removed.csv` | Nhật ký làm sạch, danh sách bài bị loại kèm lý do |
| `notebooks/1_clean_text.ipynb` | Notebook làm sạch (đã chạy, có output) |

Lệnh tái lập (chạy trong thư mục `project/`):

```bash
python -m crawler.run --site <tên> --test        # test mode, PASS mới chạy thật
python -m crawler.run --site <tên> --stage all
python -m crawler.merge --sites all --cap-per-site 4000 --out data/_merged_28k
python -m crawler.stats --merged --out data/_merged_28k
```
