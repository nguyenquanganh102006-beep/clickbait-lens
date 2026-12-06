# Demo quản trị clickbait

Giao diện local tại `http://127.0.0.1:8765/`. Flask đọc dữ liệu SQLite và hiển thị trạng thái thu thập. Worker Python thu thập, chạy suy luận và ghi dự đoán. Dữ liệu vận hành lưu trong `data/local/` của repo.

## Chạy trên Windows

Từ thư mục gốc repo nghiên cứu, dùng môi trường Python đã chạy PhoBERT v2. Cài thêm thư viện cho demo.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r demo/requirements.txt
```

Cấu hình Type lấy từ receipt `results/type-v2-round4/selected-hard-ensemble/frozen.json` và kiểm tra checksum trước khi nạp. Consistency dùng encoder ảnh SigLIP-base đã khóa revision. Worker dùng CUDA theo mặc định. Có thể thêm `--device cpu` khi máy chỉ có CPU. Các trọng số PhoBERT và SigLIP, bộ tách từ VnCoreNLP, cùng checkpoint trong receipt phải có sẵn trên máy chạy.

Tạo bundle Detection và Consistency trên bộ chia v2 nếu chưa có.

```powershell
& $py -m demo.train_models --dataset data/local/type-dataset-v2 --image-cache data/local/type-cache/image-2d8e5a15fac7b233 --output data/local/clickbait-demo-models
```

Trainer học trên train, chọn ngưỡng trên calibration, rồi chọn cấu hình theo Macro-F1 trên selection. Mỗi tác vụ có một mục dự đoán và định danh phiên bản. Consistency gồm ba đầu ra TC, TI và IC. Xem loại mô hình, Macro-F1, F1 từng lớp và số mẫu trong `data/local/clickbait-demo-models/metrics.json`.

Chạy giao diện và worker trong hai cửa sổ PowerShell.

```powershell
& $py -m demo.service serve
```

```powershell
& $py -m demo.service work --mode both --limit 4 --interval 1800
```

Worker chạy khi máy và tiến trình hoạt động. Chế độ `both` lên lịch thu bài mới và quét lịch sử. Có thể chọn `--mode live`, `--mode backfill`, thêm `--source tenmien.vn` để giới hạn nguồn, hoặc `--once` để chạy một chu kỳ. URL nhập từ giao diện vào hàng đợi ưu tiên. Lỗi tải hoặc robot được ghi theo nguồn hoặc theo URL. Dừng tiến trình bằng Ctrl+C và chạy lại để tiếp tục hàng đợi đã lưu.

### Lịch sử 2026

Backfill duyệt sitemap và sitemap index, gồm XML gzip. Chỉ nhận bài có ngày đăng đọc được thuộc năm 2026. Có thể dùng snapshot hiện có để thêm URL theo nguồn và tháng. Worker tải lại bài qua HTTP và dùng ngày đăng từ trang nguồn.

```powershell
& $py -m demo.service seed-history --snapshot ../../data_pr/labels_v2/data_v2.csv --per-source-month 2
& $py -m demo.service work --mode backfill --once --limit 10
```

Để tăng lượng bài lịch sử trong khi vẫn lấy bài mới, tăng riêng giới hạn backfill và số nguồn chạy song song. URL đã có ngày 2026 trong snapshot được ưu tiên trong hàng đợi lịch sử. Crawler vẫn đọc ngày đăng trên trang nguồn trước khi lưu.

```powershell
& $py -m demo.service seed-history --snapshot ../../data_pr/labels_v2/data_v2.csv --per-source-month 100000
& $py -m demo.service work --mode both --limit 4 --history-limit 65 --parallel-sources 10 --inference-limit 750 --interval 300
```

### Đọc dashboard

- **Tổng quan** hiển thị số đã thu, số đã chấm, tỷ lệ dự đoán clickbait theo nguồn và tháng, tần suất Type, đồng xuất hiện và độ nhất quán của ba quan hệ. Mỗi tỷ lệ đi cùng số bài có dự đoán. Tỷ lệ do mô hình dự đoán trên mẫu đã thu.
- **Bài báo** cho lọc theo nguồn, thời gian, Detection, Type và trạng thái rà. Xem nội dung, điểm và phiên bản theo tác vụ. Ghi chú rà soát và xuất CSV có nội dung, ảnh và dự đoán.
- **Nguồn thu thập** cho bật tắt nguồn, xem số bài, lượt chạy và lỗi. Registry có 23 nguồn gốc và 10 nguồn bổ sung để khảo sát. Nguồn báo có trạng thái riêng khi TLS, DNS, robots hoặc truy cập không thành công.
- Nếu ảnh không tải hoặc đọc được, TI và IC trả **Thiếu bằng chứng** cùng lý do. Điểm Detection và Consistency là điểm chuẩn hóa của mô hình. Type xuất xác suất theo từng nhãn và ngưỡng của receipt.

## Cấu hình đã chọn và kết quả kiểm tra

Detection chọn Ridge TF-IDF tiêu đề và thân bài. Consistency dùng TF-IDF, thêm embedding SigLIP với hai quan hệ có ảnh. Các đầu TC và IC chọn Ridge, đầu TI chọn SGD. Các điểm validation selection đều dùng nhãn tham chiếu v2.

| Đầu ra | Macro-F1 selection | F1 lớp Inconsistent | F1 lớp Insufficient Evidence |
| --- | ---: | ---: | ---: |
| Detection | 0,7703 | — | — |
| Type, ensemble PhoBERT v2 đã khóa | 0,5285 | — | — |
| Tiêu đề – nội dung | 0,3477 | 0,0584 | 0,0000 |
| Tiêu đề – ảnh | 0,3710 | 0,0000 | 0,1250 |
| Ảnh – nội dung | 0,3521 | 0,0000 | 0,0625 |

Type đạt 0,5261 Macro-F1 trên pseudo-test v2 ở vòng tối ưu trước. Các điểm Consistency cho thấy phát hiện lớp hiếm còn yếu. Trong giao diện, nên đọc các nhãn như kết quả mô hình phục vụ rà soát.

Pilot đã kiểm tra 15 bài thật, 45 kết quả tác vụ và 15 ảnh. Endpoint dashboard, thống kê và chi tiết bài trả dữ liệu thật. Registry giữ `yan.vn` trong 23 nguồn gốc. Trong lượt kiểm tra, chứng chỉ TLS của nguồn đã hết hạn, crawler lưu lỗi và thử lại theo lịch. Các nguồn khảo sát được chọn theo nội dung giải trí và đời sống. Dashboard báo tỷ lệ dự đoán và cỡ mẫu từng nguồn để đo sau khi thu thập.

## Khảo sát chọn 10 nguồn bổ sung

Đo bằng cùng mô hình Detection trên tối đa 16 bài gần nhất có sẵn mỗi nguồn. Chỉ xếp hạng nguồn có ít nhất 5 bài. Chọn theo cận dưới khoảng Wilson để hạn chế ưu tiên nguồn chỉ có vài bài. Nhóm 23 nguồn gốc có 36/185 bài được dự đoán clickbait (19,5%). Nhóm 10 nguồn được chọn có 59/130 bài (45,4%). Đây là kết quả trên mẫu thu thử phục vụ chọn nguồn.

| Nguồn được chọn | Dự đoán clickbait | Số bài mẫu |
| --- | ---: | ---: |
| vgt.vn | 13 | 16 |
| phunuvagiadinh.vn | 11 | 14 |
| tintuconline.com.vn | 5 | 8 |
| gamek.vn | 7 | 16 |
| 2sao.vn | 3 | 5 |
| ngoisao.vn | 5 | 16 |
| phunutoday.vn | 5 | 16 |
| tiepthigiadinh.vn | 4 | 15 |
| genk.vn | 4 | 16 |
| ngoisao.vnexpress.net | 2 | 8 |

Kết quả khảo sát có mẫu số nhỏ. Dashboard tiếp tục tính lại khi có thêm bài. Bài của nguồn ngừng khảo sát được giữ trong SQLite và có thể xem khi lọc đúng nguồn qua API.
