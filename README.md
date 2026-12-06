# Clickbait Lens

Clickbait Lens phân tích bài báo tiếng Việt theo ba tác vụ: phát hiện clickbait, phân loại năm kiểu clickbait và kiểm tra tính nhất quán giữa tiêu đề, thân bài và ảnh. Kho này chứa công cụ gán nhãn, code nghiên cứu và dashboard demo.

| Muốn làm gì | Chạy hoặc xem ở đâu |
| --- | --- |
| Gán nhãn bằng giao diện Streamlit | [Công cụ gán nhãn](#công-cụ-gán-nhãn) · cổng 8501 |
| Chạy gán nhãn hàng loạt bằng Gemini | [Worker Gemini](#worker-gemini) |
| Xem bài và dự đoán của mô hình | [Dashboard demo](#dashboard-demo) · cổng 8765 |
| Tái lập thực nghiệm | [Dữ liệu và kết quả](#dữ-liệu-và-kết-quả) |

## Lấy mã nguồn

Chạy các lệnh từ thư mục gốc repo. Python 3.11 trở lên cho công cụ gán nhãn. Với dashboard và worker suy luận, dùng môi trường Python 3.12 có PyTorch tương thích phần cứng.

```powershell
git clone --branch main https://github.com/nguyenquanganh102006-beep/clickbait-lens.git
cd clickbait-lens
```

## Công cụ gán nhãn

**Windows (PowerShell)**

```powershell
.\scripts\setup_windows.bat
.\scripts\run_windows.bat
```

**macOS hoặc Linux**

```sh
sh scripts/setup_unix.sh
sh scripts/run_unix.sh
```

Mở <http://127.0.0.1:8501>. Trong **Kết nối AI**, chọn Gemini hoặc OpenAI, chọn model có hỗ trợ ảnh và đầu ra có cấu trúc rồi nhập key. Trong **Gán nhãn đa phương thức**, chọn CSV và thư mục ảnh. CSV cần các cột `article_id`, `title`, `content`, `image_path`. Nếu `image_path` là `images/a_1.jpg`, chọn thư mục gốc chứa `images/`. Chạy thử vài bài, kiểm tra bằng chứng và hàng chờ review, rồi tải CSV kết quả. Chế độ mô phỏng dùng để thử giao diện.

Luồng rà kỹ v4.1 ghi nhãn Detection, năm Type và ba quan hệ TC/TI/IC. Hai lượt đánh giá được dùng để lấy đồng thuận theo từng target, có thể thêm lượt phân xử. Giữ Unknown khi thiếu căn cứ và dùng `label_mask_json` để biết trường nào có thể sử dụng. Xem [hướng dẫn gán nhãn](docs/labeling/LABELER.md) và [quy trình kiểm tra](docs/labeling/ANNOTATION.md).

### Worker Gemini

Sau khi cài tool, trên Windows chạy:

```powershell
.\scripts\run_gemini_autonomous.bat
```

Nhập API key ở lời nhắc ẩn. Cấu hình mặc định đọc `../data_pr/clean_final/data.csv` và ảnh tương ứng, lọc bài của Nguyễn Minh Tuấn rồi ghi `../data_pr/clean_final/data_tuan_labeled.csv`. Với bố cục khác, chạy script Python trực tiếp và đặt đường dẫn cùng người thu thập:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/run_gemini_autonomous.py --csv D:/datasets/clean_final/data.csv --image-root D:/datasets/clean_final --contributor "Nguyễn Minh Tuấn" --destination D:/datasets/clean_final/data_tuan_labeled.csv
```

Luồng hàng loạt mặc định dùng một lượt mỗi bài. Nó lưu checkpoint, giữ kết quả đã ghi khi hết quota và tiếp tục từ checkpoint ở lần sau. Tiến độ mặc định ở `data/output/tuan_run/`. Dùng một worker ghi vào cùng thư mục chạy. Xem [tham số, checkpoint và cách đổi model](docs/labeling/GEMINI_AUTONOMOUS.md).

## Dashboard demo

Dashboard Flask đọc SQLite và phục vụ lọc bài, thống kê, ghi chú rà soát và xuất CSV. Worker demo là tiến trình riêng: phát hiện URL, thu bài, chạy Detection, Type, Consistency rồi ghi dự đoán. Nó dùng checkpoint cục bộ. Worker Gemini ở mục trước phục vụ gán nhãn dữ liệu nghiên cứu.

### Cài môi trường và mở dashboard

Ví dụ Windows PowerShell. Có thể dùng môi trường nghiên cứu đã cài PyTorch. Nếu cần môi trường riêng, tạo bằng `py -3.12 -m venv .venv-demo`.

```powershell
$py = ".\.venv-demo\Scripts\python.exe"
& $py -m pip install -r requirements/type-advanced.txt -r demo/requirements.txt py_vncorenlp==0.1.4
& $py -m demo.service serve
```

Mở <http://127.0.0.1:8765/>. SQLite mặc định ở `data/local/clickbait-demo.sqlite3`. Với thư mục mới, dashboard sẽ trống cho đến khi worker ghi bài và dự đoán.

### Bật worker thu thập và suy luận

Chuẩn bị bundle `models.joblib` của Detection/Consistency và receipt ensemble Type V2 (`frozen.json`) cùng các checkpoint, config và tệp mà receipt tham chiếu. Máy chạy cần Java, VnCoreNLP, bộ PhoBERT cục bộ và SigLIP đúng revision trong bộ nhớ đệm. Receipt và config hiện có thể chứa đường dẫn tuyệt đối. Khi chuyển máy, đặt artifact và xuất lại receipt/config theo đường dẫn cục bộ, giữ nguyên mô hình và ngưỡng, rồi xác minh lại checksum. Xem [chuẩn bị bundle](demo/README.md) và [tái lập mô hình V2](docs/type_classification/TYPE_V2_OPTIMIZATION_PLAN.md).

Mở PowerShell thứ hai tại gốc repo và đặt lại `$py`. Chạy một chu kỳ trước để xác nhận đủ artifact:

```powershell
$py = ".\.venv-demo\Scripts\python.exe"
& $py -m demo.service work --mode live --limit 4 --once --device cpu
```

Khi đã thấy bài và dự đoán trong dashboard, chạy thường trực:

```powershell
& $py -m demo.service work --mode both --limit 4 --interval 300 --device cpu
```

Nếu môi trường có PyTorch CUDA, đổi `--device cpu` thành `--device cuda`. Nếu artifact nằm ở đường dẫn khác, truyền `--models <models.joblib>` và `--type-receipt <frozen.json>`. `live` thu bài mới, `backfill` quét bài lịch sử năm 2026 và `both` chạy cả hai. Có thể thêm `--source tenmien.vn` để thử một nguồn. Dừng bằng Ctrl+C và chạy lại để tiếp tục hàng đợi SQLite. Chạy một worker cho mỗi database.

## Cấu trúc thư mục

| Thư mục | Nội dung |
| --- | --- |
| `src/`, `scripts/`, `tests/` | Mã dùng chung, lệnh chạy và kiểm thử. |
| `demo/` | Dashboard, worker thu thập và suy luận, hướng dẫn vận hành. |
| `config/`, `prompts/` | Schema, taxonomy và prompt của công cụ gán nhãn. |
| `configs/`, `requirements/` | Cấu hình và thư viện bổ sung cho từng hướng thực nghiệm. |
| `data/`, `docs/`, `notebooks/` | Manifest, [mục lục tài liệu](docs/README.md) và notebook dùng với mã trong repo. |
| `research/` | Báo cáo, notebook và kết quả bàn giao theo tác vụ. |

### Báo cáo và kết quả bàn giao

- Detection: [học máy truyền thống](research/detection/classical/), [học sâu văn bản](docs/detection/DETECTION_TEXT_DL_REPORT.md) và [đa phương thức](research/detection/multimodal/).
- Type: [học máy truyền thống](research/type-classification/classical/), [Transformer](research/type-classification/transformer/) và [tối ưu V2](docs/type_classification/TYPE_V2_OPTIMIZATION_PLAN.md).
- Consistency: [báo cáo xây dựng mô hình tiêu đề–ảnh](research/consistency/title-image/REPORT_branch3_title_image_phase5_model_building_v2.md) và [báo cáo đánh giá](research/consistency/title-image/REPORT_branch3_title_image_phase6_evaluation_v2.md).

## Dữ liệu và kết quả

- [Quy ước dữ liệu và thực nghiệm](docs/research/RESEARCH_CONTRACTS.md) trình bày manifest, split, checkpoint và định dạng dự đoán.
- [Đối chứng và kết quả Type V2](docs/type_classification/TYPE_V2_OPTIMIZATION_PLAN.md) có lệnh chuẩn bị snapshot, huấn luyện, khóa ngưỡng và chấm trên split chung.
- [Dashboard và các mô hình demo](demo/README.md) ghi cấu hình, chỉ số và cách chạy worker.
- Bài báo, ảnh, checkpoint, receipt có đường dẫn máy, SQLite vận hành và API key được quản lý ngoài Git. Dùng các artifact tin cậy từ kho nội bộ của nhóm.
- Kết quả pseudo-test đo độ khớp với nhãn tham chiếu. Điểm selection và điểm test được ghi riêng trong từng báo cáo.
