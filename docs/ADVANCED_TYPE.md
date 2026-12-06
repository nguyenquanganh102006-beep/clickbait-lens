# Advanced Type Classification

Code chạy trên nhánh Type với dataset v1.0 đã khóa. Dùng chung manifest, 5 nhãn đa nhãn và các thư mục checkpoints, experiments, results của repo.

Lượt sàng lọc dùng multilingual E5-small cho văn bản và SigLIP-base patch16-224 cho ảnh. Cả hai được khóa revision. Dùng tối đa 3 chunk x 192 token, overlap 32, giữ đầu và cuối rồi chọn đoạn còn lại theo độ khớp từ vựng với tiêu đề. Encoder chạy frozen, cache FP16 theo shard 512 bài. Chạy lại bỏ qua shard đã ghi và có ID khớp. Cache văn bản và ảnh tách riêng để thử mô hình text trước.

```powershell
python -m pip install -r requirements-type-advanced.txt
python scripts/run_advanced_type.py --dataset-root ../../data_pr/dataset_v1.0 --device cuda
```

Runner chạy T3.1c, T3.2, T3.3, T3.1a, T3.1b trước, rồi T3.4a (concat), T3.4b (attention), T3.5 (joint), T3.6 (joint + logic). Đối chứng T3.5/T3.6 là T3.4b cùng đầu vào và kiến trúc Type. Graph tỷ lệ điều kiện được tính riêng từ train. Seed train mặc định 42. Seed chia tập 20261124 gắn với manifest. Có thể chạy pilot bằng `--limit 128 --epochs 2`; số bài thực được lưu trong báo cáo.

Checkpoint được chọn bằng macro-F1 validation ở ngưỡng 0.5. Sau đó lưu cả metrics gốc và metrics theo ngưỡng chọn trên validation, với `thresholds.json` cạnh checkpoint. So sánh các mô hình qua cột `macro_f1_0_5` trong `results/advanced-type-screening-*.csv`. Các mô hình đa phương thức có thêm kết quả validation khi bỏ ảnh hoặc xáo ảnh trong `metrics.json`.

Nhãn đánh giá hiện là pseudo-label. Lượt này chỉ trích đặc trưng của train và validation. Test chính thức cần gold đã xác minh và một cấu hình đóng băng sau khi chọn trên validation.

Muốn chạy thêm seed trên cache đã có, truyền `--seed 123` hoặc `--seed 2026` cho `scripts/train_advanced_type.py` cùng đường dẫn cache và danh sách experiment. Chọn cấu hình sau lượt screening trước khi chạy xác nhận nhiều seed, ablation ảnh hoặc fine-tuning.

## Tổng hợp kết quả và chạy gold

- `scripts/audit_advanced_type.py` nhận `--dataset-root` và `--eda-root`. Script dùng lại bằng chứng gần trùng và kiểm tra các cặp theo split hiện tại.
- `scripts/report_advanced_type.py --dataset-root <snapshot> --freeze` tổng hợp full validation theo số epoch và seed. Chỉ tạo shortlist khi đủ các đối chứng ba seed. Shortlist ghi SHA-256 của checkpoint, ngưỡng và config.
- `scripts/plot_advanced_type.py` cần Matplotlib. Script xuất heatmap, biểu đồ macro-F1 và learning curves từ artifact đã lưu.
- `scripts/benchmark_advanced_type.py --dataset-root <snapshot> --frozen <shortlist.json> --output <latency.json>` đo latency trên một batch validation.

Sau khi hai người duyệt độc lập và nhóm phân xử bất đồng, dùng CSV gold đã xuất kèm receipt:

`python scripts/check_gold_reviews.py --dataset-root <snapshot>` kiểm tra tiến độ từng phiếu
theo quy tắc của snapshot. Sau khi cả hai phiếu hoàn tất, lệnh cho người điều phối biết
các ID còn cần phân xử. Khi `ready_to_finalize` là `true`, dùng lệnh `finalize_gold.py`
theo README của snapshot để xuất CSV và receipt.

```powershell
python scripts/evaluate_advanced_type_gold.py --dataset-root <snapshot> --gold-csv <gold_test_v1.csv> --frozen results/advanced-type-final/frozen_shortlist.json --output results/advanced-type-gold
```

Đánh giá gold giữ nguyên checkpoint, cấu hình encoder và ngưỡng validation. Dự đoán test được lưu theo ID, nguồn báo, seed và nguồn nhãn. Cần tạo phiên bản thí nghiệm mới nếu thay shortlist sau khi mở gold.

Để đánh giá trên nhãn hiện có của dataset v1.0, thay tham số `--gold-csv` bằng
`--allow-pseudo-test` và chỉ định thư mục riêng:

```powershell
python scripts/evaluate_advanced_type_gold.py --dataset-root ../../data_pr/dataset_v1.0 --allow-pseudo-test --frozen results/advanced-type-final/frozen_shortlist.json --output results/advanced-type-test-pseudo --device cuda
```

Kết quả này ghi `label_origin=pseudo`, gồm điểm từng seed, trung bình và độ lệch chuẩn,
cùng dự đoán trên đúng 4.207 ID test. Ngưỡng được lấy từ shortlist đã khóa trên validation.
