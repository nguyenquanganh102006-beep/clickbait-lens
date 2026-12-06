# Tối ưu macro-F1 cho Type

1. Chia validation cố định theo nhóm leakage thành calibration (40%) và selection (60%). Đo lại baseline T3.1c đã khóa trên cùng selection. Dùng train để fit mô hình và trọng số lớp.
2. Thử ba hướng nhẹ: ngưỡng riêng từng nhãn và ensemble seed có sẵn, MLP với trọng số lớp dương, TF-IDF tiêu đề ký tự/từ để bắt dấu hiệu clickbait. Thử phối hợp dự đoán text embedding và TF-IDF.
3. Chọn ứng viên theo macro-F1 trên selection, báo chênh lệch từng nhãn và độ ổn định qua seed. Giữ kết quả test đã công bố ở phạm vi đánh giá cũ vì test đã được xem. Kết quả lượt này là kết quả phát triển trên validation, với nhãn pseudo.

Lượt bổ sung dùng chênh lệch embedding giữa tiêu đề và nội dung trung bình, chênh lệch và tích từng chiều với đoạn gần tiêu đề nhất. Dùng lại mô hình TF-IDF của lượt đầu.

```powershell
python scripts/optimize_type_macro.py --dataset-root ../../data_pr/dataset_v1.0 --text-cache data/local/type-cache/text-83a33f2b92f6ce93 --output results/type-macro-f1-opt-v1 --device cuda
python scripts/optimize_type_macro.py --dataset-root ../../data_pr/dataset_v1.0 --text-cache data/local/type-cache/text-83a33f2b92f6ce93 --output results/type-macro-f1-opt-interaction --reuse-lexical results/type-macro-f1-opt-v1 --interaction --device cuda
```
