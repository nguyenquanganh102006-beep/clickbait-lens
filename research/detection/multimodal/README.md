# T3 – Phát hiện Clickbait đa phương thức (Multimodal Clickbait Detection)

## 1. Tổng quan

Thí nghiệm T3 đánh giá khả năng phát hiện clickbait bằng cách kết hợp nhiều loại dữ liệu của bài báo:

- **Title (T):** Tiêu đề bài báo.
- **Content (C):** Nội dung văn bản bài báo.
- **Image (I):** Hình ảnh bài báo.

Mục tiêu là so sánh hiệu quả của các tổ hợp phương thức dữ liệu và chiến lược kết hợp đặc trưng (Fusion) thông qua hai giao thức đánh giá: **Transfer** và **Retrain**.

## 2. Dữ liệu

Tập dữ liệu V2 có tổng cộng 52.620 bài báo, được chia thành:

| Tập dữ liệu | Số lượng |
|---|---:|
| Train | 36.834 |
| Validation | 7.893 |
| Test | 7.893 |
| **Tổng cộng** | **52.620** |

Một số thống kê bổ sung:

- Số bài báo không xuất hiện trong V1: 24.580.
- Số bài báo mới sau khi loại trừ các trường hợp không đáp ứng điều kiện chống rò rỉ dữ liệu: 24.512.

## 3. Trích xuất đặc trưng (Embedding)

Các đặc trưng được trích xuất trước và lưu thành các tệp embedding để phục vụ quá trình huấn luyện và đánh giá.

| Phương thức | Mô hình trích xuất | Kích thước vector |
|---|---|---:|
| Tiêu đề (Title) | XLM-RoBERTa | 768 |
| Nội dung (Content) | XLM-RoBERTa | 768 |
| Hình ảnh (Image) | ViT | 768 |

Thư mục lưu embedding:

```text
D:\clickbait\cache_v2
```

Các tệp embedding được lưu riêng theo từng tập Train, Validation và Test. Dữ liệu cache không được đưa trực tiếp lên Git do dung lượng lớn.

## 4. Các cấu hình thí nghiệm

Sáu cấu hình được sử dụng để so sánh:

| Mã thí nghiệm | Phương thức dữ liệu |
|---|---|
| T | Chỉ sử dụng tiêu đề |
| D3.2 | Tiêu đề + Hình ảnh |
| TC | Tiêu đề + Nội dung |
| D3.4 | Tiêu đề + Nội dung + Hình ảnh |
| L_TC | Kết hợp muộn: Tiêu đề + Nội dung |
| L_TCI | Kết hợp muộn: Tiêu đề + Nội dung + Hình ảnh |

## 5. Kết quả đánh giá

### 5.1. Giao thức Transfer

| Thí nghiệm | PR-AUC | ROC-AUC | Macro-F1 |
|---|---:|---:|---:|
| T | 0.4852 | 0.8234 | **0.7023** |
| D3.2 | 0.4812 | 0.8227 | 0.6960 |
| TC | **0.4885** | **0.8252** | 0.7000 |
| D3.4 | 0.4796 | 0.8248 | 0.6941 |
| L_TC | 0.4758 | 0.8219 | 0.6964 |
| L_TCI | 0.4754 | 0.8212 | 0.6949 |

### 5.2. Giao thức Retrain

| Thí nghiệm | PR-AUC | ROC-AUC | Macro-F1 |
|---|---:|---:|---:|
| T | 0.7389 | 0.8770 | **0.7879** |
| D3.2 | 0.7364 | 0.8731 | 0.7790 |
| TC | **0.7453** | **0.8818** | 0.7845 |
| D3.4 | 0.7419 | 0.8803 | 0.7878 |
| L_TC | 0.7366 | 0.8744 | 0.7765 |
| L_TCI | 0.7369 | 0.8743 | 0.7767 |

## 6. Nhận xét kết quả

- Cấu hình TC đạt PR-AUC và ROC-AUC cao nhất ở cả hai giao thức Transfer và Retrain.
- Trong giao thức Retrain, cấu hình T đạt Macro-F1 cao nhất (0.7879), D3.4 đạt kết quả gần tương đương (0.7878).
- Việc bổ sung thêm phương thức dữ liệu không đảm bảo cải thiện hiệu quả trong mọi cấu hình.
- Kết quả Transfer thấp hơn Retrain ở tất cả các cấu hình được đánh giá.

Các nhận xét trên phản ánh kết quả của lần chạy hiện tại. Chưa thể kết luận sự khác biệt giữa các cấu hình có ý nghĩa thống kê nếu chưa thực hiện thêm các lần chạy lặp lại.

## 7. Cách chạy thí nghiệm

Thực hiện lệnh sau tại thư mục gốc của dự án:

```powershell
python -m src.detection.multimodal.evaluate_v2 `
  --config configs/detection_multimodal.yaml `
  --v1-cache D:\clickbait\cache_by_split `
  --v2-cache D:\clickbait\cache_v2 `
  --protocol both `
  --experiments T D3.2 TC D3.4 L_TC L_TCI `
  --out-root results/detection-multimodal-v2
```

Kết quả được lưu tự động trong thư mục:

```text
research/detection/multimodal/
└── results/
    └── detection-multimodal-v2eval-<timestamp>/
```

## 8. Cấu trúc thư mục và lưu ý

```text
research/detection/multimodal/
├── README.md
└── results/
    └── detection-multimodal-v2eval-<timestamp>/
```

- `README.md`: Mô tả mục tiêu, dữ liệu, cấu hình và kết quả thí nghiệm.
- `results/`: Lưu kết quả đánh giá được tạo ra từ chương trình.
- Dataset và embedding cache được lưu bên ngoài repository.
- Để tái lập thí nghiệm cần có đầy đủ dữ liệu, embedding cache, môi trường phụ thuộc và file cấu hình tương ứng.

**Thời điểm thực hiện:** 05/12/2026.
