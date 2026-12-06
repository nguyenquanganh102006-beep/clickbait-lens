# Checkpoint – PhoBERT phân loại kiểu clickbait

Thư mục này chứa trọng số của mô hình được đề xuất trong báo cáo `03_Deep_learning_phan_loai_kieu.md`.

| | |
|---|---|
| File | `t2_2_phobert_s42.pt` (state_dict của PyTorch, khoảng 0,5 GB) |
| Run | `t2_2_phobert_s42`: fine-tune `vinai/phobert-base-v2` + BCE, đầu vào tiêu đề + nội dung, `max_length` 256, CLS pooling, seed 42 |
| Lý do chọn | Đây là cấu hình được đề xuất trong báo cáo. Trong 3 seed, seed 42 có val mAP cao nhất (0,5122; seed 2026: 0,5117; seed 13: 0,5073). Mô hình được chọn theo **validation**, không theo test |
| Kết quả test | mAP 0,522, macro-F1 0,529 (ngưỡng riêng) |
| Ngưỡng đi kèm | curiosity 0,30 · exaggeration 0,25 · emotional 0,38 · question 0,44 · misleading 0,13 (xem `results/3_deep_learning/runs_T2/t2_2_phobert_s42/metrics.json`) |
| Thứ tự 5 đầu ra | `curiosity_gap, exaggeration, emotional_bait, question_based, misleading_presentation` |

## Tải về

File nặng 515 MB, vượt giới hạn 100 MB của GitHub, nên không nằm trong repo. Tải tại:

**[Google Drive – checkpoint PhoBERT](https://drive.google.com/drive/folders/1YZlLNS-mGaeyprHFa9b-fn8aq2Eh7W8j?usp=drive_link)**

Sau khi tải, đặt file vào thư mục này với tên `t2_2_phobert_s42.pt`. Nếu trình duyệt lưu file với đuôi `.zip`, chỉ cần đổi tên: định dạng của `torch.save` vốn là zip, nội dung không đổi.

## Cách nạp

```python
import torch
from src.type_classification.transformer.model import TypeClassifier

model = TypeClassifier("vinai/phobert-base-v2", n_labels=5, pooling="cls", dropout=0.1)
model.load_state_dict(torch.load("checkpoints/t2_2_phobert_s42.pt", map_location="cpu"))
model.eval()
# Đầu vào: văn bản đã tách từ bằng pyvi, cặp (tiêu đề, sapo + 400 từ đầu nội dung), max_length 256.
# Xác suất = sigmoid(logits); có nhãn nếu xác suất ≥ ngưỡng của nhãn đó.
```

Mã nguồn `src/type_classification/` nằm trong repo `clickbait-lens`.
