### Bảng C1. Macro AP trên cùng 7.893 bài validation (không phụ thuộc ngưỡng)

| Mô hình | Nhóm | Macro AP | AP Curiosity | AP Exaggeration | AP Emotional | AP Question | AP Misleading |
|---|---|---|---|---|---|---|---|
| T2.4 PhoBERT + Focal | NV2 – Transformer | 0,516 | 0,659 | 0,542 | 0,591 | 0,662 | 0,125 |
| T2.4 PhoBERT + ASL | NV2 – Transformer | 0,514 | 0,653 | 0,546 | 0,590 | 0,653 | 0,127 |
| T2.2 PhoBERT fine-tune + BCE (3 seed) | NV2 – Transformer | 0,510 ± 0,002 | 0,648 | 0,539 | 0,581 | 0,662 | 0,122 |
| T2.3 PhoBERT + Weighted BCE | NV2 – Transformer | 0,507 | 0,651 | 0,537 | 0,572 | 0,655 | 0,122 |
| T2.2 XLM-R fine-tune + BCE | NV2 – Transformer | 0,492 | 0,629 | 0,516 | 0,554 | 0,646 | 0,114 |
| T2.6 PhoBERT fine-tune, chỉ tiêu đề | NV2 – Transformer | 0,491 | 0,632 | 0,509 | 0,571 | 0,632 | 0,111 |
| T2.1 PhoBERT đóng băng, chỉ tiêu đề | NV2 – Transformer | 0,482 | 0,615 | 0,517 | 0,563 | 0,610 | 0,103 |
| T1.5 Stacking (tốt nhất NV1) | NV1 – ML cổ điển | 0,457 | 0,563 | 0,488 | 0,538 | 0,582 | 0,115 |
| T1.4 e5 + thủ công, CatBoost | NV1 – ML cổ điển | 0,439 | 0,538 | 0,470 | 0,529 | 0,567 | 0,092 |
| T1.1 TF-IDF + BR | NV1 – ML cổ điển | 0,437 | 0,546 | 0,454 | 0,505 | 0,579 | 0,099 |
| T1.3 33 đặc trưng, CatBoost | NV1 – ML cổ điển | 0,378 | 0,465 | 0,384 | 0,404 | 0,569 | 0,067 |
| T2.1 PhoBERT đóng băng, tiêu đề + nội dung | NV2 – Transformer | 0,363 | 0,510 | 0,445 | 0,487 | 0,268 | 0,105 |

### Bảng C2. Macro-F1 sau khi chọn ngưỡng riêng từng nhãn (không ghép cặp – xem chú thích)

| Mô hình | Ngưỡng chọn trên | Chấm trên | Macro-F1 | Micro-F1 | Hamming loss |
|---|---|---|---|---|---|
| T1.5 Stacking (tốt nhất NV1) | OOF của train | validation | 0,499 | 0,519 | 0,092 |
| T2.2 PhoBERT fine-tune + BCE (3 seed) | validation | test | 0,527 | 0,546 | 0,085 |

### Bảng C3. Chênh lệch AP (NV2 PhoBERT 3 seed − NV1 Stacking) trên validation

| Nhãn | NV1 | NV2 | Chênh |
|---|---|---|---|
| Curiosity | 0,563 | 0,648 | +0,084 |
| Exaggeration | 0,488 | 0,539 | +0,052 |
| Emotional | 0,538 | 0,581 | +0,043 |
| Question | 0,582 | 0,662 | +0,080 |
| Misleading | 0,115 | 0,122 | +0,007 |
| **Macro** | **0,457** | **0,510** | **+0,053** |
