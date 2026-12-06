# Phân tích lỗi – t2_2_phobert_ens3

## Số lỗi trên test (ngưỡng per_label)

| label | threshold | pos | FP | FN |
|---|---|---|---|---|
| cur | 0.290 | 1057 | 527 | 374 |
| exa | 0.230 | 828 | 635 | 307 |
| emo | 0.300 | 622 | 280 | 270 |
| que | 0.440 | 397 | 215 | 41 |
| mis | 0.130 | 274 | 291 | 195 |

## Nhầm lẫn giữa các type (hàng = nhãn thật, cột = % bị dự đoán)

| index | pred_cur | pred_exa | pred_emo | pred_que | pred_mis |
|---|---|---|---|---|---|
| gold_cur | 0.646 | 0.408 | 0.255 | 0.130 | 0.167 |
| gold_exa | 0.430 | 0.629 | 0.223 | 0.052 | 0.267 |
| gold_emo | 0.479 | 0.441 | 0.566 | 0.047 | 0.143 |
| gold_que | 0.340 | 0.194 | 0.065 | 0.897 | 0.113 |
| gold_mis | 0.416 | 0.449 | 0.182 | 0.120 | 0.288 |
| gold_none | 0.046 | 0.056 | 0.027 | 0.030 | 0.009 |

## F1 theo độ dài nội dung

| group | cur | emo | exa | mis | que |
|---|---|---|---|---|---|
| Q1 ngắn | 0.596 | 0.507 | 0.439 | 0.111 | 0.755 |
| Q2 | 0.595 | 0.576 | 0.523 | 0.215 | 0.745 |
| Q3 | 0.642 | 0.596 | 0.576 | 0.277 | 0.710 |
| Q4 dài | 0.565 | 0.545 | 0.512 | 0.290 | 0.747 |

## Chuyên mục kém nhất / tốt nhất theo nhãn (F1, nhóm có ≥15 mẫu dương)

- **cur**: kém nhất `Thể thao` F1=0.40 (pos=20), tốt nhất `Giải trí` F1=0.47 (pos=15)
- **emo**: kém nhất `Giải trí` F1=0.29 (pos=15), tốt nhất `Đời sống` F1=0.54 (pos=21)
- **exa**: kém nhất `Đời sống` F1=0.14 (pos=16), tốt nhất `Thể thao` F1=0.14 (pos=15)
- **que**: kém nhất `Sức khỏe` F1=0.62 (pos=17), tốt nhất `Kinh tế` F1=0.81 (pos=23)
