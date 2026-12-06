# Nhánh 2 – Phân loại kiểu clickbait bằng Transformer (Người 2)

> **Bản nháp** – phạm vi: T2.1 → T2.6 (encoder, hàm loss, chọn ngưỡng, đầu vào).
> Số liệu sinh tự động bởi `src/type_classification/transformer/analyze_results.py` và `error_analysis.py`
> (đầu ra trong `data/output/type_clf/analysis/`). Mọi số là trên **tập test**, trừ khi ghi khác.

## 1. Bài toán và dữ liệu

**Bài toán.** Gán cho mỗi bài báo 0 hoặc nhiều trong 5 kiểu clickbait (multi-label):

| Nhãn | Ý nghĩa | Tỉ lệ dương (train) | `pos_weight` |
|---|---|---|---|
| `curiosity_gap` | Giấu thông tin để kích tò mò | 20,5% | 3,9 |
| `exaggeration` | Phóng đại | 17,9% | 4,6 |
| `emotional_bait` | Khơi gợi cảm xúc | 12,2% | 7,2 |
| `question_based` | Tiêu đề dạng câu hỏi | 5,6% | 16,8 → **10** |
| `misleading_presentation` | Trình bày gây hiểu lầm | 4,7% | 20,3 → **10** |

`pos_weight` = âm/dương trên train, chỉ dùng cho Weighted BCE (T2.3); khi huấn luyện được chặn trên ở 10.

**Dữ liệu.** 28.042 bài, chia theo `leakage_group_id` (không bài trùng nào nằm ở hai split):
train 19.629 / validation 4.206 / test 4.207. Tỉ lệ nhãn ở ba split gần như bằng nhau.
Không có nhãn thiếu; bài không phải clickbait luôn có cả 5 nhãn type = 0.

**Đầu vào.** Cặp câu (tiêu đề, sapo + 400 từ đầu nội dung), cắt còn 256 token
(`longest_first`: cắt phần nội dung trước, giữ nguyên tiêu đề). 79% bài bị cắt nội dung.
PhoBERT dùng văn bản đã tách từ bằng pyvi; XLM-R dùng văn bản gốc.

## 2. Thiết lập thí nghiệm

| Mã | Nội dung | Cấu hình chính |
|---|---|---|
| T2.1 | Encoder **đóng băng** + MLP | Embedding mean-pooling tính một lần; MLP 1 tầng ẩn 512, dropout 0,2, Adam lr 1e-3, early stop 8 epoch |
| T2.2 | **Fine-tune** toàn bộ + BCE | CLS pooling, lr encoder 2e-5 / head 1e-4, warmup 10%, batch hiệu dụng 32, fp16, tối đa 4 epoch, early stop 2 epoch theo val mAP |
| T2.3 | Weighted BCE | Như T2.2, `pos_weight` = neg/pos trên train (chặn trên 10) |
| T2.4 | Focal / ASL | Focal γ = 2; ASL γ⁻ = 4, γ⁺ = 0, clip = 0,05 |
| T2.5 | Chọn ngưỡng | fixed 0,5 / một ngưỡng chung / ngưỡng riêng từng nhãn – **chỉ học trên validation** |
| T2.6 | Chỉ tiêu đề vs tiêu đề + nội dung | Như T2.2, `input = title` |

Encoder: `vinai/phobert-base-v2` và `FacebookAI/xlm-roberta-base`. Phần cứng: Kaggle T4 16 GB.
Chỉ số chính: **mAP** (trung bình AP 5 nhãn, không phụ thuộc ngưỡng) và **macro-F1** (sau khi chọn ngưỡng).
Cấu hình mốc `t2_2_phobert` được chạy 3 seed (42, 13, 2026); các cấu hình khác 1 seed (42).
So sánh có ý nghĩa thống kê bằng **paired bootstrap** (500 lần lấy mẫu lại tập test, ngưỡng giữ cố định).

## 3. Kết quả tổng hợp

| Thí nghiệm | Encoder | Input | Loss | val mAP | test mAP | macro-F1 @0,5 | macro-F1 (ngưỡng riêng) | micro-F1 (ngưỡng riêng) |
|---|---|---|---|---|---|---|---|---|
| T2.1 | PhoBERT | full | BCE | 0,397 | 0,414 | 0,290 | 0,438 | 0,488 |
| T2.1 | XLM-R | full | BCE | 0,396 | 0,403 | 0,242 | 0,429 | 0,485 |
| T2.1 | PhoBERT | title | BCE | 0,499 | 0,516 | 0,425 | 0,523 | 0,555 |
| T2.1 | XLM-R | title | BCE | 0,481 | 0,483 | 0,385 | 0,495 | 0,535 |
| **T2.2** | **PhoBERT** (3 seed) | full | BCE | 0,523 ± 0,002 | **0,536 ± 0,003** | 0,465 ± 0,011 | **0,535 ± 0,003** | 0,564 ± 0,004 |
| ↳ seed 42 | PhoBERT | full | BCE | 0,521 | 0,533 | 0,456 | 0,536 | 0,565 |
| T2.2 | XLM-R | full | BCE | 0,508 | 0,520 | 0,451 | 0,528 | 0,550 |
| T2.3 | PhoBERT | full | Weighted BCE | 0,523 | 0,535 | 0,516 | 0,543 | 0,571 |
| T2.4 | PhoBERT | full | Focal | 0,538 | 0,547 | 0,471 | 0,538 | 0,560 |
| T2.4 | PhoBERT | full | ASL | **0,539** | 0,540 | 0,530 | 0,538 | 0,565 |
| T2.6 | PhoBERT | title | BCE | 0,510 | 0,515 | 0,452 | 0,525 | 0,550 |
| Ensemble | PhoBERT 3 seed | full | BCE | 0,534 | **0,548** | 0,470 | **0,542** | 0,568 |

Các so sánh loss ở mục 4.3 lấy **seed 42** làm mốc.

**Mô hình đề xuất:** fine-tune PhoBERT + BCE, ngưỡng riêng từng nhãn
(1 model: mAP 0,536 / macro-F1 0,535; ensemble 3 seed: 0,548 / 0,542).
Lưu ý: xét theo **val mAP**, Focal và ASL (0,538–0,539) cao hơn BCE (0,521–0,525). BCE được giữ làm cấu hình
đề xuất vì sau khi chọn ngưỡng, chênh lệch macro-F1 giữa các loss không có ý nghĩa thống kê (mục 4.3),
và BCE là cấu hình duy nhất đã kiểm chứng trên 3 seed. Focal là phương án thay thế ngang ngửa.

AP từng nhãn (test):

| Mô hình | curiosity | exaggeration | emotional | question | misleading |
|---|---|---|---|---|---|
| T2.1 PhoBERT full (frozen) | 0,546 | 0,518 | 0,550 | 0,293 | 0,165 |
| T2.2 PhoBERT s42 | 0,670 | 0,597 | 0,603 | 0,625 | 0,173 |
| T2.2 XLM-R | 0,628 | 0,569 | 0,581 | 0,661 | 0,162 |
| T2.4 Focal | 0,682 | 0,607 | 0,620 | 0,649 | 0,178 |
| Ensemble 3 seed | 0,684 | 0,608 | 0,627 | 0,645 | 0,175 |

![AP theo nhãn](../figures/fig_ap_heatmap.png)

## 4. Phân tích từng thí nghiệm

### 4.1. T2.1 vs T2.2 – Đóng băng hay fine-tune

Fine-tune (title + content) hơn frozen cùng đầu vào **+0,12 mAP** (bootstrap 95% CI [+0,096; +0,139] cho fine-tune − frozen).
Mức tăng lớn nhất ở `question_based` (AP 0,29 → 0,62). Với encoder đóng băng, dùng **chỉ tiêu đề lại tốt hơn**
title + content (0,516 vs 0,414): embedding mean-pooling của cả cặp làm loãng tín hiệu nằm trong tiêu đề.
Fine-tune khắc phục được điều này, nhưng chỉ hơn frozen-title **+0,018 mAP** (CI [0,001; 0,034]).

- **Điểm mạnh:** kết luận rõ và có ý nghĩa thống kê; frozen-title là baseline rẻ (huấn luyện MLP vài giây)
  mà đã đạt ~96% mAP của fine-tune.
- **Điểm yếu:** fine-tune tốn ~18 phút GPU/run so với vài phút tính embedding; T2.1 chỉ thử mean-pooling,
  chưa thử CLS hay nối embedding tiêu đề và nội dung riêng.

### 4.2. PhoBERT vs XLM-R

PhoBERT hơn XLM-R ở cả T2.1 (+0,011 / +0,033 mAP) và T2.2 (+0,013 mAP, CI [−0,001; +0,026] cho PhoBERT − XLM-R),
đồng thời nhẹ hơn (3,8 GB vs 6,0 GB VRAM; 1.075 s vs 1.254 s). XLM-R chỉ hơn ở `question_based` (AP 0,661 vs 0,625).

- **Điểm mạnh:** nhất quán ở mọi thiết lập; PhoBERT được huấn luyện trên tiếng Việt và nhẹ hơn.
- **Điểm yếu:** ở T2.2 khoảng tin cậy chạm 0, XLM-R chỉ 1 seed và val mAP **vẫn tăng ở epoch 4**
  → có thể chưa huấn luyện đủ; kết luận nên ghi "PhoBERT tốt hơn hoặc ngang".

### 4.3. T2.3 / T2.4 – Hàm loss

| Loss | Δ test mAP vs BCE s42 (95% CI) | Δ macro-F1 ngưỡng riêng (95% CI) | macro-F1 @0,5 |
|---|---|---|---|
| Weighted BCE | +0,002 [−0,010; +0,013] | +0,007 [−0,003; +0,017] | 0,516 |
| Focal | **+0,014 [+0,003; +0,025]** | +0,002 [−0,008; +0,013] | 0,471 |
| ASL | +0,007 [−0,002; +0,017] | +0,003 [−0,008; +0,013] | 0,530 |
| *(BCE seed khác)* | *+0,002 / +0,006* | *+0,003 / −0,004* | *0,463 / 0,477* |

Weighted BCE và ASL chủ yếu **dịch xác suất lên** cho nhãn hiếm: macro-F1 ở ngưỡng 0,5 tăng từ 0,47 lên 0,52–0,53.
Nhưng khi đã chọn ngưỡng trên validation (T2.5), mọi loss chỉ còn cách nhau ≤ 0,008 macro-F1 – không có ý nghĩa
thống kê. Focal là loss duy nhất tăng mAP có ý nghĩa (+0,014), tức là xếp hạng tốt hơn chứ không chỉ hiệu chỉnh.

- **Điểm mạnh:** cho thấy rõ vai trò của loss: phần lớn lợi ích của weighted BCE / ASL có thể đạt bằng
  chọn ngưỡng – một bước gần như miễn phí.
- **Điểm yếu:** mỗi loss chỉ 1 seed; mức +0,014 của Focal xấp xỉ chênh lệch giữa các seed BCE
  (bootstrap không đo nhiễu do seed). Focal tăng trên `fast-v1` (0,559) nhưng giảm trên `v4.1` (0,349).
  Cả ba loss đạt đỉnh ở epoch 2–3 rồi val mAP giảm → có dấu hiệu overfit sớm.

### 4.4. T2.5 – Chọn ngưỡng

PhoBERT + BCE, trung bình 3 seed:

| Chiến lược | macro-F1 | micro-F1 |
|---|---|---|
| Cố định 0,5 | 0,465 ± 0,011 | 0,543 ± 0,016 |
| Một ngưỡng chung | 0,524 ± 0,008 | 0,564 ± 0,006 |
| **Ngưỡng riêng từng nhãn** | **0,535 ± 0,003** | **0,564 ± 0,004** |

Ngưỡng tối ưu của BCE thấp hơn nhiều so với 0,5 (seed 42: curiosity 0,24, exaggeration 0,25,
emotional 0,36, question 0,24, misleading 0,13), phản ánh việc BCE đánh giá thấp xác suất nhãn hiếm.
Với Focal các ngưỡng gần 0,5 hơn (0,39–0,48).

![So sánh chiến lược ngưỡng](../figures/fig_thresholds.png)

- **Điểm mạnh:** +0,07 macro-F1 mà không cần huấn luyện lại; giảm độ lệch giữa các seed từ ±0,011 xuống ±0,003;
  ngưỡng chỉ học trên validation nên không rò rỉ nhãn test.
- **Điểm yếu:** ngưỡng của nhãn hiếm (question 236, misleading 198 mẫu dương trên validation) kém ổn định;
  ngưỡng thấp làm tăng số bài không phải clickbait bị gán type (mục 5.2).

### 4.5. T2.6 – Chỉ tiêu đề vs tiêu đề + nội dung (fine-tune)

Thêm sapo + nội dung giúp **+0,018 mAP** (CI [0,005; 0,029]) và +0,011 macro-F1;
lợi ích chủ yếu ở `curiosity_gap` và `emotional_bait`. Mô hình chỉ tiêu đề nhanh hơn ~3 lần (338 s vs 1.075 s)
và cần 2,6 GB VRAM.

- **Điểm mạnh:** có ý nghĩa thống kê; khẳng định nội dung bài mang thông tin cho phân loại type.
- **Điểm yếu:** mô hình chỉ tiêu đề vẫn còn tăng ở epoch 4 → mức chênh có thể bị phóng đại;
  đáng chú ý là fine-tune chỉ tiêu đề (0,515) ngang frozen chỉ tiêu đề (0,516).

**Tiêu đề có đủ để phát hiện clickbait?** Dùng xác suất type lớn nhất làm điểm clickbait (đo gián tiếp, không phải
mô hình Detection thật), so với `clickbait_label` trên test:

| Mô hình | Đầu vào | AUC | AP | F1 (ngưỡng từ val) |
|---|---|---|---|---|
| Frozen PhoBERT | tiêu đề | 0,861 | 0,788 | 0,741 |
| Fine-tune PhoBERT | tiêu đề | 0,869 | 0,805 | 0,739 |
| Frozen PhoBERT | tiêu đề + nội dung | 0,827 | 0,748 | 0,698 |
| Fine-tune PhoBERT | tiêu đề + nội dung | 0,869 | 0,811 | 0,751 |

Với câu hỏi *có phải clickbait không*, tiêu đề gần như đủ (AUC bằng nhau); nội dung chủ yếu giúp phân biệt
**kiểu** clickbait, và giúp rõ hơn trên báo chính thống (AP 0,449 vs 0,415 trên phần `v4.1`).

## 5. Phân tích lỗi (ensemble 3 seed PhoBERT, ngưỡng riêng)

### 5.1. Số lỗi và nhầm lẫn giữa các type

| Nhãn | Ngưỡng | Dương | FP | FN | F1 |
|---|---|---|---|---|---|
| curiosity | 0,30 | 861 | 463 | 270 | 0,617 |
| exaggeration | 0,29 | 752 | 495 | 270 | 0,558 |
| emotional | 0,39 | 513 | 219 | 206 | 0,591 |
| question | 0,24 | 237 | 174 | 21 | 0,689 |
| misleading | 0,11 | 198 | 296 | 125 | 0,258 |

Tỉ lệ bài bị dự đoán từng type, theo nhãn thật (hàng):

| Nhãn thật | → cur | → exa | → emo | → que | → mis |
|---|---|---|---|---|---|
| curiosity | **0,69** | 0,42 | 0,28 | 0,15 | 0,21 |
| exaggeration | 0,49 | **0,64** | 0,25 | 0,09 | 0,32 |
| emotional | 0,53 | 0,47 | **0,60** | 0,06 | 0,18 |
| question | 0,50 | 0,22 | 0,06 | **0,91** | 0,23 |
| misleading | 0,51 | 0,58 | 0,23 | 0,10 | **0,37** |
| không type nào | 0,08 | 0,10 | 0,04 | 0,05 | 0,02 |

Bài `misleading` bị dự đoán là `exaggeration` (58%) nhiều hơn là chính nó (37%).
Mô hình nhận ra bài là clickbait nhưng khó tách các type có ngữ nghĩa gần nhau.

**Đọc tay 25 lỗi nặng nhất của `misleading_presentation`:**
- *False positive*: hầu hết là tiêu đề sức khoẻ / phong thuỷ rõ ràng clickbait
  (vd. "…âm thầm gieo rắc mầm bệnh ung thư…") đã được gán curiosity/exaggeration nhưng misleading = 0
  → nhiều khả năng **nhãn không nhất quán** giữa các type gần nhau, hơn là lỗi mô hình.
- *False negative*: tiêu đề nghe trung tính, không có type nào khác (vd. tin giải trí, pháp luật).
  Tính "gây hiểu lầm" chỉ thấy khi **đối chiếu tiêu đề với nội dung**, trong khi mô hình chỉ đọc 256 token đầu.

- **Điểm mạnh:** giải thích được vì sao `misleading` có AP chỉ ~0,17 ở mọi cấu hình.
- **Điểm yếu:** quan sát định tính trên mẫu nhỏ; chưa có người gán lại nhãn để xác nhận.

### 5.2. Tính nhất quán Detection – Type

Trong dữ liệu, bài không clickbait luôn có 5 type = 0. Mô hình type (huấn luyện trên mọi bài) vẫn gán ≥ 1 type cho
**19,6%** bài không clickbait khi dùng ngưỡng riêng (12,4% ở ngưỡng 0,5; frozen: 24,5%).
→ Khi ghép với mô hình Detection (Người 3), nên chỉ xuất type khi Detection dự đoán clickbait.

- **Điểm mạnh:** số liệu cụ thể để thiết kế pipeline ghép hai nhánh.
- **Điểm yếu:** dùng nhãn Detection *thật* làm proxy; tỉ lệ thực tế phụ thuộc mô hình Detection.

### 5.3. Theo phiên bản prompt gán nhãn (≈ nhóm nguồn báo)

| Mô hình | mAP `fast-v1` – báo giải trí (3.198 bài) | mAP `v4.1` – báo chính thống (1.009 bài) |
|---|---|---|
| T2.1 PhoBERT title | 0,534 | 0,304 |
| T2.2 PhoBERT (3 seed) | 0,544 / 0,546 / 0,550 | 0,367 / 0,364 / 0,401 |
| T2.2 XLM-R | 0,532 | 0,351 |
| T2.4 Focal | 0,559 | 0,349 |
| Ensemble 3 seed | 0,558 | 0,384 |

![mAP theo prompt version](../figures/fig_prompt_version.png)

Mọi mô hình kém hơn ~0,18 mAP trên phần `v4.1`, tức là **trên báo chính thống**: ở đó clickbait hiếm
(test chỉ có 43 / 8 / 8 / 22 / 30 mẫu dương cho 5 type) và kín đáo hơn, nên AP vừa thấp vừa dao động mạnh
(giữa các seed: 0,364–0,401). Mô hình có thể đã học một phần "văn phong báo giải trí" thay vì đặc trưng clickbait.

- **Điểm mạnh:** phát hiện được sai lệch hệ thống mà con số tổng che mất; xu hướng giống nhau ở mọi mô hình
  nên không phải do một cấu hình cụ thể.
- **Điểm yếu:** phiên bản prompt trùng với nhóm nguồn báo nên chưa tách được nguyên nhân là nguồn báo hay
  cách gán nhãn (single-pass vs consensus, mô hình LLM khác nhau); số mẫu dương ở `v4.1` quá ít để kết luận
  theo từng type; 76% dữ liệu đến từ `fast-v1` nên con số tổng chủ yếu phản ánh báo giải trí.

### 5.4. Theo độ dài nội dung

| Độ dài (tứ phân vị) | curiosity | exaggeration | emotional | question | misleading |
|---|---|---|---|---|---|
| Q1 – ngắn nhất | 0,590 | 0,509 | 0,456 | **0,752** | 0,161 |
| Q2 | 0,602 | 0,522 | 0,592 | 0,742 | 0,239 |
| Q3 | 0,637 | 0,604 | 0,637 | 0,636 | 0,283 |
| Q4 – dài nhất | 0,625 | 0,562 | 0,623 | 0,646 | 0,291 |

Bài ngắn khó hơn với các type cần ngữ cảnh (emotional, misleading); `question_based` ngược lại vì chỉ cần tiêu đề.
Không phân tích được theo chuyên mục vì 85% bài test thiếu `category_normalized`.

## 6. Kết luận

1. **Fine-tune PhoBERT + BCE + ngưỡng riêng từng nhãn** là cấu hình đề xuất:
   mAP 0,536 ± 0,003, macro-F1 0,535 ± 0,003 (3 seed). Ensemble 3 seed: 0,548 / 0,542 (mAP tăng có ý nghĩa, CI [+0,009; +0,020]; macro-F1 tăng sát ngưỡng ý nghĩa).
   Focal/ASL có val mAP cao hơn một chút và là phương án thay thế ngang ngửa (cần thêm seed để kết luận).
2. Chọn ngưỡng trên validation (+0,07 macro-F1) quan trọng hơn chọn hàm loss (≤ 0,008 sau khi đã chọn ngưỡng).
3. Nội dung bài giúp phân loại type (+0,018 mAP) khi fine-tune; với encoder đóng băng thì chỉ dùng tiêu đề tốt hơn.
4. `misleading_presentation` là điểm yếu chính (AP ~0,17) do nhãn nhập nhằng với các type khác và cần đối chiếu
   tiêu đề – nội dung.

**Hạn chế.** Phần lớn cấu hình chỉ 1 seed; XLM-R và mô hình chỉ tiêu đề có thể chưa huấn luyện đủ (4 epoch);
nhãn sinh bởi LLM, hai phiên bản prompt trùng với hai nhóm nguồn báo nên mô hình yếu trên báo chính thống
(mAP ~0,37 vs ~0,55); chỉ đọc 256 token đầu của bài.

**Hướng phát triển.** Thêm seed cho Focal/ASL; huấn luyện lâu hơn cho XLM-R và mô hình chỉ tiêu đề;
mô hình đối chiếu tiêu đề – nội dung (cross-attention hoặc đọc nhiều đoạn) cho `misleading`;
gán lại thủ công một mẫu nhỏ để đo độ nhiễu nhãn; huấn luyện có điều kiện theo kết quả Detection.

## Phụ lục – Tái lập

```bash
# Kaggle (GPU): xem notebooks/kaggle_type_transformer.ipynb
python -m src.type_classification.transformer.train --config configs/type_classification/t2_2_phobert.yaml \
    --data type_data_seg.parquet --out-dir type_clf --seed 42 --save-model

# Máy cá nhân (CPU): T2.5 + phân tích
python -m src.type_classification.transformer.analyze_results --results data/output/type_clf/type_clf_results.zip
python -m src.type_classification.transformer.error_analysis
```

Bàn giao cho Người 3: `model.pt` (`t2_2_phobert_s42`), `probs_{val,test}.csv` và `metrics.json`
(trường `per_label_thresholds`) của 3 seed PhoBERT.
