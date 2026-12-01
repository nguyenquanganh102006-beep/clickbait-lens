# Báo cáo Thực nghiệm — Nhiệm vụ 2: Text-based Deep Learning cho Clickbait Detection (D2.1–D2.5 & Long Text)

**Nhánh:** Clickbait Detection (Binary Classification: `0 = non-clickbait`, `1 = clickbait`)  
**Dataset:** `dataset_v1.0` (`seed = 20261124`, 28,042 bài báo, 21 nguồn báo tiếng Việt, 27,729 leakage groups)  
**Phân chia cố định:** `train = 19,629` | `validation = 4,206` | `test = 4,207` (Class 0: 61.14%, Class 1: 38.86%)  
**Phần cứng thực nghiệm:** Google Colab NVIDIA Tesla T4 (15 GB VRAM), FP16 mixed precision  
**Mã nguồn & Cấu hình:** [`src/detection/text_dl/`](../src/detection/text_dl/), [`configs/detection_text_dl.yaml`](../configs/detection_text_dl.yaml), [`notebooks/colab_detection_d2.ipynb`](../notebooks/colab_detection_d2.ipynb)

---

## 1. Tóm tắt Kết luận (Executive Summary)

1. **Mô hình tốt nhất toàn cục (Best Text-based Model):** **`vinai/phobert-base-v2`** kết hợp **`D2.3 Concatenation + P2 Head+Tail (256 token)`** (`detection__phobert-d2-3-p2__v1-0__s20261124__20261201T035829Z__973fa8cb`):
   - **Validation (`n = 4,206`, `label_origin = pseudo`):** Macro-F1 = **0.7887** (ngưỡng `0.49`, F1@0.5 = `0.7876`), PR-AUC = **0.8062**, ROC-AUC = **0.8740**, Accuracy = **80.08%**.
   - **Pseudo-Test đóng băng (`n = 4,207`, `label_origin = pseudo`, ngưỡng cố định `0.49`):** Macro-F1 = **0.7869** (`-0.0018` so với validation — không overfit), Accuracy = **79.94%**, PR-AUC = **0.8181**, ROC-AUC = **0.8761**.
   - **Hiệu năng tính toán vượt trội (Pareto-optimal):** Chỉ tốn **14.86 phút** train trên T4, **3.92 GB VRAM**, độ trễ **3.72 ms/bài** (`268.8 bài/giây`, 135M tham số) — nhanh gần gấp đôi XLM-R 512 token và nhanh gấp **4.8×** Chunking.
2. **Chiến lược Long Text tối ưu (so sánh có kiểm soát trên cùng backbone `xlm-roberta-base`):**
   - **Hiệu năng tổng thể & chi phí tốt nhất:** **P4b — Dense Relevant Passage Retrieval (`rpr_e5`)** đạt **0.7844** Macro-F1 (+0.63% so với P1 Truncation `0.7781`) và **Clickbait F1 cao nhất toàn bộ 13 runs (`0.7468`)**, chỉ tốn **26.65 phút** và **6.74 ms/bài**.
   - **Không tốn chi phí tiền xử lý / retrieval:** **P2 — Head+Tail (`head_tail`)** cải thiện **+0.48%** so với P1 (`0.7829` vs `0.7781`) với **0 chi phí bổ sung** (cùng ~28.5 phút, cùng VRAM).
   - **Mạnh nhất cho bài báo siêu dài (`>1,496` từ):** **P3 — Hierarchical Chunking + Title-Guided Attention (`d2_5_hierarchical`)** đạt `0.7843` tổng thể nhưng **dẫn đầu tuyệt đối ở nhóm `>1,496` từ (`0.7780` vs PhoBERT `0.7348`, vượt +4.32%)**, đánh đổi bằng chi phí cao gấp **2.7×** (71.16 phút train, 18.66 ms/bài, trung bình 1,028.6 token).
3. **Frozen vs. Fine-tuning (D2.1 vs. D2.2):** Fine-tuning toàn bộ encoder thắng tuyệt đối trên cả 3 backbone (**+0.61% đến +1.36%** Macro-F1), dù Frozen + MLP cực kỳ tiết kiệm (<1 phút train, ~21 MB VRAM).
4. **Title-only vs. Title + Content (D2.2 vs. D2.3–D2.5):** Bổ sung nội dung bài báo cải thiện nhất quán trên cả 3 backbone (**+0.37% đến +1.00%** Macro-F1). Kiến trúc **Concatenation (D2.3)** (cross-attention đầy đủ giữa tiêu đề và thân bài) hiệu quả hơn và nhanh hơn **Dual Encoder (D2.4)** (`0.7887`/`0.7844` vs `0.7779`, 15–27 phút vs 52.7 phút).

---

## 2. Giai đoạn 0 — Hồ sơ Độ dài Token trên Tập Train (`n = 19,629`)

Toàn bộ ngưỡng cắt và thiết kế Long Text được xác định duy nhất từ tập `train` (không sử dụng `validation` hay `test` để tránh rò rỉ dữ liệu):

| Đơn vị / Tokenizer | P50 (Median) | P95 | Max | Tỉ lệ `> 256` | Tỉ lệ `> 512` |
|---|---:|---:|---:|---:|---:|
| Whitespace words | 655 | 1,501 | 7,003 | **94.11%** | **65.78%** |
| `vinai/phobert-base-v2` (tách từ `pyvi`) | 612 | 1,395 | 6,493 | **92.77%** | **61.88%** |
| `FacebookAI/xlm-roberta-base` | 792 | 1,803 | 8,741 | **97.08%** | **76.39%** |
| `intfloat/multilingual-e5-base` | 792 | 1,803 | 8,741 | **97.08%** | **76.39%** |

**Nhận xét:** Có tới **92.77%** bài báo vượt quá giới hạn 256 token của PhoBERT và **76.39%** vượt quá giới hạn 512 token của XLM-R/mE5. Điều này khẳng định việc nghiên cứu bài bản 4 chiến lược Long Text (P1–P4) là trọng tâm thiết yếu của bài toán.

---

## 3. Bảng Tổng hợp Toàn bộ 13 Thực nghiệm trên Validation (`n = 4,206`)

Tất cả mô hình đều dùng chung `data_seed = 20261124`, `train_seed = 42`, không dùng bất kỳ cột bị cấm nào (`source`, `is_clickbait_type_*`, `tc_*`, `thumbnail_*`), và tối ưu ngưỡng phân loại duy nhất trên tập `validation`.

| # | Run ID (rút gọn) | Thí nghiệm | Backbone | Long-Text | F1 @0.5 | **Macro-F1** | CB F1 | PR-AUC | ROC-AUC | Thr | Train (min) | VRAM (MB) | ms/bài | Tokens |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `phobert-d2-1` | `D2.1` Frozen | `phobert-base-v2` | `title_only` | 0.7719 | **0.7731** | 0.7385 | 0.7914 | 0.8607 | 0.42 | 0.59 | 21 | 0.01 | — |
| 2 | `me5-d2-1` | `D2.1` Frozen | `multilingual-e5-base` | `title_only` | 0.7666 | **0.7681** | 0.7240 | 0.7611 | 0.8449 | 0.49 | 0.95 | 21 | 0.01 | — |
| 3 | `xlmr-d2-1` | `D2.1` Frozen | `xlm-roberta-base` | `title_only` | 0.7604 | **0.7608** | 0.7068 | 0.7599 | 0.8437 | 0.49 | 0.91 | 22 | 0.01 | — |
| 4 | `phobert-d2-2` | `D2.2` Title FT | `phobert-base-v2` | `title_only` | 0.7783 | **0.7812** | 0.7358 | 0.8008 | 0.8665 | 0.45 | 11.54 | 2,649 | 0.74 | 17.7 |
| 5 | `xlmr-d2-2` | `D2.2` Title FT | `xlm-roberta-base` | `title_only` | 0.7715 | **0.7744** | 0.7287 | 0.7903 | 0.8575 | 0.49 | 13.07 | 5,343 | 0.82 | 23.0 |
| 6 | `me5-d2-2` | `D2.2` Title FT | `multilingual-e5-base` | `title_only` | 0.7661 | **0.7742** | 0.7324 | 0.7722 | 0.8525 | 0.36 | 17.20 | 5,344 | 0.71 | 26.0 |
| 7 | **`phobert-d2-3-p2`** | **`D2.3` Concat** | **`phobert-base-v2`** | **`head_tail` (P2)** | **0.7876** | **0.7887** | 0.7381 | **0.8062** | **0.8740** | 0.49 | **14.86** | **3,918** | **3.72** | 252.8 |
| 8 | **`xlmr-d2-3-p4b`** | **`D2.3` Concat** | `xlm-roberta-base` | **`rpr_e5` (P4b)** | 0.7820 | **0.7844** | **0.7468** | 0.7944 | 0.8654 | 0.45 | 26.65 | 5,336 | 6.74 | 478.0 |
| 9 | `xlmr-d2-3-p4a` | `D2.3` Concat | `xlm-roberta-base` | `rpr_bm25` (P4a) | 0.7779 | **0.7834** | 0.7415 | 0.7951 | 0.8660 | 0.47 | 28.06 | 5,344 | 6.49 | 462.8 |
| 10 | `xlmr-d2-3-p2` | `D2.3` Concat | `xlm-roberta-base` | `head_tail` (P2) | 0.7818 | **0.7829** | 0.7454 | 0.7973 | 0.8660 | 0.47 | 28.45 | 5,336 | 7.17 | 485.4 |
| 11 | `xlmr-d2-3-p1` | `D2.3` Concat | `xlm-roberta-base` | `head_only` (P1) | 0.7754 | **0.7781** | 0.7380 | 0.7973 | 0.8648 | 0.48 | 28.55 | 5,336 | 7.60 | 485.4 |
| 12 | `me5-d2-4` | `D2.4` Dual | `multilingual-e5-base` | `head_tail` (P2) | 0.7729 | **0.7779** | 0.7385 | 0.7954 | 0.8643 | 0.40 | 52.73 | 5,741 | 8.72 | 507.6 |
| 13 | **`xlmr-d2-5-attn`** | **`D2.5` Chunk** | `xlm-roberta-base` | **`chunking` (P3)** | 0.7806 | **0.7843** | 0.7429 | 0.7993 | 0.8658 | 0.45 | 71.16 | 5,868 | 18.66 | 1,028.6 |

*Dữ liệu gốc dạng bảng:* [`docs/figures/detection_text_dl/comparison_summary.csv`](figures/detection_text_dl/comparison_summary.csv).

![Validation Macro-F1 Across 13 Runs](figures/detection_text_dl/1_experiments_macro_f1.png)

---

## 4. Phân tích Chuyên sâu theo 4 Câu hỏi Nghiên cứu

### 4.1. So sánh Mô hình Ứng viên (PhoBERT-v2 vs. XLM-R-base vs. mE5-base)

* **`vinai/phobert-base-v2`** vượt trội trong mọi cấu hình tương đương: dẫn đầu D2.1 (`0.7731`), dẫn đầu D2.2 (`0.7812`), và dẫn đầu toàn cục ở D2.3 P2 (`0.7887`, PR-AUC `0.8062`, ROC-AUC `0.8740`) dù cửa sổ ngữ cảnh chỉ dài 256 token. Lợi thế cốt lõi đến từ việc pre-train chuyên sâu tiếng Việt kết hợp tách từ `pyvi`, bắt rất nhạy các cấu trúc giật tít tiếng Việt (câu hỏi tu từ, dấu lửng, từ cảm thán, cách diễn đạt phóng đại).
* **`FacebookAI/xlm-roberta-base`** là backbone đa ngữ ổn định nhất cho bài báo dài (512 token), đặc biệt mạnh về **Clickbait F1** khi kết hợp RPR (`0.7468`) và Chunking (`0.7429`), đồng thời không cần bước tách từ `pyvi` (`21.3 ms/bài` CPU ở PhoBERT).
* **`intfloat/multilingual-e5-base`** đạt hiệu quả tốt nhất ở vai trò **frozen embedding** (vượt XLM-R ở D2.1: `0.7681` vs `0.7608`) và làm **dense retriever** cho chiến lược P4b (`rpr_e5`), nhưng khi fine-tune trực tiếp cho phân loại có tốc độ chậm hơn và điểm thấp hơn PhoBERT/XLM-R.

### 4.2. Frozen Encoder + MLP (D2.1) vs. End-to-End Fine-tuning (D2.2)

| Backbone | D2.1 Frozen Macro-F1 | D2.2 Fine-tune Macro-F1 | Cải thiện ($\Delta$) | Chi phí Train (D2.1 → D2.2) | Peak VRAM (D2.1 → D2.2) |
|---|---:|---:|---:|---|---|
| `vinai/phobert-base-v2` | 0.7731 | **0.7812** | **+0.81%** | 0.59m → 11.54m (19.6×) | 21 MB → 2,649 MB |
| `FacebookAI/xlm-roberta-base` | 0.7608 | **0.7744** | **+1.36%** | 0.91m → 13.07m (14.4×) | 22 MB → 5,343 MB |
| `intfloat/multilingual-e5-base` | 0.7681 | **0.7742** | **+0.61%** | 0.95m → 17.20m (18.1×) | 21 MB → 5,344 MB |

* **Nhận định:** Fine-tuning giúp encoder điều chỉnh biểu diễn ngữ nghĩa sang tín hiệu giật tít thay vì biểu diễn chủ đề chung, đặc biệt tạo bước nhảy lớn trên XLM-R (+1.36%). Ngược lại, Frozen + MLP vẫn đạt `0.7731` trên PhoBERT chỉ trong 35 giây train — là baseline cực rẻ cho kiểm thử nhanh.

### 4.3. Title-only (D2.2) vs. Title + Content (D2.3, D2.4, D2.5)

* **Bổ sung Content cải thiện đều trên cả 3 backbone:**
  * PhoBERT: `0.7812` → **`0.7887`** (**+0.75%**)
  * XLM-R: `0.7744` → **`0.7844`** (**+1.00%**)
  * mE5: `0.7742` → **`0.7779`** (**+0.37%**)
* **Concatenation (D2.3) vượt Dual Encoder (D2.4):** Dual Encoder (`me5-d2-4`, `0.7779`, 52.73 phút) chỉ tương tác giữa tiêu đề và thân bài ở lớp cuối (`[u, v, |u-v|, u*v]`), không có token-level cross-attention giữa cụm từ giật tít và câu văn đối chứng trong thân bài như D2.3 Concatenation, đồng thời phải chạy 2 lượt forward qua encoder nên chậm gấp ~2× D2.3.

### 4.4. So sánh 4 Phương pháp Xử lý Văn bản Dài (P1–P4) & Đánh đổi Chi phí Tính toán

So sánh có kiểm soát trên cùng backbone `FacebookAI/xlm-roberta-base`:

| Chiến lược Long Text | Thí nghiệm | Macro-F1 | $\Delta$ vs. P1 | CB F1 | PR-AUC | Train (min) | VRAM (MB) | Latency (ms/bài) | Tokens hiệu dụng |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1** Truncation (`head_only`) | D2.3 | 0.7781 | baseline | 0.7380 | 0.7973 | 28.55 | 5,336 | 7.60 | 485.4 |
| **P2** Head + Tail (`70/30`) | D2.3 | 0.7829 | **+0.48%** | 0.7454 | 0.7973 | 28.45 | 5,336 | 7.17 | 485.4 |
| **P4a** RPR Lexical (`BM25`) | D2.3 | 0.7834 | **+0.53%** | 0.7415 | 0.7951 | 28.06 | 5,344 | **6.49** | 462.8 |
| **P4b** RPR Dense (`E5`) | D2.3 | **0.7844** | **+0.63%** | **0.7468** | 0.7944 | **26.65** | 5,336 | 6.74 | 478.0 |
| **P3** Chunking (`Title-Guided Attn`) | D2.5 | 0.7843 | **+0.62%** | 0.7429 | **0.7993** | 71.16 *(2.7×)* | 5,868 | 18.66 *(2.8×)* | **1,028.6** |

![Performance vs Compute Cost Tradeoff](figures/detection_text_dl/2_cost_tradeoff.png)

**Phân tích đánh đổi chi phí & độ dài bài báo:**

| Mô hình | Long-Text | `<256` từ (`n=243`) | `256–658` từ (`n=1,822`) | `659–1,496` từ (`n=1,935`) | `>1,496` từ (`n=206`) |
|---|---|---:|---:|---:|---:|
| `phobert-d2-2` | `title_only` | 0.6958 | 0.7921 | 0.7686 | 0.7639 |
| **`phobert-d2-3-p2`** | **`head_tail` (256)** | 0.6946 | **0.7964** | **0.7822** | 0.7348 |
| `xlmr-d2-3-p1` | `head_only` (512) | 0.6958 | 0.7801 | 0.7709 | 0.7634 |
| `xlmr-d2-3-p2` | `head_tail` (512) | 0.6864 | 0.7909 | 0.7715 | 0.7634 |
| `xlmr-d2-3-p4a` | `rpr_bm25` (512) | 0.7093 | 0.7865 | 0.7774 | 0.7513 |
| **`xlmr-d2-3-p4b`** | **`rpr_e5` (512)** | **0.7362** | 0.7892 | 0.7756 | 0.7451 |
| **`xlmr-d2-5-attn`** | **`chunking` (5×384)** | 0.6905 | 0.7872 | 0.7765 | **0.7780** |

![Macro-F1 by Content Word Length](figures/detection_text_dl/3_length_bucket_analysis.png)

* **P1 (`head_only`) kém nhất** (`0.7781`) vì bỏ mất đoạn kết bài — nơi các bài báo giật tít thường mới tiết lộ sự thật hoặc câu trả lời bị che giấu ở tiêu đề.
* **P2 (`head_tail`) là giải pháp đơn giản, thực dụng nhất:** Chỉ cần giữ 70% đầu + 30% cuối đã tăng **+0.48%** trên XLM-R mà không tốn thêm 1 ms latency hay 1 MB VRAM nào; khi kết hợp với `PhoBERT-v2` tạo ra mô hình tốt nhất toàn cục (`0.7887`).
* **P4 (`rpr_bm25` & `rpr_e5`) đạt hiệu suất/chi phí xuất sắc nhất trên XLM-R:** Lead + các đoạn văn liên quan nhất đến tiêu đề giúp `P4b (rpr_e5)` đạt `0.7844` (và dẫn đầu nhóm bài ngắn `<256` từ với `0.7362`), tiết kiệm gấp **2.7×** thời gian train và **2.8×** latency so với Chunking. *(Lưu ý: `rpr_e5` cần thêm bước tiền tính toán cache 1 lần mất ~6 phút cho toàn bộ 23,835 bài train+val; nếu cần chạy online không cache, `rpr_bm25` đạt sát nút `0.7834` với chi phí CPU tối thiểu).*
* **P3 (`chunking` + Title-Guided Attention) chứng minh giá trị rõ rệt ở đuôi bài siêu dài:** Dù tổng thể `0.7843` tương đương P4b với chi phí đắt gấp 2.7×, trên nhóm bài **`>1,496` từ** (`n = 206`), P3 đạt **0.7780** — vượt **+4.32%** so với PhoBERT 256 token (`0.7348`, nơi tỉ lệ cắt cụt lên tới `93.87%`). Đây là bằng chứng định lượng rõ ràng cho hướng cải tiến tương lai (ví dụ hệ thống định tuyến độ dài: dùng PhoBERT P2 cho bài ≤1,500 từ và P3 Chunking cho bài >1,500 từ).

---

## 5. Đánh giá Mô hình Tốt nhất & Phân tích Lỗi

### 5.1. Validation vs. Frozen Pseudo-Test (`phobert-d2-3-p2`)

* **Run ID:** `detection__phobert-d2-3-p2__v1-0__s20261124__20261201T035829Z__973fa8cb`
* **Checkpoint SHA-256:** `977e0748647d76e49bf8127413153828684e16cce85327d73327965bf00713b1`
* **Best Epoch:** `2` | **Trainable Params:** `134,999,041` | **Frozen Threshold:** `0.49`
* **Trạng thái nhãn Test:** `label_origin = "pseudo"` *(tập test vàng `human_gold` đang ở trạng thái `awaiting_two_human_reviews`; mô hình có thể tái đánh giá ngay trên `human_gold` bằng lệnh `eval --gold-csv` mà không cần train lại).*

| Metric | Validation (`n = 4,206`, `pseudo`) | Pseudo-Test (`n = 4,207`, `pseudo`) |
|---|---:|---:|
| **Macro-F1** | **0.7887** | **0.7869** (`-0.0018`) |
| **Accuracy** | 80.08% | **79.94%** |
| **PR-AUC** | 0.8062 | **0.8181** |
| **ROC-AUC** | 0.8740 | **0.8761** |
| **Class 0 (Non-Clickbait)** P / R / F1 | 0.8284 / 0.8503 / 0.8392 (`n=2,572`) | 0.8258 / 0.8515 / 0.8384 (`n=2,572`) |
| **Class 1 (Clickbait)** P / R / F1 | 0.7542 / 0.7228 / 0.7381 (`n=1,634`) | 0.7543 / 0.7174 / 0.7354 (`n=1,635`) |
| **Confusion Matrix** (`TN / FP / FN / TP`) | `2,187 / 385 / 453 / 1,181` | `2,190 / 382 / 462 / 1,173` |

### 5.2. Phân tích Lỗi theo Loại Clickbait & Theo 21 Nguồn Báo (Validation)

![Best Model Diagnostics: Clickbait Type Recall & Per-Source Macro-F1](figures/detection_text_dl/4_best_model_diagnostics.png)

* **Theo 5 loại Clickbait (Recall trên bài dương tính, multi-label):**
  * Dễ nhận diện nhất là các dạng có dấu hiệu ngôn ngữ trực diện ở tiêu đề: **`question_based` (80.08%, `n=236`)**, **`curiosity_gap` (79.09%, `n=861`)**, `emotional_bait` (76.22%, `n=513`), `exaggeration` (75.66%, `n=752`).
  * Khó nhất là **`misleading_presentation` (69.70%, `n=198`)** — khớp trực tiếp với phát hiện EDA GĐ4 (nhóm Misleading có tỉ lệ Title-Content Inconsistency lên tới 24.18% và đòi hỏi đối chiếu thông tin sâu trong toàn bộ thân bài hoặc hình ảnh/thumbnail ở Nhánh Multimodal NV3).
* **Theo 21 nguồn báo (`by_source` trên Validation):**
  * Nhóm báo giải trí/tổng hợp dung lượng lớn đạt độ ổn định cao: `tuoitre.vn` (`0.8544`, n=87), `tienphong.vn` (`0.7932`, n=87), `afamily.vn` (`0.7749`, n=693), `kenh14.vn` (`0.7622`, n=670), `soha.vn` (`0.7612`, n=660), `docnhanh.vn` (`0.7359`, n=234), `saostar.vn` (`0.7357`, n=232), `eva.vn` (`0.7338`, n=628).
  * Nhóm báo chính luận có tỉ lệ clickbait cực thấp (`nhandan.vn`: `0.5925`, n=272; `vnexpress.net`: `0.4868`, n=97; `thanhnien.vn`: `0.6259`, n=87) hoặc mẫu rất nhỏ (`suckhoedoisong.vn`: `0.4444`, n=20; `yan.vn`: `0.4762`, n=11) có Macro-F1 thấp hơn do mất cân bằng nội bộ theo nguồn (chỉ vài ca FP/FN làm giảm mạnh F1 của lớp thiểu số).

<details>
<summary>Bảng chi tiết Macro-F1 trên đủ 21 nguồn báo (Validation, n = 4,206)</summary>

| Nguồn báo | `n` | Macro-F1 | Nguồn báo | `n` | Macro-F1 | Nguồn báo | `n` | Macro-F1 |
|---|---:|---:|---|---:|---:|---|---:|---:|
| `tuoitre.vn` | 87 | 0.8544 | `docnhanh.vn` | 234 | 0.7359 | `thanhnien.vn` | 87 | 0.6259 |
| `tienphong.vn` | 87 | 0.7932 | `saostar.vn` | 232 | 0.7357 | `nguoiduatin.vn` | 12 | 0.6211 |
| `afamily.vn` | 693 | 0.7749 | `eva.vn` | 628 | 0.7338 | `nhandan.vn` | 272 | 0.5925 |
| `giadinh.suckhoedoisong.vn` | 19 | 0.7738 | `znews.vn` | 86 | 0.7069 | `vnexpress.net` | 97 | 0.4868 |
| `cafef.vn` | 26 | 0.7658 | `dantri.com.vn` | 85 | 0.7059 | `yan.vn` | 11 | 0.4762 |
| `kenh14.vn` | 670 | 0.7622 | `vietnamnet.vn` | 85 | 0.7012 | `suckhoedoisong.vn` | 20 | 0.4444 |
| `soha.vn` | 660 | 0.7612 | `tiim.com.vn` | 82 | 0.6876 | | | |
| `phunuvietnam.vn` | 33 | 0.7603 | | | | | | |

</details>

---

## 6. Artifact Bàn giao & Hướng Phát triển Tiếp theo

* **Artifacts lưu trên Google Drive (`clickbait_detection_nv2_runs/`, không commit lên Git):**
  * Best checkpoint: `checkpoints/detection__phobert-d2-3-p2__v1-0__s20261124__20261201T035829Z__973fa8cb/best.pt` (SHA-256 `977e0748647d76e49bf8127413153828684e16cce85327d73327965bf00713b1`)
  * Validation & Pseudo-Test outputs (`metrics.json`, `thresholds.json`, `run.json`, `predictions.jsonl`) cho toàn bộ 13 runs và bản đánh giá đóng băng của mô hình tốt nhất.
  * Dense E5 RPR cache: `rpr_e5_cache.jsonl` (23,835 bài `train + validation`).
* **Khuyến nghị tích hợp vào Nhánh Multimodal (NV3) & Vòng Gold Test:**
  1. Sử dụng **`phobert-d2-3-p2`** làm nhánh Text chính cho bài báo thông thường (nhanh, gọn, Macro-F1 cao nhất `0.7887`) và xem xét kết hợp **`xlmr-d2-5-attn`** (hoặc biểu diễn P4b `rpr_e5`) cho các bài dài `>1,496` từ.
  2. Tận dụng tín hiệu ảnh/thumbnail ở NV3 để cải thiện recall trên nhóm **`misleading_presentation` (69.70%)**.
  3. Khi tập `human_gold` test hoàn tất 2-annotator review, chạy lại đúng 1 lệnh `eval --gold-csv` với checkpoint & ngưỡng đóng băng `0.49` để cập nhật bảng benchmark chính thức.
