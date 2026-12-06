# Báo cáo chi tiết 3 – Deep learning: phân loại kiểu clickbait bằng Transformer

**Người thực hiện:** Nam (Nhánh 2 – Người 2) · **Phạm vi:** thí nghiệm T2.1 – T2.6, ba thí nghiệm bổ sung A / B / C, và phần đánh giá mô hình (đủ chỉ số, cross-domain, explainability)
**Mã nguồn:** `clickbait-lens/src/type_classification/transformer/` · notebook `notebooks/3_1_type_transformer.ipynb`, `notebooks/notebook89edbe6783.ipynb`, `notebooks/3_2_explain_occlusion.ipynb`
**Mọi số liệu là trên tập test, trừ khi ghi khác.**

---

## 1. Bài toán và dữ liệu

**Bài toán đa nhãn (multi-label):** gán cho mỗi bài báo 0 đến 5 kiểu clickbait cùng lúc.

| Nhãn | Ý nghĩa | Tỉ lệ dương |
|---|---|---:|
| `curiosity_gap` | Giấu thông tin để kích thích tò mò | 13,4% |
| `exaggeration` | Phóng đại | 10,5% |
| `emotional_bait` | Khơi gợi cảm xúc | 7,9% |
| `question_based` | Tiêu đề dạng câu hỏi | 5,0% |
| `misleading_presentation` | Trình bày gây hiểu lầm | 3,5% |

**Dữ liệu:** 52.620 bài của cả nhóm, tỉ lệ clickbait 27,4%.
- Chia train / validation / test = 36.834 / 7.893 / 7.893.
- Split được **phân tầng theo nhãn**, nên tỉ lệ dương của từng nhãn ở ba tập bằng nhau đến 4 chữ số thập phân.
- Split cũng chia theo `leakage_group_id`, nên các bài trùng nhau không bao giờ nằm ở hai tập khác nhau.

Nhãn do LLM gán với hai phiên bản prompt lệch nhau rất mạnh. Ví dụ `exaggeration` chiếm 23,2% số bài với prompt `fast-v1`, nhưng chỉ 1,9% với `v4.1`.

**Tiền xử lý đầu vào:**
- Mỗi bài được đưa vào dưới dạng cặp câu: (tiêu đề, sapo + 400 từ đầu nội dung).
- Tokenize, cắt còn 256 token theo kiểu `longest_first`: phần nội dung bị cắt trước, tiêu đề luôn được giữ nguyên. Khoảng 77% số bài bị cắt bớt nội dung.
- PhoBERT cần văn bản đã tách từ (ví dụ "bóng đá" → `bóng_đá`), nên được tách từ bằng `pyvi`.
- XLM-R dùng thẳng văn bản gốc: tokenizer SentencePiece của nó học trên văn bản thô.

Code dùng chung một hàm `encode()`. Tokenizer được nạp tự động theo tên model: BPE 64k từ cho PhoBERT, SentencePiece 250k từ cho XLM-R.

## 2. Mô hình

| | PhoBERT | XLM-R |
|---|---|---|
| Model ID (Hugging Face) | `vinai/phobert-base-v2` | `FacebookAI/xlm-roberta-base` |
| Dữ liệu pretrain | Chỉ tiếng Việt, khoảng 140 GB | CC-100, 100 ngôn ngữ, khoảng 2,5 TB |
| Kiến trúc | RoBERTa-base: 12 lớp, hidden 768, 12 head | giống PhoBERT |
| Số tham số | **135,0 triệu** (12 lớp Transformer 85,1M + embedding 49,4M) | **278,0 triệu** (85,1M + embedding 192,4M, chiếm 69%) |

Hai model có **phần Transformer bằng nhau**. XLM-R nặng gấp đôi chỉ vì bảng từ vựng phải chứa 250 nghìn token cho 100 ngôn ngữ. Cả hai đều chỉ được pretrain bằng masked language modeling, chưa từng được fine-tune cho bài toán phân loại.

**Luồng xử lý:**

`token → encoder → vector 768 chiều (pooling) → đầu phân loại → 5 logit → sigmoid → 5 xác suất`

**Đầu phân loại** là phần nhỏ đặt trên encoder, có hai loại:
- **Fine-tune:** Dropout + `Linear(768 → 5)`, 3.845 tham số.
- **Encoder đóng băng (T2.1):** MLP `768 → 512 → GELU → 5`, khoảng 396 nghìn tham số. Encoder không học được nữa, nên đầu phân loại cần thêm tầng ẩn để có khả năng phi tuyến.

**Hàm loss** so xác suất mô hình dự đoán với nhãn thật (0/1). Loss chỉ dùng khi train; ngưỡng không tham gia vào quá trình train. Nhãn chưa biết (mask = 0) không được tính vào loss.

- **BCE:** $L = -[y\log p + (1-y)\log(1-p)]$
- **Weighted BCE:** như BCE, nhưng mẫu dương nhân thêm `pos_weight` = số mẫu âm / số mẫu dương, chặn trên ở 10.
- **Focal (γ = 2):** $FL = -(1-p_t)^{\gamma}\log p_t$, với $p_t$ là xác suất mô hình gán cho đáp án đúng. Hệ số $(1-p_t)^{\gamma}$ làm các mẫu đã đoán đúng chắc chắn gần như không còn đóng góp.
- **ASL** (γ⁺ = 0, γ⁻ = 4, m = 0,05):
  - Mẫu dương: $L_+ = -\log p$, giữ nguyên như BCE.
  - Mẫu âm: $L_- = -p_m^{4}\log(1-p_m)$ với $p_m = \max(p - 0{,}05,\ 0)$. Mẫu âm dễ bị giảm phạt rất mạnh; mẫu âm có p < 0,05 bị bỏ hẳn.

**Chỉ số đánh giá:**
- **F1** của một nhãn $= 2TP / (2TP + FP + FN)$.
  - **macro-F1** = trung bình F1 của 5 nhãn.
  - **micro-F1** = cộng dồn TP, FP, FN của cả 5 nhãn rồi mới tính F1.
- **AP** của một nhãn $= \sum_k (R_k - R_{k-1}) P_k$, tính trên danh sách bài đã sắp theo xác suất giảm dần. AP đo khả năng **xếp hạng** và không phụ thuộc ngưỡng.
  - **mAP** = trung bình AP của 5 nhãn.
- **Precision** $= TP / (TP + FP)$ (trong các bài mô hình gán nhãn, bao nhiêu bài đúng) và **Recall** $= TP / (TP + FN)$ (trong các bài thật sự có nhãn, mô hình bắt được bao nhiêu). **macro-P / macro-R** = trung bình của 5 nhãn; **micro-P / micro-R** = tính trên TP, FP, FN cộng dồn.
- **Exact match** (subset accuracy) = tỉ lệ bài đoán **đúng cả 5 nhãn**. Đây là "Accuracy" của bài toán đa nhãn.
- **Hamming loss** = tỉ lệ ô (bài × nhãn) bị đoán sai; 1 − Hamming là accuracy tính trên từng ô.

**Chỉ số chính là macro-F1 và mAP.** Accuracy không phù hợp làm chỉ số chính vì nhãn rất lệch: 72,6% số bài test không có kiểu clickbait nào, nên một mô hình đoán toàn 0 đã đạt exact match 0,726 (xem mục 8.1).

## 3. Thiết lập thí nghiệm

| Mã | Câu hỏi | Cấu hình |
|---|---|---|
| T2.1 | Chỉ dùng kiến thức có sẵn của encoder, không fine-tune, thì đạt đến đâu? | Encoder **đóng băng**; vector đại diện lấy bằng mean-pooling, tính 1 lần; MLP train tối đa 100 epoch, dừng sớm sau 8 epoch không cải thiện |
| T2.2 | Fine-tune toàn bộ giúp bao nhiêu? PhoBERT hay XLM-R tốt hơn? | Lấy token CLS làm vector đại diện; lr encoder 2e-5, đầu phân loại 1e-4; warmup 10%; batch hiệu dụng 32; fp16; tối đa 4 epoch, dừng sớm theo val mAP; PhoBERT chạy 3 seed |
| T2.3 | Tăng trọng số cho mẫu dương có giúp nhãn hiếm không? | Như T2.2, loss Weighted BCE |
| T2.4 | Loss chuyên cho dữ liệu lệch có tốt hơn không? | Như T2.2, loss Focal hoặc ASL |
| T2.5 | Nên cắt ngưỡng ở đâu? | Ngưỡng cố định 0,5 / một ngưỡng chung / ngưỡng riêng từng nhãn; **chỉ học trên validation** |
| T2.6 | Khi fine-tune, có cần nội dung bài không? | Như T2.2, `input = title`, `max_length = 64` (tiêu đề không bao giờ quá 64 token) |

- **Phần cứng:** Kaggle T4 (16 GB) cho mọi thí nghiệm. Máy cá nhân chỉ có GPU 2 GB.
- **Kiểm định:** paired bootstrap 500 lần trên tập test, ngưỡng giữ cố định, cho ra khoảng tin cậy 95% của mỗi chênh lệch.

**Cách chọn ngưỡng riêng từng nhãn (T2.5):**
1. Dò 91 ngưỡng từ 0,05 đến 0,95 trên tập validation.
2. Với mỗi nhãn, giữ ngưỡng cho F1 cao nhất. Nếu nhiều ngưỡng cùng F1 cao nhất thì chọn ngưỡng gần 0,5 nhất.
3. Áp nguyên các ngưỡng đó sang tập test.

## 4. Kết quả tổng hợp

| Thí nghiệm | Encoder | Input | Loss | test mAP | macro-F1 @0,5 | macro-F1 (ngưỡng riêng) | Thời gian train |
|---|---|---|---|---:|---:|---:|---:|
| T2.1 | PhoBERT | full | BCE | 0,366 | 0,188 | 0,398 | 8 s* |
| T2.1 | PhoBERT | title | BCE | 0,503 | 0,377 | 0,517 | 5 s* |
| T2.1 | XLM-R | full | BCE | 0,350 | 0,223 | 0,386 | 13 s* |
| T2.1 | XLM-R | title | BCE | 0,471 | 0,374 | 0,497 | 9 s* |
| **T2.2** | **PhoBERT (3 seed)** | full | BCE | **0,522 ± 0,004** | 0,458 | **0,527 ± 0,002** | 2.028 s |
| T2.2 | XLM-R | full | BCE | 0,512 | 0,443 | 0,514 | 2.354 s |
| T2.3 | PhoBERT | full | Weighted BCE | 0,521 | 0,498 | 0,527 | 2.029 s |
| T2.4 | PhoBERT | full | Focal | 0,531 | 0,462 | 0,530 | 2.028 s |
| T2.4 | PhoBERT | full | ASL | 0,530 | 0,489 | 0,529 | 2.026 s |
| T2.6 | PhoBERT | title | BCE | 0,509 | 0,455 | 0,523 | 606 s |
| Ensemble | PhoBERT 3 seed | full | BCE | **0,533** | 0,462 | **0,534** | – |

\* T2.1 chỉ tính thời gian train MLP (dừng ở epoch 22–53). Bước tính vector đại diện qua encoder mất vài phút nhưng chỉ làm một lần.

**Cách đọc các cột F1:**
- *macro-F1 @0,5*: mọi nhãn dùng ngưỡng 0,5.
- *macro-F1 (ngưỡng riêng)*: mỗi nhãn dùng ngưỡng riêng học trên validation.

Hai cột dùng cùng một mô hình và cùng các xác suất; chỉ khác cách cắt ngưỡng.

![AP theo nhãn](figures/dl/fig_ap_heatmap.png)

## 5. Phân tích từng thí nghiệm

### 5.1. Chỉ tiêu đề hay cả nội dung: kết quả **đảo chiều theo chế độ train**

| Chế độ | Chỉ tiêu đề | Tiêu đề + nội dung | Bên tốt hơn |
|---|---|---|---|
| Encoder đóng băng (T2.1) | **0,503 / 0,517** | 0,366 / 0,398 | **Chỉ tiêu đề**, hơn rất nhiều (+0,137 mAP) |
| Fine-tune (T2.6 so với T2.2) | 0,509 / 0,523 | **0,522 / 0,529** | **Cả nội dung**: mAP +0,013, CI [+0,003; +0,021], có ý nghĩa; macro-F1 +0,006, **không** có ý nghĩa |
| Fine-tune 8 epoch (thí nghiệm A) | 0,504 / 0,518 | 0,513 / 0,518 | Cả nội dung hơn nhẹ ở mAP; macro-F1 ngang nhau |

Số trong bảng là test mAP / macro-F1 (ngưỡng riêng).

**Vì sao đảo chiều:**
- Khi đóng băng, vector đại diện là **trung bình** của 256 token. Nội dung chiếm phần lớn số token nên làm loãng tín hiệu nằm trong tiêu đề.
- Khi fine-tune, token CLS học được cách **tự chú ý vào tiêu đề** và dùng nội dung để bổ sung, chủ yếu cho `curiosity_gap` và `emotional_bait`.

Mô hình chỉ tiêu đề nhanh hơn **3,3 lần** (606 so với 2.028 s) và cần ít VRAM hơn (2,6 so với 3,8 GB).

**Điểm mạnh:**
- Phép so sánh có ở cả hai chế độ và được lặp lại ở thí nghiệm A.
- Kết luận rõ ràng: tiêu đề chứa gần hết tín hiệu.

**Điểm yếu:**
- T2.6 chỉ chạy 1 seed. Mức chênh macro-F1 0,006 nằm trong khoảng dao động seed.
- Hai run khác nhau cả `max_length` (64 so với 256), không chỉ khác đầu vào.

### 5.2. Đóng băng hay fine-tune; PhoBERT hay XLM-R

- **Fine-tune** hơn đóng băng (cùng đầu vào full) **+0,156 mAP**, CI [+0,140; +0,171]. Mức tăng lớn nhất ở `question_based` (AP 0,26 → 0,69).
  - Lưu ý: hai chế độ khác nhau cả loại đầu phân loại (MLP so với Linear) lẫn cách lấy vector đại diện (mean so với CLS). Vì vậy chưa tách được phần đóng góp của từng yếu tố.
- **PhoBERT tốt hơn XLM-R:**
  - +0,009 mAP, CI [+0,001; +0,018]; +0,015 macro-F1, CI [+0,006; +0,025]. Cả hai đều có ý nghĩa thống kê.
  - PhoBERT còn nhẹ hơn (3,8 so với 6,0 GB VRAM), dù hai model có phần Transformer bằng nhau.
  - XLM-R chỉ hơn ở `question_based`.
- **Hạn chế:** XLM-R chỉ chạy 1 seed. PhoBERT được tách từ bằng `pyvi`, trong khi VinAI khuyến nghị VnCoreNLP, đúng công cụ họ dùng lúc pretrain. Vì vậy PhoBERT có thể đang bị thiệt nhẹ.

### 5.3. Hàm loss (T2.3, T2.4)

| Loss | Δ test mAP so với BCE (95% CI) | Δ macro-F1 ngưỡng riêng (95% CI) | macro-F1 @0,5 |
|---|---|---|---:|
| Weighted BCE | −0,001 [−0,010; +0,008] | −0,001 [−0,010; +0,007] | 0,498 |
| Focal | **+0,009 [+0,001; +0,016]** | +0,001 [−0,007; +0,009] | 0,462 |
| ASL | **+0,008 [+0,001; +0,016]** | 0,000 [−0,008; +0,008] | 0,489 |

**Cơ chế:**
- Với BCE, xác suất của nhãn hiếm bị kéo thấp. Ở ngưỡng 0,5, `misleading` có **F1 = 0**.
- Weighted BCE và ASL đẩy xác suất của nhãn hiếm lên, nên ở ngưỡng 0,5 chúng tốt hơn BCE.
- Hạ ngưỡng xuống (ví dụ 0,13) cho đúng hiệu quả đó: thứ tự xếp hạng gần như không đổi, chỉ có "vạch cắt" dịch chỗ.
- Vì vậy, **sau khi chọn ngưỡng, các loss chỉ còn cách nhau ≤ 0,003 macro-F1**.

Focal và ASL có cải thiện khả năng xếp hạng thật (+0,009 mAP), nhưng mức này quá nhỏ để chuyển thành F1:
- F1 chỉ lấy một điểm trên đường precision-recall, còn mAP là trung bình trên toàn bộ đường.
- Sai số do chọn ngưỡng (khoảng ±0,008) lớn hơn mức chênh cần đo.

**Hạn chế:**
- Mỗi loss chỉ chạy 1 seed; +0,009 mAP vẫn nhỏ hơn khoảng dao động seed của BCE.
- Ở ngưỡng 0,5, Weighted BCE và ASL gán type cho 23–28% số bài **không** clickbait.

### 5.4. Chọn ngưỡng (T2.5)

| Chiến lược (PhoBERT + BCE, 3 seed) | macro-F1 | micro-F1 |
|---|---:|---:|
| Cố định 0,5 | 0,458 ± 0,013 | 0,530 ± 0,014 |
| Một ngưỡng chung | 0,518 ± 0,007 | **0,555 ± 0,009** |
| **Ngưỡng riêng từng nhãn** | **0,527 ± 0,002** | 0,546 ± 0,009 |

Ngưỡng tối ưu của seed 42: curiosity 0,30 · exaggeration 0,25 · emotional 0,38 · question 0,44 · misleading 0,13.

![So sánh chiến lược ngưỡng](figures/dl/fig_thresholds.png)

**Điểm mạnh:**
- **+0,07 macro-F1** mà không cần train lại. Đây là cải tiến lớn nhất của cả nhánh.
- Giảm độ lệch giữa các seed từ ±0,013 xuống ±0,002.
- Ngưỡng chỉ học trên validation, nên test không bị rò rỉ.

**Điểm yếu:**
- Ngưỡng của cùng một nhãn dao động mạnh giữa các seed (emotional: 0,14 / 0,24 / 0,38). Nghĩa là mô hình hiệu chỉnh xác suất kém và phải chọn lại ngưỡng sau mỗi lần train.
- Ngưỡng riêng thua ngưỡng chung ở micro-F1.

## 6. Thí nghiệm bổ sung

Các thí nghiệm bổ sung chạy trên **Kaggle T4**, cùng loại GPU với run mốc `t2_2_phobert_s42` (test mAP 0,522, macro-F1 0,529).
- Tất cả chạy với seed 42. Mỗi run chỉ đổi một yếu tố so với mốc.
- Kiểm định bằng paired bootstrap 500 lần, giống mục 5.

### 6.1. A – Đường cong học theo epoch

Fine-tune 8 epoch, tắt dừng sớm.

| Run | val mAP theo epoch, 1 → 8 | Tốt nhất | test mAP | macro-F1 |
|---|---|---|---:|---:|
| Full | 0,445 · **0,500** · 0,492 · 0,485 · 0,474 · 0,458 · 0,453 · 0,448 | ep 2 | 0,513 | 0,518 |
| Title | 0,451 · **0,486** · 0,484 · 0,484 · 0,480 · 0,469 · 0,464 · 0,459 | ep 2 | 0,504 | 0,518 |
| *Mốc, 4 epoch* | *0,476 · **0,512** · 0,506 · 0,501* | *ep 2* | *0,522* | *0,529* |

![Đường cong học theo epoch](figures/dl/lc_epoch.png)

**Phân tích:**
- Train loss giảm đều (0,26 → 0,06), nhưng val mAP đạt đỉnh ở **epoch 2** rồi giảm liên tục, mất 0,052 sau 6 epoch. Đây là **overfit** rõ ràng, giống nhau ở cả hai đầu vào.
- Chạy 8 epoch **kém hơn có ý nghĩa** so với chạy 4 epoch: mAP −0,009, CI [−0,015; −0,004]; macro-F1 −0,011, CI [−0,018; −0,004].
  - Lý do: warmup dài gấp đôi và lr giảm chậm hơn, nên tại epoch 2 lr vẫn còn khoảng 85% đỉnh (run 4 epoch chỉ còn khoảng 55%).
- Nhãn bị hại nhiều nhất là `exaggeration` (AP −0,017), nhãn có định nghĩa lệch nhau nhất giữa hai prompt. Train càng lâu, mô hình càng học thuộc cả nhiễu nhãn.
- Chi phí: chạy 8 epoch full mất 67 phút trên T4, gấp đôi run mốc, mà kết quả lại kém hơn.

**Kết luận:** cấu hình "tối đa 4 epoch + dừng sớm" là hợp lý.

**Hạn chế:** chưa tách được tác động của số epoch với tác động của lịch lr. Chưa thử các cách chống overfit (weight decay lớn hơn, layer-wise lr decay).

### 6.2. B – Đường cong theo lượng dữ liệu

Train trên 10% / 25% / 50% tập train. Các tập con **lồng nhau**: xáo tập train một lần rồi lấy phần đầu. Validation và test giữ nguyên. Mức 100% lấy lại kết quả T2.1 và T2.2.

| Train | Số bài | Fine-tune full | Frozen full | Frozen title |
|---|---:|---:|---:|---:|
| 10% | 3.683 | 0,284 / 0,341 | 0,314 / 0,359 | **0,442 / 0,477** |
| 25% | 9.208 | **0,481 / 0,501** | 0,336 / 0,371 | 0,460 / 0,492 |
| 50% | 18.417 | **0,511 / 0,514** | 0,351 / 0,393 | 0,485 / 0,502 |
| 100% | 36.834 | **0,522 / 0,529** | 0,366 / 0,398 | 0,503 / 0,517 |

Số trong bảng là test mAP / macro-F1 (ngưỡng riêng).

![Đường cong theo lượng dữ liệu](figures/dl/lc_datasize.png)

Trục X của hình dùng **thang log**: mỗi khoảng bằng nhau trên trục ứng với việc nhân số bài lên cùng một hệ số.
- Đường thẳng nghĩa là mỗi lần gấp đôi dữ liệu thì tăng một lượng như nhau. Hai đường frozen như vậy: khoảng +0,015 đến +0,025 mỗi lần.
- Đường cong thoải dần nghĩa là lợi ích giảm dần. Đường fine-tune như vậy: +0,197 → +0,030 → +0,011.

**Phân tích:**
- Fine-tune vượt frozen-title ở khoảng **8–9 nghìn bài**: khoảng 8,3 nghìn theo mAP và 8,7 nghìn theo macro-F1 (nội suy theo thang log).
- Ở mức 10%, fine-tune kém cả frozen-title (−0,158 mAP) lẫn frozen-full. Khoảng **65%** khoảng cách với frozen-title đến từ **một nhãn**:
  - `question_based` có AP 0,069 khi fine-tune, so với 0,580 khi frozen-title.
  - Với 3,7 nghìn bài, fine-tune không học được nhãn hiếm này. Lên 25% dữ liệu, AP nhảy lên 0,662.
- Ở mức 10%, val mAP **vẫn đang tăng** ở epoch cuối (0,196 → 0,239 → 0,280 → 0,289; epoch tốt nhất là 4). Fine-tune ở đây **chưa hội tụ**: chỉ có khoảng 460 bước cập nhật mà vẫn giữ lịch 4 epoch.
- Fine-tune trên 50% dữ liệu đã hơn frozen-title trên 100% (0,511 so với 0,503).
- Frozen full kém nhất ở mọi mức dữ liệu. Đây là trần của mean-pooling trên văn bản dài, không phải do thiếu dữ liệu.
- Thời gian fine-tune tăng tuyến tính theo lượng dữ liệu: 297 → 581 → 1.056 → 2.028 giây trên T4.

**Hạn chế:** mỗi mức chỉ 1 seed. Chưa thử tăng số epoch cho các tập nhỏ, nên chưa chắc 0,284 là mức tốt nhất của fine-tune trên 10% dữ liệu.

### 6.3. C – Siêu tham số

Mỗi biến thể chỉ đổi một tham số so với mốc.

| Biến thể | val mAP | test mAP | Δ mAP (95% CI) | macro-F1 | Δ macro-F1 (95% CI) |
|---|---:|---:|---|---:|---|
| *Mốc* | *0,512* | *0,522* | – | *0,529* | – |
| lr 1e-5 | 0,505 | 0,518 | −0,004 [−0,010; +0,003] | 0,521 | −0,007 [−0,014; +0,001] |
| lr 3e-5 | 0,512 | **0,523** | +0,001 [−0,003; +0,006] | 0,524 | −0,004 [−0,010; +0,003] |
| lr 5e-5 | 0,485 | 0,500 | **−0,022 [−0,032; −0,012]** | 0,509 | **−0,020 [−0,029; −0,010]** |
| `max_length` 128 | 0,504 | 0,518 | −0,004 [−0,011; +0,002] | 0,522 | −0,007 [−0,014; +0,001] |
| mean pooling | 0,505 | 0,507 | **−0,015 [−0,022; −0,009]** | 0,524 | −0,004 [−0,011; +0,004] |
| batch 64 | 0,507 | 0,515 | −0,007 [−0,013; −0,000] | 0,520 | **−0,009 [−0,016; −0,002]** |
| dropout 0,3 | 0,510 | 0,519 | −0,002 [−0,008; +0,002] | 0,528 | −0,000 [−0,008; +0,007] |

![So sánh siêu tham số](figures/dl/hp_compare.png)

![Val mAP theo epoch – learning rate](figures/dl/hp_lr_curves.png)

**Phân tích từng biến thể:**
- **Learning rate:** kết quả có dạng chữ U ngược.
  - **lr 5e-5** kém nhất, kém có ý nghĩa ở cả hai chỉ số. Quá trình học **không ổn định**: val mAP sụt từ 0,446 xuống 0,385 ở epoch 2 rồi mới hồi lại 0,485. Lr quá lớn làm xáo trộn trọng số pretrained.
  - **lr 1e-5** học chậm hơn và đi ngang ở mức khoảng 0,505.
  - lr 2e-5 (mốc) và 3e-5 là vùng tốt, cho kết quả ngang nhau.
- **Mean pooling:** mAP giảm có ý nghĩa (−0,015), nhưng macro-F1 không đổi. Mức giảm rải trên nhiều nhãn, lớn nhất ở `exaggeration` (−0,025) và `question_based` (−0,023). Token CLS dùng attention để tự chọn các token quan trọng; lấy trung bình 256 token thì các tín hiệu này bị loãng.
- **Batch 64:** macro-F1 giảm có ý nghĩa (−0,009); mAP giảm vừa chạm ngưỡng ý nghĩa. Lý do: cùng số epoch thì số bước cập nhật giảm một nửa, trong khi lr giữ nguyên.
- **`max_length` 128:**
  - Chất lượng: kém mốc một chút nhưng **không có ý nghĩa thống kê** (−0,004 mAP).
  - Chi phí: **nhanh hơn 1,75 lần** (1.144 so với khoảng 2.000 giây) và tốn ít VRAM hơn 20% (3,06 so với 3,83 GB) trên T4.
  - Đây là lựa chọn đổi một chút chất lượng lấy tốc độ.
- **Dropout 0,3:** không thay đổi gì. Overfit ở đây không phải do thiếu dropout.

**Kết luận:**
- **Không biến thể nào tốt hơn mốc**, kể cả trên validation, nên nếu chọn theo validation thì mốc vẫn là cấu hình được chọn.
- lr 5e-5, mean pooling và batch 64 kém hơn có ý nghĩa ở ít nhất một chỉ số.

**Hạn chế:** mỗi biến thể chỉ 1 seed. Mỗi lần chỉ đổi một tham số nên không thấy được tương tác giữa các tham số (ví dụ lr cao đi kèm batch lớn).

## 7. Phân tích lỗi

Model phân tích: ensemble 3 seed PhoBERT + BCE, ngưỡng riêng từng nhãn.

| Nhãn | Ngưỡng | Số bài dương | FP | FN | F1 |
|---|---:|---:|---:|---:|---:|
| curiosity | 0,29 | 1.057 | 527 | 374 | 0,603 |
| exaggeration | 0,23 | 828 | 635 | 307 | 0,525 |
| emotional | 0,30 | 622 | 280 | 270 | 0,561 |
| question | 0,44 | 397 | 215 | 41 | 0,736 |
| misleading | 0,13 | 274 | 291 | 195 | 0,245 |

### 7.1. "Nhầm lẫn" giữa các type cần so với tỉ lệ đồng xuất hiện thật

Đây là bài toán đa nhãn: một bài `misleading` hoàn toàn có thể **thật sự** cũng là `exaggeration`. Vì vậy tỉ lệ dự đoán chéo phải đặt cạnh tỉ lệ đồng xuất hiện trong nhãn thật thì mới biết mô hình có nhầm hay không.

| Bài thật là… | Thật cũng là exa | **Dự đoán** là exa | Thật cũng là cur | **Dự đoán** là cur | Recall của chính nhãn đó |
|---|---:|---:|---:|---:|---:|
| misleading | 0,45 | 0,45 | 0,32 | 0,42 | **0,29** |
| curiosity | 0,29 | 0,41 | – | – | 0,65 |
| emotional | 0,33 | 0,44 | 0,46 | 0,48 | 0,57 |

**Kết luận:**
- Với `misleading`, tỉ lệ bị dự đoán thêm `exaggeration` (45%) **khớp đúng** tỉ lệ đồng xuất hiện thật (45%). Đây không phải nhầm lẫn.
- Vấn đề thật của `misleading` là **recall thấp (29%)**: mô hình không nhận ra chính nhãn này.
- Phần mô hình đoán dư thật sự ("lan nhãn", tức thấy một kiểu clickbait thì gán luôn kiểu hay đi kèm) chỉ khoảng **+0,10 đến +0,12**, chủ yếu sang `exaggeration` và `curiosity`.

### 7.2. Đọc tay 25 lỗi nặng nhất của `misleading`

- **False positive** (mô hình nói có, nhãn nói không): ví dụ *"Mộc nhĩ cực tốt cho sức khỏe nhưng đừng chế biến theo cách này vì nguy hiểm như 'thuốc độc'…"* (xác suất 0,51). Bài đã có 3 nhãn clickbait khác và rất có thể cũng gây hiểu lầm, nhưng người gán nhãn (LLM) không gán `misleading`. Đây là dấu hiệu **nhãn không nhất quán**.
- **False negative** (nhãn nói có, mô hình cho khoảng 0,01): ví dụ *"Quên đi nỗi lo tài chính, hân hoan chào năm học mới cùng FE CREDIT"*. Chỉ đọc tiêu đề thì không thấy dấu hiệu gì. Tính "gây hiểu lầm" (PR trá hình làm tin tức) chỉ lộ ra khi đối chiếu tiêu đề với nội dung.

### 7.3. Các góc nhìn khác

- **Nhất quán với bài toán Detection:** mô hình gán ít nhất một type cho **12,5%** số bài không clickbait. Khi ghép pipeline, chỉ nên xuất type khi mô hình Detection dự đoán là clickbait.
- **Theo prompt gán nhãn:**
  - mAP trên phần `fast-v1` là 0,574; trên phần `v4.1` chỉ 0,378.
  - `exaggeration` sụp mạnh nhất trên `v4.1` (AP 0,137), vì prompt `v4.1` gần như không dùng nhãn này.
  - Ngược lại `question_based` lại tốt hơn trên `v4.1` (AP 0,754).
  - Mẫu hình: **nhãn ngữ nghĩa thì lệch giữa hai prompt, nhãn bề mặt thì ổn định.** Lỗi đến từ định nghĩa nhãn.
- **Theo độ dài nội dung:** F1 của `misleading` là 0,11 ở nhóm bài ngắn nhất và 0,29 ở nhóm dài nhất. `question_based` không phụ thuộc độ dài.

![mAP theo prompt](figures/dl/fig_prompt_version.png)

## 8. Đánh giá mô hình: đủ chỉ số, cross-domain, explainability

Phần này **không train lại mô hình nào**. Mục 8.1 và 8.2 tính lại từ `probs_val.csv` / `probs_test.csv` đã có. Mục 8.3 chạy suy luận checkpoint `t2_2_phobert_s42` trên toàn bộ 7.893 bài test (Kaggle T4). Ngưỡng luôn là ngưỡng riêng từng nhãn học trên validation.

### 8.1. Bảng kết quả đủ chỉ số

| Mô hình | macro-P | macro-R | macro-F1 | micro-P | micro-R | micro-F1 | mAP | Exact match | Hamming |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T2.1 PhoBERT đóng băng, full | 0,344 | 0,480 | 0,399 | 0,375 | 0,539 | 0,442 | 0,366 | 0,648 | 0,109 |
| T2.1 PhoBERT đóng băng, title | 0,461 | 0,600 | 0,517 | 0,477 | 0,625 | 0,541 | 0,503 | 0,701 | 0,085 |
| T2.1 XLM-R đóng băng, full | 0,330 | 0,501 | 0,386 | 0,342 | 0,547 | 0,420 | 0,350 | 0,626 | 0,121 |
| T2.1 XLM-R đóng băng, title | 0,441 | 0,581 | 0,497 | 0,453 | 0,603 | 0,517 | 0,471 | 0,691 | 0,091 |
| T2.2 PhoBERT s42 (**checkpoint nộp**) | 0,459 | 0,624 | 0,529 | 0,484 | 0,655 | 0,556 | 0,522 | 0,702 | 0,084 |
| T2.2 PhoBERT s13 | 0,463 | 0,633 | 0,528 | 0,469 | 0,635 | 0,539 | 0,519 | 0,706 | 0,087 |
| T2.2 PhoBERT s2026 | 0,466 | 0,613 | 0,526 | 0,480 | 0,627 | 0,544 | 0,527 | 0,711 | 0,085 |
| T2.2 XLM-R | 0,453 | 0,604 | 0,514 | 0,467 | 0,622 | 0,533 | 0,512 | 0,701 | 0,088 |
| T2.3 Weighted BCE | 0,461 | 0,640 | 0,527 | 0,461 | 0,647 | 0,539 | 0,521 | 0,698 | 0,089 |
| T2.4 Focal | 0,470 | 0,612 | 0,530 | 0,500 | 0,634 | 0,559 | 0,531 | 0,710 | 0,081 |
| T2.4 ASL | 0,454 | 0,640 | 0,529 | 0,474 | 0,661 | 0,552 | 0,530 | 0,694 | 0,086 |
| T2.6 PhoBERT title | 0,458 | 0,623 | 0,523 | 0,471 | 0,639 | 0,542 | 0,509 | 0,701 | 0,087 |
| **Ensemble 3 seed PhoBERT** | **0,482** | 0,605 | **0,534** | **0,506** | 0,627 | **0,560** | **0,534** | 0,717 | **0,079** |
| *Tham chiếu: đoán toàn 0* | *0* | *0* | *0* | *0* | *0* | *0* | – | ***0,726*** | *0,081* |

**Theo từng nhãn** (ensemble 3 seed; số trong ngoặc là checkpoint s42):

| Nhãn | Ngưỡng | Precision | Recall | F1 | AP | Số bài dương |
|---|---:|---:|---:|---:|---:|---:|
| curiosity | 0,29 | 0,565 (0,531) | 0,646 (0,694) | 0,603 (0,601) | 0,651 (0,634) | 1.057 |
| exaggeration | 0,23 | 0,451 (0,444) | 0,629 (0,641) | 0,525 (0,525) | 0,542 (0,534) | 828 |
| emotional | 0,30 | 0,557 (0,512) | 0,566 (0,624) | 0,561 (0,562) | 0,611 (0,594) | 622 |
| question | 0,44 | 0,624 (0,622) | **0,897** (0,889) | **0,736** (0,732) | 0,697 (0,690) | 397 |
| misleading | 0,13 | **0,214** (0,188) | 0,288 (0,274) | **0,245** (0,223) | 0,167 (0,158) | 274 |

**Nhận xét:**
- **Recall cao hơn precision ở mọi mô hình** (macro-R khoảng 0,60–0,64 so với macro-P khoảng 0,46). Ngưỡng tối ưu F1 đều thấp hơn 0,5, nên mô hình chọn cách "bắt rộng": bắt được nhiều bài thật, đổi lại báo nhầm nhiều hơn.
- `question_based` dễ nhất (recall 0,90, vì có dấu hiệu bề mặt là dấu "?"). `misleading` khó nhất ở **cả hai phía**: cứ 5 bài mô hình gán thì chỉ 1 bài đúng, và chỉ bắt được 29% số bài thật.
- **Exact match và Hamming không phân biệt được các mô hình.** Mô hình đoán toàn 0 có exact match 0,726, **cao hơn mọi mô hình**, và Hamming 0,081, ngang ensemble. Lý do là đa số bài không có nhãn nào. Vì vậy hai chỉ số này chỉ để tham khảo, không dùng để chọn mô hình.
- Thứ hạng các mô hình theo macro-P, macro-R và micro-F1 giống kết luận ở mục 4–5: fine-tune ≫ đóng băng, PhoBERT > XLM-R, các loss gần như ngang nhau sau khi chọn ngưỡng.

**Điểm mạnh:**
- Đủ các chỉ số mà đề tài yêu cầu (Accuracy, Precision, Recall, F1), kèm mAP không phụ thuộc ngưỡng.
- Có dòng tham chiếu "đoán toàn 0" để giải thích vì sao không dùng Accuracy làm chỉ số chính.

**Điểm yếu:**
- Các chỉ số đều tính trên một tập test duy nhất. Chỉ có T2.2 PhoBERT chạy 3 seed để đo độ dao động.

### 8.2. Cross-domain: theo nguồn báo, chuyên mục và prompt gán nhãn

Mô hình: ensemble 3 seed PhoBERT. Mỗi nhóm có khoảng tin cậy 95% cho macro-F1 (bootstrap 300 lần). Chỉ báo cáo nhóm có từ 150 bài trở lên.

![macro-F1 theo nguồn báo](figures/dl/fig_cross_domain_nguon_bao.png)

| Nhóm | Số bài | Tỉ lệ bài có nhãn | macro-F1 [95% CI] | mAP |
|---|---:|---:|---|---:|
| Mọi bài nhãn `fast-v1` (97% đến từ afamily, soha, docnhanh, eva, kenh14, saostar) | 3.191 | 48,5% | **0,557** [0,540; 0,574] | 0,574 |
| Bài nhãn `v4.1` của các báo không chính thống (cafef, phunuvietnam, 2 báo sức khỏe và vài báo nhỏ) | 870 | – | 0,462 | 0,488 |
| 9 báo chính thống, nhãn `v4.1` (vnexpress, tuoitre, dantri, thanhnien, znews…) | 3.832 | 12,1% | **0,355** [0,320; 0,390] | 0,339 |

- **Cao nhất:** afamily 0,585, soha 0,559, docnhanh 0,552. **Thấp nhất:** suckhoedoisong 0,150, vnexpress 0,203, tuoitre 0,223.
- Với nhandan và baochinhphu, F1 = 0, nhưng chỉ 2–3% số bài ở đây có nhãn (3 và 13 bài), quá ít để kết luận.
- **Theo chuyên mục** (chỉ có ở các báo v4.1): Sức khỏe 0,457 tốt nhất; Thế giới 0,255 và Pháp luật 0,286 kém nhất. 4.641 bài không có chuyên mục, chủ yếu là các báo giải trí; nhóm này đạt 0,552.

**Hai yếu tố chồng lên nhau:**
1. **Prompt gán nhãn:** 6 báo đứng đầu chính là 6 báo duy nhất (trong các báo có từ 150 bài test) có nhãn `fast-v1`. Toàn bộ báo chính thống đều có nhãn `v4.1`.
2. **Nguồn báo:** khi giữ cố định prompt `v4.1`, báo chính thống vẫn kém các báo khác (0,355 so với 0,462). Vậy văn phong báo chính thống tự nó cũng khó hơn: ít bài clickbait, và clickbait ở đây kín đáo hơn.

Mô hình tổng quát hóa kém nhất ở **báo chính thống**: đúng nơi clickbait hiếm, dạng nhẹ, và nhãn được gán theo định nghĩa chặt hơn.

**Điểm mạnh:**
- Không phải train lại. Có khoảng tin cậy cho từng nhóm.
- Tách được một phần ảnh hưởng của prompt ra khỏi ảnh hưởng của nguồn báo.

**Điểm yếu:**
- Đây là đánh giá **theo nhóm trên cùng một mô hình** (train trên mọi báo). Chưa phải cross-domain đúng nghĩa (train trên nhóm báo A, test trên nhóm báo B chưa từng thấy). Muốn làm vậy phải train lại.
- Nguồn báo và prompt vẫn chưa tách hết được, vì không có báo chính thống nào gán bằng `fast-v1`.
- Nhóm có ít bài dương thì F1 rất nhiễu, khoảng tin cậy rộng tới ±0,1.

### 8.3. Explainability: mô hình dựa vào đâu để dự đoán

Dùng hai cách bổ sung cho nhau:

| | (a) Tương quan từ – xác suất | (b) Occlusion trên chính mô hình |
|---|---|---|
| Cách làm | Với mỗi cụm 1–2 âm tiết xuất hiện trong ≥ 30 tiêu đề: xác suất TB của bài **có** cụm đó trừ xác suất TB của bài **không có** | Bỏ lần lượt từng từ (token `pyvi`) khỏi tiêu đề, giữ nguyên nội dung, chạy lại mô hình, đo xác suất giảm bao nhiêu. Thêm hai phép bỏ hẳn tiêu đề / bỏ hẳn nội dung |
| Đo được | Từ **đi kèm** với dự đoán cao | Từ mà mô hình **thật sự dùng** (quan hệ nhân quả với đầu ra) |
| Chi phí | Vài giây, không cần GPU | Khoảng 128 nghìn lượt suy luận (104.064 lượt bỏ từ + 3 × 7.893 lượt đầy đủ / bỏ tiêu đề / bỏ nội dung), chạy trên Kaggle T4 |

Phép (b) cùng ý tưởng với SHAP (gán điểm đóng góp cho từng từ), nhưng chỉ bỏ từng từ một nên không tính tương tác giữa các từ.

**Mô hình dựa vào tiêu đề hay nội dung?** (checkpoint s42, toàn bộ tập test)

| Đầu vào | macro-F1 | curiosity | exagg. | emotional | question | misleading |
|---|---:|---:|---:|---:|---:|---:|
| Đầy đủ | **0,528** | 0,600 | 0,525 | 0,562 | 0,732 | 0,223 |
| Bỏ nội dung (chỉ tiêu đề) | 0,447 | 0,547 | 0,365 | 0,444 | 0,722 | 0,158 |
| Bỏ tiêu đề (chỉ nội dung) | 0,249 | 0,358 | 0,332 | 0,377 | **0,066** | 0,111 |

- Bỏ tiêu đề làm macro-F1 **giảm một nửa**; `question_based` gần như mất hẳn. Bỏ nội dung chỉ giảm 0,08. **Tiêu đề mang phần lớn tín hiệu**, khớp với kết quả T2.6 (mục 5.1).
- Khi bỏ nội dung, xác suất trung bình của `exaggeration` tăng từ 0,11 lên 0,25. Nội dung đóng vai trò "phanh": giúp mô hình bỏ qua các tiêu đề nghe giật gân nhưng nội dung bình thường.
- Mô hình này luôn được train với cặp (tiêu đề, nội dung), nên bỏ một phần là đưa vào dạng đầu vào chưa từng gặp. Mức giảm 0,08 vì thế là cận trên. Mô hình train riêng cho tiêu đề (T2.6) chỉ kém 0,006.

**Từ trong tiêu đề được mô hình dùng nhiều nhất** (occlusion, trung bình trên các bài được dự đoán có nhãn):

![Occlusion trên tiêu đề](figures/dl/fig_occlusion_top_words.png)

| Nhãn | Từ quan trọng nhất (mức giảm xác suất khi bỏ từ) | Nhận xét |
|---|---|---|
| curiosity | bí ẩn (0,34), sự thật (0,28), bất ngờ (0,25), kỳ lạ, bí mật, tiết lộ, lý do, "này" | Đúng định nghĩa "giấu thông tin". "này" là từ chỉ trỏ kiểu "3 thứ **này**" |
| exaggeration | sốc (0,15), khó, chưa, đời, "!", đỉnh, cực, siêu, nhất | Từ cường điệu và dấu chấm than |
| emotional | sốc (0,24), khóc (0,12), ly hôn, ung thư, sợ, chết, tử vong | Từ cảm xúc mạnh và chủ đề bi kịch |
| question | **? (0,46)**, các từ còn lại < 0,02 | Gần như chỉ dựa vào dấu hỏi |
| misleading | ? (0,03), này, bất ngờ, ung thư, có thể… — **mọi từ đều < 0,035** | Không có từ nào quyết định |

**So sánh (a) và (b):**
- Hai cách khớp nhau ở các từ "tín hiệu thật": `?`, `bất ngờ`, `tiết lộ`, `sốc`, `khóc`.
- Khác nhau ở các từ chỉ **chủ đề**. Ví dụ "con giáp": theo (a) nó làm xác suất `exaggeration` tăng +0,58, nhưng theo (b) bỏ từ này đi xác suất chỉ giảm 0,02. Mô hình không dựa vào chữ "con giáp" mà vào toàn bộ ngữ cảnh bài tử vi. Phân tích tương quan đơn thuần sẽ kết luận sai ở đây.

**Vì sao `misleading` khó:**
- Bỏ một từ bất kỳ, xác suất `misleading` chỉ thay đổi trung bình tối đa 0,008 mỗi bài. Chỉ **2%** số bài có một từ làm thay đổi > 0,05 (so với 17–21% ở curiosity, exaggeration, emotional).
- Các từ có ảnh hưởng nhiều nhất lại là từ mượn của nhãn khác (`?`, `bất ngờ`) và từ chủ đề sức khỏe (`ung thư`, `có thể`).
- Nghĩa là mô hình **chưa học được dấu hiệu riêng** của `misleading`. Điều này khớp với định nghĩa của nhãn: "gây hiểu lầm" là quan hệ giữa tiêu đề và nội dung, không nằm trong từ ngữ của tiêu đề.

**Đọc ví dụ** (`occlusion_vi_du.csv`, 5 bài đúng chắc nhất và 5 bài sai nặng nhất cho mỗi nhãn, mỗi loại TP / FN / FP):
- **FN với xác suất khoảng 0,005** thường là tiêu đề tin tức bình thường nhưng lại mang nhãn, ví dụ *"Thủ tướng: Khánh thành tuyến cao tốc từ Cao Bằng tới Cà Mau vào 19/12/2025"* được gán `exaggeration`, hay *"Tin tài chính hôm nay 19/4: Giá vàng hạ nhiệt…"* được gán `curiosity`. Không từ nào có ảnh hưởng, và các nhãn này nhiều khả năng **gán sai**.
- **FP của `question_based`** đều là tiêu đề kết thúc bằng "?" nhưng không mang nhãn, ví dụ *"Công ty của Jennie bị chỉ trích thiếu năng lực và tệ hơn cả YG?"* (dấu "?" đóng góp 0,88). Trong khi đó *"Từ Hy Viên và chồng Hàn Quốc ly hôn sau 2 năm cưới?"*, cùng dạng câu, lại mang nhãn (TP, xác suất 0,91). Đây là chỗ định nghĩa nhãn chưa nhất quán ("câu hỏi tu từ để câu view" so với "đưa tin chưa xác nhận").
- Hai ví dụ trên củng cố kết luận ở mục 7: **một phần đáng kể "lỗi" là do nhãn**, không phải do mô hình.

**Điểm mạnh:**
- Phép (b) chạy trên chính mô hình nộp, trên toàn bộ 7.893 bài test, nên kết luận ổn định.
- Hai cách đối chiếu nhau, bóc được các từ chỉ chủ đề (tương quan giả).
- Giải thích được bằng cơ chế vì sao `question_based` dễ, vì sao `misleading` khó, và vì sao mô hình chỉ tiêu đề gần ngang mô hình đầy đủ.

**Điểm yếu:**
- Occlusion chỉ bỏ **từng từ một**: không thấy được tương tác (hai từ cùng có mặt mới có tác dụng), và không giải thích phần nội dung ở mức từ.
- Bỏ từ làm câu sai ngữ pháp, nên đầu vào lệch khỏi phân bố lúc train.
- Chưa dùng SHAP hay Integrated Gradients đầy đủ. Hai cách này chính xác hơn nhưng cần cài thêm thư viện và tốn tài nguyên hơn nhiều.

## 9. Kết luận

1. **Cấu hình cho điểm cao nhất:** fine-tune PhoBERT, đầu vào tiêu đề + nội dung, loss BCE, ngưỡng riêng từng nhãn. Kết quả mAP 0,522 ± 0,004, macro-F1 0,527 ± 0,002 (3 seed). Ensemble 3 seed đạt 0,533 / 0,534.
2. **Cấu hình nên dùng khi triển khai hoặc khi ít dữ liệu:** chỉ dùng tiêu đề.
   - Fine-tune chỉ tiêu đề kém không có ý nghĩa thống kê (−0,006 macro-F1) mà nhanh hơn 3,3 lần.
   - Khi có dưới khoảng 8–9 nghìn bài có nhãn, encoder đóng băng + chỉ tiêu đề là tốt nhất.
3. **Chọn ngưỡng quan trọng hơn chọn loss:** +0,07 so với ≤ 0,003 macro-F1. Focal và ASL chỉ tăng mAP nhẹ.
4. **PhoBERT tốt hơn XLM-R** có ý nghĩa thống kê, lại nhẹ và nhanh hơn.
5. **Cấu hình mốc đã gần tối ưu cục bộ** (thí nghiệm A và C). Điểm nghẽn là **overfit** và **chất lượng nhãn**: nhãn `misleading_presentation` và sự lệch giữa hai prompt gán nhãn. Không phải lượng dữ liệu hay siêu tham số.
6. **Đánh giá đủ chỉ số (mục 8.1):** mô hình thiên về recall (macro-R 0,61 so với macro-P 0,48 ở ensemble). Exact match và Hamming không dùng để chọn mô hình được, vì mô hình đoán toàn 0 đã đạt exact match 0,726.
7. **Khả năng tổng quát hóa (mục 8.2):** macro-F1 dao động từ 0,15 đến 0,59 giữa các nguồn báo. Mô hình kém nhất ở **báo chính thống** (0,355 so với 0,557 ở các báo giải trí nhãn `fast-v1`). Một phần do prompt gán nhãn, một phần do chính văn phong của nguồn báo.
8. **Mô hình dựa vào đâu (mục 8.3):** chủ yếu là tiêu đề (bỏ tiêu đề thì macro-F1 giảm một nửa). Các từ mô hình dùng khớp với định nghĩa nhãn (`?`, bí ẩn, bất ngờ, sốc, khóc…). Riêng `misleading` không có từ nào quyết định, nên muốn cải thiện nhãn này phải đối chiếu tiêu đề với nội dung.

**Hạn chế chung:**
- Phần lớn cấu hình chỉ chạy 1 seed.
- Nhãn do LLM sinh với hai prompt lệch nhau.
- Mô hình chỉ đọc 256 token đầu của bài.
- Mô hình hiệu chỉnh xác suất kém.
- Cross-domain mới là đánh giá theo nhóm, chưa có thí nghiệm train trên một nhóm báo rồi test trên nhóm khác.

**Hướng phát triển:**
- Đo độ đồng thuận giữa hai prompt gán nhãn.
- Xây mô hình đối chiếu tiêu đề với nội dung cho nhãn `misleading`.
- Chạy thêm seed cho Focal và ASL.
- Thử các cách chống overfit.
- Cross-domain đúng nghĩa: train trên báo giải trí, test trên báo chính thống và ngược lại (cần cùng một prompt gán nhãn).

## 10. File kèm theo

| File | Nội dung |
|---|---|
| `notebooks/notebook89edbe6783.ipynb` | Notebook Kaggle chạy **T2.1–T2.6** (có output) |
| `notebooks/3_1_type_transformer.ipynb` | Notebook Kaggle: các ô 1–3 chuẩn bị dữ liệu, ô 12–19 chạy và vẽ thí nghiệm bổ sung A / B / C (có output). Các ô T2.1–T2.6 (ô 4–11) không có output ở bản này, xem notebook trên |
| `notebooks/3_2_explain_occlusion.ipynb` | Notebook Kaggle chạy occlusion và ablation cho mục 8.3 |
| `results/3_deep_learning/gd6/danh_gia_day_du/` | Bảng đủ chỉ số của mọi mô hình (`bang1`) và theo từng nhãn (`bang2`), mục 8.1 |
| `results/3_deep_learning/gd6/cross_domain/` | Kết quả theo nguồn báo, chuyên mục, nhóm báo, prompt, nhóm báo × prompt (`bang3a`–`bang3e`), mục 8.2 |
| `results/3_deep_learning/gd6/explainability/` | Tương quan từ (a); occlusion (b): `ablation_tieu_de_noi_dung.csv`, `occlusion_tu_quan_trong_global.csv`, `occlusion_vi_du.csv`, `occlusion_tung_tu.csv.gz` (mọi lượt bỏ từ), mục 8.3 |
| `results/3_deep_learning/gd6/scripts/` | `gd6_eval.py` (mục 8.1, 8.2, 8.3a), `explain_occlusion.py` (mục 8.3b), `fig_cross_domain.py` (hình theo nguồn báo) |
| `results/3_deep_learning/runs_T2/<run>/` | `metrics.json`, `config.yaml`, `probs_val.csv`, `probs_test.csv` của 12 run chính |
| `results/3_deep_learning/runs_bo_sung_ABC/<run>/` | `metrics.json`, `config.yaml` của 18 run bổ sung |
| `results/3_deep_learning/results_bo_sung_ABC.csv` | Bảng tổng hợp 18 run bổ sung (Kaggle) |
| `results/3_deep_learning/bootstrap_bo_sung_ABC_vs_moc.csv` | Δ so với mốc và khoảng tin cậy 95% (bootstrap 500 lần), AP từng nhãn |
| `results/3_deep_learning/results_T2.csv` | Bảng tổng hợp các run chính |
| `results/3_deep_learning/analysis/` | Bootstrap, ngưỡng theo run, AP từng nhãn, theo prompt, phân tích lỗi (`errors/`) |
| `results/3_deep_learning/configs/` | Toàn bộ file YAML cấu hình |
| `results/3_deep_learning/label_stats.csv`, `prepare_report.json` | Thống kê nhãn theo split, `pos_weight`, kiểm tra dữ liệu |
| `figures/dl/*.png` | Các hình trong báo cáo |
| `checkpoints/` | Trọng số PhoBERT tốt nhất (xem `checkpoints/README.md`) |
