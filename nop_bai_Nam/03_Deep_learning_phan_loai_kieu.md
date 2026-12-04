# Báo cáo chi tiết 3 – Deep learning: phân loại kiểu clickbait bằng Transformer

**Người thực hiện:** Nam (Nhánh 2 – Người 2) · **Phạm vi:** thí nghiệm T2.1 – T2.6 và ba thí nghiệm bổ sung A / B / C
**Mã nguồn:** `clickbait-lens/src/type_classification/transformer/` · notebook `notebooks/3_type_transformer.ipynb`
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

## 8. Kết luận

1. **Cấu hình cho điểm cao nhất:** fine-tune PhoBERT, đầu vào tiêu đề + nội dung, loss BCE, ngưỡng riêng từng nhãn. Kết quả mAP 0,522 ± 0,004, macro-F1 0,527 ± 0,002 (3 seed). Ensemble 3 seed đạt 0,533 / 0,534.
2. **Cấu hình nên dùng khi triển khai hoặc khi ít dữ liệu:** chỉ dùng tiêu đề.
   - Fine-tune chỉ tiêu đề kém không có ý nghĩa thống kê (−0,006 macro-F1) mà nhanh hơn 3,3 lần.
   - Khi có dưới khoảng 8–9 nghìn bài có nhãn, encoder đóng băng + chỉ tiêu đề là tốt nhất.
3. **Chọn ngưỡng quan trọng hơn chọn loss:** +0,07 so với ≤ 0,003 macro-F1. Focal và ASL chỉ tăng mAP nhẹ.
4. **PhoBERT tốt hơn XLM-R** có ý nghĩa thống kê, lại nhẹ và nhanh hơn.
5. **Cấu hình mốc đã gần tối ưu cục bộ** (thí nghiệm A và C). Điểm nghẽn là **overfit** và **chất lượng nhãn**: nhãn `misleading_presentation` và sự lệch giữa hai prompt gán nhãn. Không phải lượng dữ liệu hay siêu tham số.

**Hạn chế chung:**
- Phần lớn cấu hình chỉ chạy 1 seed.
- Nhãn do LLM sinh với hai prompt lệch nhau.
- Mô hình chỉ đọc 256 token đầu của bài.
- Mô hình hiệu chỉnh xác suất kém.

**Hướng phát triển:**
- Đo độ đồng thuận giữa hai prompt gán nhãn.
- Xây mô hình đối chiếu tiêu đề với nội dung cho nhãn `misleading`.
- Chạy thêm seed cho Focal và ASL.
- Thử các cách chống overfit.

## 9. File kèm theo

| File | Nội dung |
|---|---|
| `notebooks/3_type_transformer.ipynb` | Notebook chạy trên Kaggle: các ô 1–3 chuẩn bị dữ liệu, ô 12–19 chạy và vẽ thí nghiệm bổ sung A / B / C (có output). Các ô T2.1–T2.6 (ô 4–11) được chạy ở một notebook Kaggle khác, nên trong bản này không có output |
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
