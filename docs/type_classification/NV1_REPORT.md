# Nhánh 2 – Nhiệm vụ 1: Phân loại chiến thuật clickbait đa nhãn bằng Machine Learning

Người thực hiện: **Nguyễn Minh Tuấn**. Nhánh Git: `feat/Type_Classification/Nguyen_Minh_Tuan`.
Phạm vi: NV1 (GĐ5 – xây dựng mô hình ML đa nhãn) và **GĐ6 (đánh giá, phân tích mô hình)** của Nhánh 2.
Dữ liệu: **dataset v2.0** (52.620 bài, nhãn GĐ3 mới, split GĐ5 của nhóm trưởng). Nhãn là **pseudo-label do AI
gán**. Mọi lựa chọn (mô hình, siêu tham số, ngưỡng) và phân tích làm trên train và **validation (7.893 bài)**.
Sau khi chốt, **test (7.893 bài) được chấm đúng một lần** (06/12/2026, mục 8.6); test cũng là nhãn AI, chưa phải gold.
Kết quả trên dữ liệu v1 được lưu nguyên tại [`nv1/v1/`](nv1/v1/NV1_REPORT_v1.md).

**Cách đọc:** người mới đọc Phần A (bức tranh chung) rồi mục 0 (tóm tắt). Người cần chi tiết kỹ thuật đọc mục 3–10.
Người muốn chạy lại hoặc sửa code đọc mục 15–16.

---

## A. Bức tranh chung: dự án, luồng việc của nhóm và phần việc của tôi

### A.1 Dự án làm gì

Đề tài *Phát hiện và phân tích clickbait trong tin tức trực tuyến bằng Machine Learning và NLP*. Hệ thống đọc
**tiêu đề + nội dung (+ ảnh)** của một bài báo tiếng Việt và trả lời ba câu hỏi:

| Bài toán | Câu hỏi | Kiểu đầu ra | Nhánh |
|---|---|---|---|
| Clickbait Detection | Bài có phải clickbait không? | 1 nhãn có/không + điểm | Nhánh 1 |
| **Clickbait Type Classification** | Bài dùng **chiến thuật** câu khách nào? | **0 đến 5 nhãn cùng lúc** (đa nhãn) | **Nhánh 2 (của tôi)** |
| Title–Content(–Image) Consistency | Tiêu đề có khớp nội dung, ảnh không? | Khớp / không khớp / thiếu bằng chứng | Nhánh 3 |

Năm chiến thuật (theo `quy tắc gán nhãn.docx` của nhóm): **Curiosity Gap** (cố ý giấu thông tin), **Exaggeration**
(phóng đại), **Emotional Bait** (kích thích cảm xúc), **Question-based** (câu hỏi làm mồi), **Misleading
Presentation** (trình bày dẫn đến kỳ vọng sai). Một tiêu đề có thể dùng nhiều chiến thuật cùng lúc, nên đây là
bài toán **đa nhãn**: mỗi nhãn là một câu hỏi có/không riêng.

### A.2 Luồng công việc của cả nhóm (8 giai đoạn theo PLAN)

```mermaid
flowchart LR
  G1[GĐ1<br/>Phân tích,<br/>thiết kế] --> G2[GĐ2<br/>Thu thập<br/>bài + ảnh]
  G2 --> G3[GĐ3<br/>Làm sạch,<br/>gán nhãn AI]
  G3 --> G4[GĐ4<br/>EDA]
  G4 --> G5[GĐ5<br/>Xây mô hình<br/>3 nhánh × 3 NV]
  G5 --> G6[GĐ6<br/>Đánh giá,<br/>phân tích]
  G6 --> G7[GĐ7<br/>Demo]
  G7 --> G8[GĐ8<br/>Tích hợp,<br/>báo cáo]
  style G5 fill:#cde2fb,stroke:#104281,stroke-width:2px
  style G6 fill:#cde2fb,stroke:#104281,stroke-width:2px
```

Hai ô tô màu xanh (GĐ5, GĐ6) là phạm vi của báo cáo này. GĐ5 có 9 người, chia 3 nhánh; mỗi nhánh 3 nhiệm vụ (NV):

| Nhánh 2 – Type | Người | Hướng | Câu hỏi chính |
|---|---|---|---|
| **NV1** | **Nguyễn Minh Tuấn** | **ML cổ điển đa nhãn + đặc trưng tiếng Việt** | Đặc trưng ngôn ngữ nào nhận ra từng chiến thuật? Mốc baseline là bao nhiêu? |
| NV2 | Trần Ngọc Nam | Transformer (PhoBERT, XLM-R), hàm loss, ngưỡng | Mô hình ngôn ngữ lớn hơn có tốt hơn không? |
| NV3 | Nguyễn Quang Anh | Quan hệ nhãn, đa phương thức (ảnh), học chung Detection–Type | Ảnh và quan hệ nhãn có giúp không? |

Ngoài GĐ5–6, tôi tham gia GĐ2: cào 8 báo mức 3 theo bảng phân công (21.391 bài trong dataset v2.0, bằng 40,7% số
bài và 71,9% số bài clickbait); phần đó không thuộc báo cáo này.

### A.3 NV1 nhận vào gì, làm gì, giao ra gì

```mermaid
flowchart LR
  subgraph IN[Nhận vào]
    I1[data_v2.csv – GĐ3<br/>55.562 bài, 5 nhãn Type]
    I2[split train/val/test – GĐ5<br/>của nhóm trưởng]
    I3[Quy tắc gán nhãn<br/>định nghĩa 5 chiến thuật]
    I4[EDA v2 – GĐ4<br/>tỉ lệ nhãn, đề xuất metric]
    I5[Plan train<br/>T1.1–T1.5, chỉ số bắt buộc]
  end
  subgraph DO[NV1 làm]
    D1[Dựng dataset_v2.0<br/>có kiểm tra]
    D2[33 đặc trưng tiếng Việt<br/>+ TF-IDF + embedding]
    D3[14 mô hình T1.0–T1.5<br/>giao thức OOF]
    D4[GĐ6: P/R/F1, chéo miền,<br/>lỗi, SHAP, so với NV2]
  end
  subgraph OUT[Giao ra]
    O1[Mốc baseline có kiểm định<br/>cho NV2, NV3]
    O2[Báo cáo, bảng, 16 hình]
    O3[Hàng đợi rà soát nhãn<br/>17.590 cặp cho nhóm]
    O4[Code + 25 test, CI xanh]
    O5[Kết quả test<br/>chấm một lần]
  end
  I1 --> D1
  I2 --> D1
  I3 --> D2
  I4 --> D3
  I5 --> D3
  D1 --> D2 --> D3 --> D4
  D4 --> O1
  D4 --> O2
  D3 --> O3
  D3 --> O4
  D4 --> O5
```

**Danh sách việc phải làm và nơi đã làm** (yêu cầu lấy từ `PLAN.docx`, `Plan train.docx` mục 2.2 và 2.5,
`Phân tích + Thiết kế bài toán.docx` mục 4.3):

| # | Việc phải làm | Nguồn yêu cầu | Trạng thái | Ở đâu |
|---|---|---|---|---|
| 1 | T1.1 TF-IDF + Binary Relevance | Plan train | Xong | Mục 4, 5 |
| 2 | T1.2 Classifier Chains, Label Powerset, One-vs-Rest SVM | Plan train | Xong | Mục 4, 5 |
| 3 | T1.3 Đặc trưng thủ công + ML (có One-vs-Rest CatBoost) | Plan train | Xong | Mục 3.2, 4 |
| 4 | T1.4 Đặc trưng ngữ nghĩa + ML | Plan train | Xong | Mục 4 |
| 5 | T1.5 Kết hợp đặc trưng | Plan train | Xong, thêm stacking | Mục 4, 6 |
| 6 | Đặc trưng riêng cho từng chiến thuật | Plan train | Xong | Mục 3.2 |
| 7 | Báo Macro-F1, Micro-F1, F1 từng nhãn, Hamming loss, vi phạm Detection–Type | Plan train 2.5 | Xong | Mục 5, 8.1, 8.3d |
| 8 | Trả lời câu hỏi nghiên cứu của nhánh (phần NV1) | Plan train 2.1 | Xong | Mục 7 |
| 9 | GĐ6: so sánh các mô hình | PLAN GĐ6 | Xong, kể cả so với NV2 | Mục 5, 8.5 |
| 10 | GĐ6: Accuracy, Precision, Recall, F1 | PLAN GĐ6 | Xong | Mục 8.1 |
| 11 | GĐ6: đánh giá chéo nguồn báo / chuyên mục | PLAN GĐ6 | Xong | Mục 8.2 |
| 12 | GĐ6: phân tích ca dự đoán sai, nhầm lẫn giữa các Type | PLAN GĐ6, Thiết kế 4.3 | Xong | Mục 8.3 |
| 13 | GĐ6: explainability (Feature Importance / SHAP) | PLAN GĐ6 | Xong | Mục 8.4 |
| 14 | Chấm tập test một lần (nhãn AI), so với NV2 trên cùng test | Yêu cầu nhóm trưởng 06/12 | Xong | Mục 8.6 |

---

## 0. Tóm tắt một trang

| Câu hỏi | Trả lời ngắn | Bằng chứng |
|---|---|---|
| Mô hình tốt nhất? | **Stacking** (late fusion 5 mô hình nền): Macro-F1 **0,499** [0,485–0,513], Micro-F1 0,519, Hamming 0,092, Macro AUPRC 0,457 | Bảng 1 |
| Trên tập test? | Chấm một lần, không chọn lại gì: stacking **0,499** [0,484–0,513], **bằng validation**; 14 mô hình lệch val–test từ −0,007 đến +0,020 | Mục 8.6 |
| Hơn baseline bao nhiêu? | +0,044 so với TF-IDF tiêu đề (p < 0,001); **+0,352** so với đoán theo tỉ lệ (0,147) | Bảng 4 |
| Cải tiến so với plan? | Stacking hơn "ghép đặc trưng" của plan **+0,042** (p < 0,001); ngưỡng từng nhãn +0,063; giao thức OOF không rò rỉ | Mục 6 |
| Nhãn nào dễ/khó? | Question 0,697 (dấu `?` gần như đủ) · Curiosity 0,565 · Emotional 0,517 · Exaggeration 0,508 · **Misleading 0,208** | Bảng G2 |
| Mô hình có học "nguồn báo"/"chuyên mục" thay vì chiến thuật? | Phần lớn **không**: bỏ hẳn một báo khỏi train, AUPRC trên báo đó giảm trung bình 0,007; bỏ một chuyên mục giảm trung bình 0,032, lớn nhất "Thế giới" 0,123 | Mục 8.2 |
| Giải thích được? | SHAP chính xác (TreeSHAP): dấu `?` (Question), từ điển tò mò/cảm xúc, **tiêu đề dài và ít trùng từ với sapo** (Curiosity/Exaggeration/Emotional); khớp kiểm định thống kê độc lập | Mục 8.4 |
| Lỗi đến từ đâu? | 80% dương tính giả nằm ở pipeline gán nhanh (chỉ chiếm 40% bài) (tỉ lệ nhãn cao gấp 6 lần pipeline đồng thuận); nhiều lỗi "tự tin nhất" thực chất là **nhãn sai/thiếu** | Mục 8.3, 9 |
| Trần hiệu năng? | Hai lượt gán AI trên cùng bài chỉ đồng ý κ = 0,43–0,66 → nhãn là giới hạn chính, không phải mô hình | Mục 9 |
| Thêm dữ liệu có giúp? | Có nhưng giảm dần: AUPRC 0,361 (10%) → 0,437 (100%); từ 75% → 100% chỉ +0,007; Misleading đứng ở ~0,10 | Mục 10 |
| So với Transformer (NV2)? | Validation: PhoBERT fine-tune hơn stacking **+0,053 Macro AP** (0,510 so với 0,457), Misleading gần bằng (0,122 so với 0,115). **Cùng tập test:** hơn +0,056 Macro AP (0,522 so với 0,467) và +0,028 Macro-F1 (0,527 so với 0,499), hơn ở cả 5 nhãn. Đổi lại NV1 chạy trên CPU, giải thích được | Mục 8.5, 8.6 |

**Đóng góp chính của cá nhân** (chi tiết mục 12): toàn bộ pipeline NV1 (đặc trưng tiếng Việt, 14 cấu hình mô hình,
giao thức đánh giá OOF, kiểm định), toàn bộ GĐ6 cho NV1 (P/R/F1, cross-domain theo nguồn và chuyên mục, phân tích
lỗi, SHAP), phân tích **chất lượng nhãn** cho cả nhóm (κ, thiên lệch pipeline, Confident Learning, hàng đợi rà
soát 17.590 cặp bài–nhãn), script dựng snapshot v2 có kiểm tra, chấm test một lần, 25 unit test, CI xanh.

---

## 1. Điểm xuất phát: ban đầu như thế nào

**Yêu cầu từ plan (Nhánh 2, NV1):** T1.1 TF-IDF + Binary Relevance; T1.2 Classifier Chains / Label Powerset;
T1.3 đặc trưng thủ công; T1.4 đặc trưng ngữ nghĩa; T1.5 kết hợp đặc trưng. Báo Macro-F1, Micro-F1, F1 từng nhãn,
Hamming loss và tỉ lệ vi phạm logic Detection–Type.

**Những chỗ khiến bài toán khó hơn phân loại văn bản thông thường** (cách xử lý và kết quả ở mục 11):

| Chỗ khó | Thấy trong dữ liệu | Hệ quả nếu làm theo cách thông thường |
|---|---|---|
| Nhãn do AI gán, chưa có gold người gán | Hai lượt gán trên cùng bài chỉ khớp κ = 0,43–0,66 | Điểm test chỉ đo mức bắt chước quy trình gán nhãn; trần điểm thấp |
| Bài trùng/gần trùng | Nhóm `leakage_group_id` gom bài cùng nội dung | CV ngẫu nhiên hoặc chọn trên validation cho điểm bị thổi phồng |
| 5 nhãn mất cân bằng mạnh | Misleading 3,5%; đoán toàn 0 đúng 96,5% | Ngưỡng 0,5 cho F1 thấp; Accuracy cao nhưng không nói gì |
| Nhãn đi kèm nhau | P(Curiosity \| Emotional) = 0,45 | Mô hình độc lập từng nhãn bỏ qua thông tin này |
| Đặc trưng khác loại | TF-IDF thưa ~400 nghìn cột, đặc trưng dày ~1.200 cột | Ghép thẳng vào một mô hình (T1.5 của plan) làm **giảm** điểm |
| Chiến thuật lẫn chủ đề và nguồn báo | Chỉ biết tên báo đạt Macro-F1 0,258; từ nổi bật có "con giáp, ung thư" | Mô hình học chủ đề/nguồn thay cho chiến thuật |
| Misleading cần đối chiếu nội dung | Hình thức tiêu đề không có dấu hiệu rõ | Đặc trưng chỉ từ tiêu đề không đủ |

**Phiên bản v1** (19.629 bài train) đã làm đủ T1.1–T1.5: stacking Macro-F1 0,506 trên validation v1
([báo cáo v1](nv1/v1/NV1_REPORT_v1.md)). Bản này chạy lại toàn bộ trên dataset v2.0 và thêm GĐ6.

---

## 2. Bài toán và dữ liệu v2

Mỗi bài có 5 nhãn nhị phân độc lập (thứ tự theo contract): `curiosity_gap`, `exaggeration`, `emotional_bait`,
`question_based`, `misleading_presentation`. Ràng buộc: `clickbait=1` ⇔ có ≥ 1 Type.

- **Snapshot** `dataset_v2.0` dựng bằng [`scripts/type_nv1_dataset_v2.py`](../../scripts/type_nv1_dataset_v2.py):
  `data_v2.csv` (GĐ3) + file split của nhóm trưởng (GĐ5) **chép nguyên byte**. Kiểm tra tự động: 0 nhãn thiếu,
  0 vi phạm Detection–Type, 0 nhóm leakage vượt split; manifest ghi SHA-256 mọi file.
- **Vì sao còn 52.620 trên 55.562 bài:** `data_v2.csv` có 55.562 bài, nhưng EDA GĐ4 chỉ cho **52.620 bài đạt
  bộ lọc `merge_ready`** (94,71%) vào ba split. 2.942 bài bị loại vì còn trường nhãn bị che, trạng thái gán nhãn chưa
  xong, hoặc chưa nối được metadata và ảnh. NV1 dùng đúng 52.620 bài trong split của nhóm, nên số liệu khớp EDA GĐ4.
- **Nhãn Unknown:** quy tắc gán nhãn cho phép mỗi Type nhận `1 / 0 / Unknown` (null). Trong 2.942 bài bị loại có
  797 bài mang ít nhất một nhãn Unknown; **trong 52.620 bài được dùng không có bài nào**. Script dựng dữ liệu dừng
  với lỗi nếu gặp nhãn khác `0/1`, nên NV1 không phải đoán hay điền giá trị cho nhãn Unknown.
- Train **36.834** / validation **7.893** / test 7.893 (chỉ chấm một lần ở cuối, mục 8.6). 22 nguồn báo.
- Tỉ lệ dương (train): Curiosity 13,4% · Exaggeration 10,5% · Emotional 7,9% · Question 5,0% · Misleading 3,5%;
  bằng nhau giữa các split (split phân tầng tốt).
- Trung bình **0,40 nhãn/bài**; 32 tổ hợp nhãn; 72,6% bài không có nhãn nào.
- Đồng xuất hiện: P(Curiosity | Emotional) = 0,45; P(Exaggeration | Misleading) = 0,44 (hình 2).
- Đầu vào mô hình: tiêu đề, sapo, 2.000 ký tự đầu nội dung. **Không** dùng nguồn, người gán, pipeline làm đặc
  trưng (đúng `label_schema.json`); các trường này chỉ dùng để **phân tích** chất lượng dữ liệu và lỗi.

![Tỉ lệ nhãn](nv1/figures/1_ti_le_nhan.png) ![Đồng xuất hiện](nv1/figures/2_dong_xuat_hien.png)

---

## 3. Hướng giải quyết

```mermaid
flowchart LR
  A[data_v2.csv + split GĐ5] -->|type_nv1_dataset_v2.py<br/>kiểm tra + SHA-256| B[dataset_v2.0]
  B -->|type_nv1_features.py| C[Cache đặc trưng<br/>33 thủ công + e5-small]
  B --> D[TF-IDF<br/>âm tiết + ký tự]
  C --> E[14 cấu hình T1.0–T1.5]
  D --> E
  E -->|5-fold GroupKFold<br/>theo leakage group| F[Xác suất OOF]
  F -->|chọn siêu tham số: AUPRC<br/>chọn ngưỡng từng nhãn| G[Refit trên train]
  G -->|chấm 1 lần| H[Validation<br/>CI bootstrap theo nhóm]
  F --> I[Stacking: LR trên logit OOF<br/>của 5 mô hình nền]
  I --> H
  H --> J[GĐ6: P/R/F1, LOSO/LOCO,<br/>lỗi, SHAP]
  F --> K[Chất lượng nhãn:<br/>κ, Confident Learning]
```

### 3.1 Giao thức đánh giá (điểm khác biệt quan trọng nhất)

1. 5-fold **GroupKFold** trên train theo `leakage_group_id`: bài trùng/gần trùng luôn ở cùng fold.
2. Mỗi điểm lưới siêu tham số → xác suất **out-of-fold** (OOF); chọn điểm có **macro AUPRC** OOF cao nhất
   (không phụ thuộc ngưỡng, ổn định với nhãn hiếm).
3. Ngưỡng (0,5 cố định / 1 ngưỡng chung / **từng nhãn**) chọn trên OOF.
4. Refit trên toàn bộ train → chấm validation **đúng một lần** với ngưỡng đã cố định.
5. 95% CI bằng bootstrap **theo nhóm leakage** (1.000 lần); so sánh mô hình bằng bootstrap ghép cặp (2.000 lần),
   cả Macro-F1 lẫn từng nhãn.

**Vì sao đáng tin:** validation không tham gia bất kỳ lựa chọn nào. Kiểm chứng: OOF Macro-F1 trên train và Macro-F1
validation chênh **≤ 0,012** ở mọi mô hình (Bảng 1, cột cuối) → không quá khớp khi chọn mô hình/ngưỡng.

**Khác với đề xuất của EDA GĐ4, và lý do.** EDA GĐ4 đề xuất *chọn ngưỡng trên validation*. NV1 cố ý chọn ngưỡng trên
**OOF của train** thay vì validation:

| Cách | Ngưỡng học trên | Điểm báo cáo chấm trên | Hệ quả |
|---|---|---|---|
| Đề xuất EDA (NV2 cũng làm vậy) | validation | test | Phải mở test để có điểm không lạc quan; test chỉ có nhãn AI |
| **NV1** | OOF 5-fold của train | validation | Validation vẫn "sạch"; **test giữ nguyên** cho gold sau này |

Nếu vừa chọn ngưỡng vừa báo điểm trên cùng validation, điểm sẽ lạc quan vì ngưỡng đã "nhìn" chính các bài được chấm.
Cách của NV1 tránh được điều đó mà không cần đụng test. Cái giá: OOF đến từ mô hình học trên 4/5 train, hơi khác mô
hình cuối; chênh OOF–validation ≤ 0,012 cho thấy cái giá này nhỏ.

### 3.2 Đặc trưng tiếng Việt (giải thích được)

[`src/type_classification/features.py`](../../src/type_classification/features.py), 33 đặc trưng: độ dài, dấu
`? ! … " :`, tỉ lệ chữ hoa, số; **từ điển 5 chiến thuật** ([`lexicons.py`](../../src/type_classification/lexicons.py),
giả thuyết viết từ định nghĩa nhãn); mật độ từ cảm xúc/cường điệu trong nội dung; **quan hệ tiêu đề–nội dung**
(độ phủ từ tiêu đề trong sapo/đầu bài/toàn bài, số trong tiêu đề không có trong bài, tỉ lệ dài tiêu đề/sapo).

Kiểm định trên train (`type_nv1_eda.py`):

- Mann-Whitney U + Benjamini-Hochberg: **133/165** cặp đặc trưng × nhãn có ý nghĩa (q < 0,001). Mạnh nhất: dấu `?`
  với Question (rank-biserial **+0,86**); tỉ lệ dài tiêu đề/sapo với Exaggeration/Curiosity/Emotional (+0,49 – +0,52);
  tiêu đề **ít trùng từ với sapo** đi kèm clickbait (−0,44 – −0,47) (hình 3).
- Từ điển (Fisher): Question chứa từ hỏi 67,2% so với 7,5% (**OR 25,2**); Emotional OR 7,7; Curiosity OR 7,3;
  Exaggeration OR 2,8 → mọi giả thuyết được xác nhận, Exaggeration yếu nhất (từ cường điệu phụ thuộc ngữ cảnh).
- **Fightin' Words** (log-odds, prior Dirichlet): ngoài từ chiến thuật ("ngờ, lộ, bí mật" – Curiosity; "khóc, sốc,
  bật khóc" – Emotional; "gì, nào, vì sao" – Question) xuất hiện **từ chủ đề**: "tôi, chồng, mẹ" (tâm sự gia đình),
  "con giáp, tài lộc, ung thư, trắc nghiệm tâm lý" (tử vi, sức khoẻ). → Nguy cơ học **thể loại bài** thay vì
  chiến thuật; được kiểm tra bằng LOSO/LOCO (mục 8.2).

![Hiệu ứng đặc trưng](nv1/figures/3_hieu_ung_dac_trung.png)
![Từ khoá đặc trưng](nv1/figures/4_tu_khoa_dac_trung.png)

---

## 4. Mô hình (T1.0–T1.5)

| Mã plan | Cấu hình | Mục đích |
|---|---|---|
| T1.0 | Prior (đoán theo tỉ lệ); Source-only (chỉ biết tên báo, **chẩn đoán**) | Mốc tối thiểu; đo mức nguồn báo giải thích nhãn |
| T1.1 | TF-IDF (âm tiết 1–2-gram + ký tự 2–5-gram tiêu đề; 1–2-gram nội dung) + Binary Relevance (LR cân bằng lớp) | Baseline; tiêu đề vs tiêu đề + nội dung |
| T1.2 | Ensemble Classifier Chains (5 chuỗi ngẫu nhiên), Label Powerset, OvR Linear SVM (hiệu chỉnh Platt) | Khai thác quan hệ nhãn |
| T1.3 | 33 đặc trưng thủ công + LR / CatBoost | Giải thích được |
| T1.4 | Embedding `multilingual-e5-small` của tiêu đề, sapo, nội dung + 3 cosine; LR / CatBoost (+ thủ công) | Ngữ nghĩa |
| T1.5 | Ghép tất cả vào 1 LR (early fusion, như plan); **Stacking**: mỗi nhãn 1 LR trên logit OOF của 5 mô hình nền × 5 nhãn; ablation chỉ logit cùng nhãn | Kết hợp |

---

## 5. Kết quả

![So sánh mô hình](nv1/figures/6_so_sanh_mo_hinh.png)

### Bảng 1. So sánh mô hình trên validation (ngưỡng từng nhãn chọn trên OOF)

| Mã | Mô hình | Macro-F1 [95% CI] | Micro-F1 | Hamming ↓ | Subset acc | Macro AUPRC | OOF Macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|
| T1.0 | Prior | 0,147 [0,141–0,153] | 0,149 | 0,919 | 0,000 | 0,081 | 0,147 |
| T1.0 | Source-only *(chẩn đoán)* | 0,258 [0,248–0,268] | 0,275 | 0,302 | 0,449 | 0,163 | 0,259 |
| T1.1 | TF-IDF tiêu đề + BR | 0,455 [0,440–0,469] | 0,484 | 0,102 | 0,658 | 0,416 | 0,449 |
| T1.1 | TF-IDF tiêu đề + nội dung + BR | 0,479 [0,464–0,495] | 0,508 | 0,094 | 0,679 | 0,437 | 0,469 |
| T1.2 | Classifier Chains | 0,474 [0,459–0,488] | 0,502 | 0,097 | 0,688 | 0,436 | 0,465 |
| T1.2 | Label Powerset | 0,450 [0,436–0,464] | 0,466 | 0,108 | 0,604 | 0,408 | 0,438 |
| T1.2 | OvR SVM | 0,476 [0,461–0,490] | 0,506 | 0,096 | 0,672 | 0,435 | 0,470 |
| T1.3 | Thủ công + LR | 0,428 [0,414–0,441] | 0,431 | 0,123 | 0,649 | 0,357 | 0,434 |
| T1.3 | Thủ công + CatBoost | 0,438 [0,425–0,451] | 0,439 | 0,122 | 0,646 | 0,378 | 0,443 |
| T1.4 | Semantic + LR | 0,442 [0,427–0,456] | 0,449 | 0,110 | 0,634 | 0,396 | 0,438 |
| T1.4 | Semantic + thủ công + CatBoost | 0,476 [0,462–0,490] | 0,493 | 0,109 | 0,650 | 0,439 | 0,483 |
| T1.5 | Ghép tất cả + LR (plan) | 0,457 [0,442–0,472] | 0,479 | 0,098 | 0,663 | 0,419 | 0,452 |
| T1.5 | **Stacking** | **0,499 [0,485–0,513]** | **0,519** | **0,092** | **0,695** | **0,457** | 0,495 |
| T1.5 | Stacking chỉ logit cùng nhãn *(ablation)* | 0,492 [0,477–0,506] | 0,510 | 0,096 | 0,688 | 0,454 | 0,496 |

### Bảng 2. F1 từng nhãn (validation)

| Mô hình | Curiosity | Exaggeration | Emotional | Question | Misleading |
|---|---:|---:|---:|---:|---:|
| Prior | 0,236 | 0,190 | 0,146 | 0,096 | 0,067 |
| TF-IDF tiêu đề + BR | 0,536 | 0,471 | 0,457 | 0,659 | 0,152 |
| TF-IDF tiêu đề + nội dung + BR | 0,557 | 0,494 | 0,488 | 0,673 | 0,186 |
| OvR SVM | 0,550 | 0,491 | 0,492 | 0,667 | 0,178 |
| Thủ công + CatBoost | 0,498 | 0,456 | 0,414 | 0,693 | 0,130 |
| Semantic + thủ công + CatBoost | 0,552 | 0,483 | 0,497 | 0,695 | 0,154 |
| **Stacking** | **0,565** | **0,508** | **0,517** | **0,697** | **0,208** |

Đủ 14 mô hình: [`nv1/results_tables.md`](nv1/results_tables.md).

### Bảng 3. Chiến lược ngưỡng (Macro-F1 validation)

| Mô hình | 0,5 cố định | 1 ngưỡng chung | Từng nhãn |
|---|---:|---:|---:|
| OvR SVM | 0,368 | 0,431 | **0,476** |
| Stacking | 0,436 | 0,492 | **0,499** |
| Label Powerset | 0,420 | 0,426 | **0,450** |
| TF-IDF tiêu đề + nội dung + BR | 0,474 | 0,475 | **0,479** |

Ngưỡng từng nhãn chọn trên OOF **không bao giờ kém** 0,5 cố định ở cả 14 mô hình; lợi nhất với mô hình không cân bằng
lớp sẵn (SVM **+0,108**, stacking **+0,063**). Với LR đã `class_weight="balanced"`, 0,5 đã gần tối ưu.

![Threshold](nv1/figures/8_threshold.png) ![F1 từng nhãn](nv1/figures/7_f1_tung_nhan.png)

---

## 6. Hướng tối ưu: đã tối ưu gì và hiệu quả ra sao

| # | Tối ưu | Lý do | Hiệu quả (đo được) |
|---|---|---|---|
| 1 | **Stacking (late fusion)** thay "ghép đặc trưng" của plan | TF-IDF thưa ~400k chiều lấn át 1.200 chiều dày khi ghép vào 1 LR | +0,042 so với ghép (p < 0,001); ghép còn **thua** TF-IDF đơn −0,022 |
| 2 | Meta-model học trên **logit OOF** | Không rò rỉ: meta không bao giờ thấy dự đoán của mô hình nền trên bài nó đã học | OOF 0,495 ≈ validation 0,499 |
| 3 | **Ngưỡng từng nhãn** chọn trên OOF | Nhãn hiếm, xác suất mô hình không hiệu chỉnh | +0,063 (stacking), +0,108 (SVM) |
| 4 | Chọn siêu tham số theo **AUPRC** thay F1 | F1 phụ thuộc ngưỡng, nhiễu với nhãn 3,5% | Thứ hạng 12 mô hình theo AUPRC OOF và validation: Spearman 0,99 |
| 5 | TF-IDF **âm tiết + ký tự** | Tiếng Việt viết tách âm tiết; ký tự bắt được dấu câu, viết hoa, biến thể | TF-IDF tiêu đề một mình (0,455) đã hơn embedding ngữ nghĩa (0,442) |
| 6 | `class_weight="balanced"` | Mất cân bằng | Ngưỡng 0,5 đã gần tối ưu với BR (Bảng 3) |

Các việc kỹ thuật giúp chạy lại được (cache embedding, fit song song, ghi phiên bản dữ liệu vào `run_id`) nằm ở mục 15.

---

## 7. Kiểm định thống kê và trả lời câu hỏi nghiên cứu

### Bảng 4. Bootstrap ghép cặp theo nhóm leakage (2.000 lần)

| So sánh (A − B) | ΔMacro-F1 | 95% CI | p (A không tốt hơn) |
|---|---:|---|---:|
| Stacking − TF-IDF tiêu đề (baseline T1.1) | **+0,044** | [+0,033; +0,055] | < 0,001 |
| Thêm nội dung: TF-IDF tiêu đề + nội dung − tiêu đề | +0,024 | [+0,016; +0,032] | < 0,001 |
| Classifier Chains − Binary Relevance | −0,006 | [−0,014; +0,003] | 0,915 |
| Ghép tất cả (early fusion) − TF-IDF tiêu đề + nội dung | −0,022 | [−0,035; −0,010] | 1,000 |
| **Stacking (late fusion) − ghép tất cả** | **+0,042** | [+0,031; +0,052] | < 0,001 |
| Stacking logit mọi nhãn − chỉ logit cùng nhãn | +0,007 | [+0,001; +0,014] | 0,006 |
| Thủ công + CatBoost − Prior | +0,291 | [+0,279; +0,303] | < 0,001 |

### Bảng 4b. Ablation theo từng nhãn (ΔF1)

| Ablation (A − B) | Curiosity | Exaggeration | Emotional | Question | Misleading |
|---|---:|---:|---:|---:|---:|
| Thêm nội dung | +0,021\* | +0,022\* | +0,030\* | +0,014\* | **+0,034\*** |
| Stacking: logit mọi nhãn − chỉ cùng nhãn | +0,006 | +0,004 | **+0,016\*** | 0,000 | +0,013 |

\* khoảng tin cậy 95% không chứa 0.

| Câu hỏi nghiên cứu (plan) | Trả lời từ NV1 | Bằng chứng |
|---|---|---|
| Loại nào phát hiện được chỉ từ đặc trưng ngôn ngữ? | **Question-based**: 33 đặc trưng đạt F1 0,693, ngang stacking (0,697) và hơn TF-IDF (0,673); dấu `?` r = +0,86 | Bảng 2, mục 3.2 |
| Loại nào cần nội dung? | Nội dung giúp **cả 5 nhãn** có ý nghĩa; nhiều nhất **Misleading (+0,034)** và Emotional (+0,030), ít nhất Question (+0,014), đúng với định nghĩa: "gây hiểu lầm" phải đối chiếu nội dung, câu hỏi nằm ở tiêu đề | Bảng 4b |
| Quan hệ đồng xuất hiện có giúp? | **Ít, và chỉ khi học trên đầu ra mô hình**: Chains không hơn BR (p = 0,92); stacking xem logit mọi nhãn hơn chỉ cùng nhãn +0,007 (p = 0,006), tập trung ở Emotional (+0,016) | Bảng 4, 4b |
| Có nên dùng ngưỡng riêng từng nhãn? | **Có**: không bao giờ kém 0,5; +0,063 – +0,108 | Bảng 3 |
| Embedding ngữ nghĩa có đủ? | **Không một mình** (0,442 < TF-IDF tiêu đề 0,455): clickbait phụ thuộc **cách viết** hơn **nghĩa**; nhưng có ích khi kết hợp | Bảng 1 |
| Joint Detection–Type? | Thuộc NV3; NV1 cung cấp mốc vi phạm logic (13,4% / 27,9%) | Mục 8.3 |

**Thay đổi so với v1 (trung thực):** ở v1, stacking mọi nhãn ≈ cùng nhãn (+0,001, p = 0,43) và nội dung không giúp
Question. Với dữ liệu gấp đôi, hai hiệu ứng nhỏ này trở nên có ý nghĩa. Kết luận vững qua cả hai phiên bản:
stacking > từng mô hình đơn, ghép thẳng < mô hình đơn, Chains ≈ BR, ngưỡng từng nhãn luôn có lợi.

---

## 8. GĐ6 – Đánh giá và phân tích mô hình

Script: [`scripts/type_nv1_gd6.py`](../../scripts/type_nv1_gd6.py); bảng đầy đủ:
[`nv1/gd6_tables.md`](nv1/gd6_tables.md); số liệu máy đọc: [`nv1/gd6.json`](nv1/gd6.json) (chỉ mã bài, không có
tiêu đề).

### 8.1 Accuracy, Precision, Recall, F1

**Bảng G1 (rút gọn).** Macro trên 5 nhãn, validation.

| Mô hình | Macro-P | Macro-R | Macro-F1 | Micro-F1 | Subset accuracy | Hamming ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Prior | 0,081 | 1,000 | 0,147 | 0,149 | 0,000 | 0,919 |
| TF-IDF tiêu đề + nội dung + BR | 0,416 | 0,567 | 0,479 | 0,508 | 0,679 | 0,094 |
| Semantic + thủ công + CatBoost | 0,391 | 0,621 | 0,476 | 0,493 | 0,650 | 0,109 |
| Ghép tất cả + LR | 0,407 | 0,530 | 0,457 | 0,479 | 0,663 | 0,098 |
| **Stacking** | **0,431** | 0,598 | **0,499** | **0,519** | **0,695** | **0,092** |

**Bảng G2. Từng nhãn của stacking**

| Nhãn | Ngưỡng | Bài dương (val) | Precision | Recall | F1 | Accuracy | Đoán toàn 0 | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Curiosity | 0,71 | 1.057 | 0,496 | 0,656 | 0,565 | 0,865 | 0,866 | 0,563 |
| Exaggeration | 0,75 | 828 | 0,450 | 0,583 | 0,508 | 0,882 | 0,895 | 0,488 |
| Emotional | 0,79 | 622 | 0,453 | 0,603 | 0,517 | 0,911 | 0,921 | 0,538 |
| Question | 0,83 | 397 | 0,598 | 0,836 | 0,697 | 0,964 | 0,950 | 0,582 |
| Misleading | 0,74 | 274 | 0,155 | 0,314 | 0,208 | 0,917 | 0,965 | 0,115 |

Nhận xét:
- **Accuracy gây ảo giác**: cột "Đoán toàn 0" là Accuracy khi đoán "không" cho mọi bài (1 − tỉ lệ dương). Ở 4/5 nhãn
  stacking có Accuracy thấp hơn mốc này dù F1 cao hơn nhiều; Misleading 91,7% so với 96,5%. Vì vậy mô hình được
  xếp hạng bằng F1 và AUPRC.
- Recall > Precision ở mọi nhãn: ngưỡng tối ưu F1 cho nhãn hiếm chấp nhận nhiều dương tính giả. Nếu hệ thống cần ít
  báo động nhầm, có thể nâng ngưỡng (precision/recall từng nhãn: hình 15).
- Misleading AUPRC 0,115 chỉ gấp 3,3 lần tỉ lệ dương (3,5%); đây là nhãn khó nhất, xem mục 9.

![Precision/Recall](nv1/figures/15_precision_recall.png)

### 8.2 Đánh giá chéo miền (cross-domain)

**Theo nguồn báo – leave-one-source-out (LOSO):** bỏ hẳn một báo khỏi train rồi chấm trên bài validation của báo
đó (mô hình TF-IDF tiêu đề + nội dung + BR, 21 báo đủ dữ liệu). AUPRC giảm **trung bình 0,007**; 15/21 báo giảm
< 0,01 hoặc tăng; giảm nhiều nhất nhandan.vn 0,033 và eva.vn 0,032. Mô hình chỉ biết tên báo đạt 0,258, xa mức
0,499 của stacking. → Mô hình học chủ yếu **tín hiệu chuyển giao được giữa các báo**.

**Theo chuyên mục – leave-one-category-out (LOCO, Bảng G3):** `category_normalized` chỉ có ở **41%** bài (10 chuyên
mục), nên đánh giá trên phần có nhãn chuyên mục.

| Chuyên mục | Bài train bị bỏ | Bài val | AUPRC trong phân phối | AUPRC bỏ chuyên mục | Δ |
|---|---:|---:|---:|---:|---:|
| Thế giới | 1.584 | 340 | 0,430 | 0,307 | **−0,123** |
| Giải trí | 1.365 | 275 | 0,438 | 0,384 | −0,054 |
| Kinh tế | 2.135 | 467 | 0,251 | 0,199 | −0,052 |
| Giáo dục | 1.241 | 264 | 0,281 | 0,252 | −0,029 |
| Thời sự | 1.784 | 390 | 0,274 | 0,248 | −0,026 |
| Sức khỏe | 1.412 | 305 | 0,330 | 0,315 | −0,015 |
| Công nghệ | 887 | 184 | 0,268 | 0,254 | −0,015 |
| Pháp luật | 1.257 | 269 | 0,298 | 0,291 | −0,006 |
| Đời sống | 1.710 | 400 | 0,313 | 0,310 | −0,003 |
| Thể thao | 1.660 | 327 | 0,245 | 0,251 | +0,006 |

Chuyển giao theo chuyên mục **khó hơn** theo nguồn (giảm trung bình 0,032 so với 0,007): clickbait ở "Thế giới",
"Giải trí", "Kinh tế" có từ vựng riêng (tên quốc gia, người nổi tiếng, giá cả) mà chuyên mục khác không dạy được.
Khi triển khai sang chuyên mục mới, cần thêm dữ liệu gán nhãn của chuyên mục đó.

**Theo nguồn – hiệu năng của stacking:** Macro-F1 từ 0,549 (afamily.vn) đến 0,000 (baochinhphu.vn, chỉ 0,6% nhãn
dương). Tương quan Spearman giữa F1 của báo và tỉ lệ nhãn dương của báo là **0,92**: báo "khó" chủ yếu vì gần như
không có clickbait để bắt, không phải mô hình kém ở văn phong của báo đó.

![LOSO](nv1/figures/11_leave_one_source_out.png) ![LOCO](nv1/figures/13_leave_one_category_out.png)

### 8.3 Phân tích lỗi

**(a) Nhầm lẫn giữa nhãn** (hình 9): với bài gold là Exaggeration, mô hình dự đoán thêm Curiosity ở 53% số bài; gold
Misleading → dự đoán Curiosity 44%, Exaggeration 40%. Lỗi chủ yếu là **gán thừa nhãn hay đi kèm**, đúng với cấu trúc
đồng xuất hiện của dữ liệu (mục 2).

**(b) Lỗi theo pipeline gán nhãn gold (Bảng G6).** Pipeline không phải đặc trưng của mô hình; chỉ dùng để đọc lỗi.

| Pipeline | Bài val | Tỉ lệ dương gold | Tỉ lệ dương dự đoán | FP | FN | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| `multimodal-fast-v1-single-pass` | 3.193 | 0,153 | 0,225 | 1.957 | 810 | 0,521 |
| `multimodal-v4.1-reference-consensus` | 2.832 | 0,026 | 0,039 | 357 | 185 | 0,346 |
| `codex_direct_one_pass_source_verified_v1` | 1.708 | 0,040 | 0,027 | 98 | 205 | 0,317 |

Pipeline gán nhanh chỉ chiếm 40% bài validation nhưng chứa **80%** dương tính giả (1.957/2.438), nơi tỉ lệ nhãn dương cao gấp **6 lần** pipeline đồng thuận. Một mô hình
học trên dữ liệu trộn hai "chuẩn" gán nhãn sẽ dự đoán ở mức trung gian: **thừa** so với pipeline chặt và vẫn
**thiếu** so với pipeline lỏng. Đây là giới hạn của **dữ liệu**, không sửa được bằng mô hình (mục 9).

**(c) Lỗi "tự tin nhất" là nhãn đáng ngờ.** Đọc 5 dương tính giả và 5 âm tính giả có xác suất cực đoan nhất mỗi nhãn
(tiêu đề không đưa lên Git):
- Dương tính giả xác suất > 0,98: phần lớn **mang đúng chiến thuật** theo định nghĩa (tiêu đề "lộ sự thật khiến khán
  giả bất ngờ", "con giáp… giàu vượt bậc", tiêu đề câu hỏi trực tiếp kết thúc bằng `?`) nhưng gold = 0 → **nhãn thiếu**.
- Âm tính giả xác suất rất thấp: phần lớn là **tin hành chính/thời sự trung tính** (chỉ đạo của Chính phủ, thông báo
  lịch tiêm, tin chiến sự) nhưng gold = 1 → **nhãn thừa**.
- Nhóm lỗi thật của mô hình: bài **tử vi, sức khoẻ dạng liệt kê** bị gán Misleading (học chủ đề, đúng cảnh báo của
  Fightin' Words); tiêu đề câu hỏi **thông tin** ("là loài gì? có nguy hiểm không?") bị gán Question, trong khi định
  nghĩa nhãn chỉ tính câu hỏi **câu khách**.

**(d) Ràng buộc Detection–Type.** Suy Detection từ Type (có ≥ 1 Type ⇒ clickbait): F1 **0,695**. Tỉ lệ vi phạm logic
của stacking: dự đoán có Type trên bài gold non-clickbait **13,4%**; không dự đoán Type nào trên bài gold clickbait
**27,9%**. Khi ghép với mô hình Detection của Nhánh 1, nên báo `detection_type_conflict` theo contract thay vì sửa
điểm; đây là mốc để NV3 (mô hình joint) chứng minh cải thiện.

![Nhầm lẫn nhãn](nv1/figures/9_nham_lan_nhan.png)

### 8.4 Khả năng giải thích: SHAP và hệ số

**SHAP** cho CatBoost 33 đặc trưng thủ công (`get_feature_importance(type="ShapValues")`: TreeSHAP **chính xác**,
không xấp xỉ), trên 7.893 bài validation. Chiều tác động = dấu của tương quan Spearman giữa giá trị đặc trưng và SHAP.

**Bảng G4. 5 đặc trưng quan trọng nhất mỗi nhãn (mean |SHAP|, log-odds)**

| Nhãn | Đặc trưng (↑ tăng xác suất, ↓ giảm) |
|---|---|
| Curiosity | từ điển tò mò 0,47 ↑; tỉ lệ dài tiêu đề/sapo 0,41 ↑; tiêu đề nằm trong sapo 0,41 ↓; số dấu `?` trong nội dung 0,23 ↑; tỉ lệ chữ hoa 0,18 ↓ |
| Exaggeration | tỉ lệ dài tiêu đề/sapo 0,40 ↑; tiêu đề nằm trong sapo 0,35 ↓; dấu ngoặc kép 0,23 ↑; tỉ lệ chữ hoa 0,20 ↓; tiêu đề nằm trong bài 0,19 ↓ |
| Emotional | mật độ từ cảm xúc trong nội dung 0,46 ↑; tỉ lệ dài tiêu đề/sapo 0,34 ↑; tiêu đề nằm trong sapo 0,34 ↓; tỉ lệ chữ hoa 0,33 ↓; từ điển cảm xúc 0,26 ↑ |
| Question | **dấu `?` trong tiêu đề 1,93 ↑**; từ điển hỏi 0,70 ↑; kết thúc bằng `?` 0,29 ↑; `?` trong nội dung 0,27 ↑; tiêu đề nằm trong sapo 0,22 ↓ |
| Misleading | tiêu đề nằm trong sapo 0,20 ↓; độ dài nội dung 0,15 ↑; tỉ lệ dài tiêu đề/sapo 0,14 ↑; tỉ lệ chữ hoa 0,13 ↓; độ dài từ 0,12 ↓ |

Diễn giải:
1. **Quan hệ tiêu đề–sapo là tín hiệu chung của clickbait**: tiêu đề dài hơn sapo và **không lặp lại** nội dung sapo
   → tiêu đề "giấu" thông tin để câu click. Đặc trưng này do tôi thiết kế cho Misleading, nhưng hoá ra có ích cho cả
   Curiosity, Exaggeration, Emotional.
2. **Từ điển chiến thuật** (viết từ định nghĩa nhãn): từ tò mò đứng đầu Curiosity, từ hỏi đứng thứ hai ở Question,
   từ cảm xúc (mật độ trong bài và trong tiêu đề) nằm trong top 5 của Emotional. Riêng từ điển cường điệu không vào
   top 5 của Exaggeration; nhãn này dựa nhiều hơn vào quan hệ tiêu đề–sapo và dấu ngoặc kép.
3. **Tỉ lệ chữ hoa ↓**: báo chính thống viết hoa tên riêng/cơ quan nhiều hơn; báo giải trí ít hơn.
4. Misleading: mọi đặc trưng đều yếu (mạnh nhất 0,204) → không có dấu hiệu bề mặt; cần mô hình đọc hiểu (NV2/NV3).
5. **Kiểm chứng chéo**: thứ hạng SHAP khớp kiểm định Mann-Whitney **độc lập** (mục 3.2: `?` +0,86, tiêu đề/sapo
   ±0,44–0,52) → giải thích không phải "ảo ảnh" của mô hình.

**Bảng G5** ([`nv1/gd6_tables.md`](nv1/gd6_tables.md)) giải thích từng bài: ví dụ bài Question tự tin nhất có `?` đóng
góp +3,06 log-odds, chiếm phần lớn quyết định.

![SHAP](nv1/figures/14_shap.png)

### 8.5 So sánh với NV2: ML cổ điển hay Transformer?

Câu hỏi của đề tài: *mô hình NLP phức tạp có thật sự hơn baseline truyền thống không?* NV2 (Trần Ngọc Nam) làm
Transformer cho cùng bài toán. Script [`scripts/type_nv1_compare_nv2.py`](../../scripts/type_nv1_compare_nv2.py)
đọc kết quả NV2 **trực tiếp từ nhánh Git của NV2** (`feat/Type_Classification/Ngoc_Nam`, commit `27b9124`, ngày
04/12/2026, bản mới nhất khi viết báo cáo), rồi kiểm tra tự động trước khi so:

- cùng file nhãn: SHA-256 của `data_v2.csv` hai bên trùng nhau (`7c29b4fe…`);
- cùng split: 36.834 / 7.893 / 7.893 bài;
- cùng 7.893 bài validation: số bài dương từng nhãn khớp (1.057 / 828 / 622 / 397 / 274);
- cùng định nghĩa AP (diện tích dưới đường Precision–Recall dạng bậc thang, như sklearn).

**So sánh công bằng nhất: Macro AP trên cùng validation** (không phụ thuộc ngưỡng). Bảng đầy đủ 12 mô hình:
[`nv1/compare_nv2.md`](nv1/compare_nv2.md).

| Mô hình | Nhóm | Macro AP | Curiosity | Exaggeration | Emotional | Question | Misleading |
|---|---|---:|---:|---:|---:|---:|---:|
| T2.4 PhoBERT + Focal loss | NV2 | **0,516** | 0,659 | 0,542 | 0,591 | 0,662 | 0,125 |
| T2.2 PhoBERT fine-tune (TB 3 seed) | NV2 | 0,510 ± 0,002 | 0,648 | 0,539 | 0,581 | 0,662 | 0,122 |
| T2.1 PhoBERT đóng băng, chỉ tiêu đề | NV2 | 0,482 | 0,615 | 0,517 | 0,563 | 0,610 | 0,103 |
| **T1.5 Stacking** | **NV1** | **0,457** | 0,563 | 0,488 | 0,538 | 0,582 | 0,115 |
| T1.1 TF-IDF + BR | NV1 | 0,437 | 0,546 | 0,454 | 0,505 | 0,579 | 0,099 |
| T2.1 PhoBERT đóng băng, tiêu đề + nội dung | NV2 | 0,363 | 0,510 | 0,445 | 0,487 | 0,268 | 0,105 |

**Macro-F1 sau khi chọn ngưỡng** (không ghép cặp được, chỉ để tham khảo):

| Mô hình | Ngưỡng chọn trên | Chấm trên | Macro-F1 | Micro-F1 | Hamming |
|---|---|---|---:|---:|---:|
| NV1 Stacking | OOF của train | validation | 0,499 | 0,519 | 0,092 |
| NV2 PhoBERT fine-tune (TB 3 seed) | validation | test | 0,527 | 0,546 | 0,085 |

Hai dòng chấm trên **hai tập khác nhau** (cùng cách chia, cùng phân phối), nên chênh ~0,03 chỉ là ước lượng. Không
chạy được bootstrap ghép cặp vì NV2 không commit xác suất từng bài.

![NV1 và NV2](nv1/figures/16_nv1_vs_nv2.png)

Nhận xét:
1. **Transformer fine-tune tốt hơn rõ**: +0,053 Macro AP so với stacking, hơn ở Curiosity (+0,084), Question
   (+0,080), Exaggeration (+0,052), Emotional (+0,043). Đọc hiểu ngữ cảnh câu giúp nhận ra chiến thuật tốt hơn đếm
   từ và dấu câu.
2. **Misleading gần như không khác** (0,122 so với 0,115, chênh +0,007), dù Transformer đọc cả tiêu đề lẫn 256 token
   nội dung. Kết quả độc lập này **khớp kết luận mục 9–10 của NV1**: Misleading bị giới hạn bởi **nhãn** (Confident
   Learning nghi 19% nhãn, learning curve đứng yên), không phải bởi mô hình yếu.
3. **Không phải Transformer nào cũng hơn**: PhoBERT **đóng băng** đọc cả nội dung chỉ đạt 0,363, **thấp hơn** mọi
   mô hình NV1 trừ mốc tối thiểu. Lợi ích đến từ **fine-tune**, không từ bản thân mô hình lớn.
4. **Cái giá của +0,053**: mỗi lượt fine-tune PhoBERT mất ~34 phút huấn luyện trên GPU, dùng 3,8 GB VRAM (số NV2 ghi trong `metrics.json`); NV1 chạy hoàn toàn
   trên CPU laptop, giải thích được bằng SHAP và hệ số, và cho biết **vì sao** mô hình quyết định.
5. **Hai hướng bổ sung cho nhau**: NV1 cung cấp mốc có kiểm định và phân tích dữ liệu (chất lượng nhãn, thiên lệch
   pipeline, chéo miền); NV2 cung cấp mô hình mạnh hơn để triển khai. Hướng đáng thử tiếp: đưa xác suất PhoBERT
   làm một mô hình nền trong stacking của NV1 (cần NV2 xuất xác suất OOF).

Số trên cùng tập test (sau khi NV1 chấm test) ở mục 8.6: khoảng cách giữ nguyên ở Macro AP (+0,056), còn
Misleading trên test thì NV2 hơn rõ hơn (0,160 so với 0,107).

### 8.6 Kết quả trên tập test (chấm một lần)

Sau khi chốt mô hình, ngưỡng và mọi phân tích trên train và validation (commit `00fed0e`, 05/12/2026), tôi chấm
**một lần** 7.893 bài test bằng [`scripts/type_nv1_test.py`](../../scripts/type_nv1_test.py): nạp checkpoint đã lưu
của 14 cấu hình (học trên train), giữ nguyên ngưỡng chọn trên OOF, không huấn luyện lại, không chọn lại gì. Script
kiểm SHA-256 của `splits/test.csv` theo manifest trước khi đọc. Test vẫn là **nhãn AI** (chưa có gold), nên đây là
phép đo khả năng tổng quát hoá trên bài chưa thấy, chưa phải điểm trên nhãn người. Bảng đủ 14 mô hình:
[`nv1/test_tables.md`](nv1/test_tables.md); số gốc: [`nv1/test.json`](nv1/test.json).

**Bảng T1. Macro-F1 validation và test** (CI 95% bootstrap theo nhóm, 1.000 lần)

| Mô hình | Validation | Test [95% CI] | Micro-F1 test | Hamming test | Exact match test | Macro AUPRC test |
|---|---:|---:|---:|---:|---:|---:|
| **Stacking (T1.5)** | 0,499 | **0,499** [0,484; 0,513] | 0,523 | 0,091 | 0,698 | 0,467 |
| Stacking chỉ logit cùng nhãn | 0,492 | 0,499 [0,485; 0,513] | 0,522 | 0,093 | 0,693 | 0,469 |
| Embedding + thủ công, CatBoost | 0,476 | 0,484 [0,470; 0,497] | 0,494 | 0,109 | 0,654 | 0,457 |
| Ghép tất cả + LR (plan) | 0,457 | 0,478 [0,463; 0,491] | 0,498 | 0,095 | 0,670 | 0,440 |
| TF-IDF tiêu đề + nội dung, BR | 0,479 | 0,476 [0,461; 0,490] | 0,507 | 0,093 | 0,681 | 0,439 |
| TF-IDF tiêu đề, BR (baseline) | 0,455 | 0,456 [0,443; 0,470] | 0,486 | 0,102 | 0,659 | 0,415 |
| Mốc: chỉ biết tên báo | 0,258 | 0,258 [0,248; 0,268] | 0,275 | 0,302 | 0,450 | 0,163 |
| Mốc: đoán theo tỉ lệ | 0,147 | 0,147 [0,142; 0,153] | 0,149 | 0,919 | 0,000 | 0,081 |

**Bảng T2. Stacking từng nhãn trên test**

| Nhãn | Ngưỡng | Bài dương | Precision | Recall | F1 test | F1 val | Accuracy | Đoán toàn 0 | AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Curiosity | 0,71 | 1.057 | 0,495 | 0,665 | 0,568 | 0,565 | 86,4% | 86,6% | 0,573 |
| Exaggeration | 0,75 | 828 | 0,457 | 0,568 | 0,506 | 0,508 | 88,4% | 89,5% | 0,482 |
| Emotional | 0,79 | 622 | 0,453 | 0,592 | 0,513 | 0,517 | 91,1% | 92,1% | 0,548 |
| Question | 0,83 | 397 | 0,615 | 0,907 | **0,733** | 0,697 | 96,7% | 95,0% | 0,623 |
| Misleading | 0,74 | 274 | 0,133 | 0,248 | **0,173** | 0,208 | 91,8% | 96,5% | 0,107 |

**Bảng T3. Kiểm định ghép cặp trên test** (bootstrap theo nhóm, 2.000 lần; cột cuối là chênh trên validation ở Bảng 4)

| So sánh (A − B) | ΔMacro-F1 test | 95% CI | p | Δ validation |
|---|---:|---|---:|---:|
| Stacking − baseline TF-IDF tiêu đề | **+0,042** | [+0,032; +0,054] | < 0,001 | +0,044 |
| Thêm nội dung vào TF-IDF | +0,019 | [+0,011; +0,027] | < 0,001 | +0,024 |
| Stacking − ghép tất cả (plan) | **+0,021** | [+0,012; +0,031] | < 0,001 | +0,042 |
| Ghép tất cả − TF-IDF tiêu đề + nội dung | +0,002 | [−0,011; +0,014] | 0,370 | −0,022 |
| Stacking nhìn mọi nhãn − chỉ cùng nhãn | 0,000 | [−0,006; +0,005] | 0,553 | +0,007 |
| Classifier Chains − Binary Relevance | −0,008 | [−0,016; 0,000] | 0,981 | −0,006 |

**Bảng T4. So với NV2 trên cùng 7.893 bài test** (NV1 chọn ngưỡng trên OOF của train, NV2 chọn trên validation;
Macro AP không phụ thuộc ngưỡng nên so công bằng)

| Mô hình | Macro-F1 | Micro-F1 | Hamming | Exact match | Macro AP | AP Curiosity | AP Exagg. | AP Emotional | AP Question | AP Misleading |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NV1 Stacking** | 0,499 | 0,523 | 0,091 | 0,698 | 0,467 | 0,573 | 0,482 | 0,548 | 0,623 | 0,107 |
| NV2 PhoBERT fine-tune (TB 3 seed) | 0,527 | 0,546 | 0,085 | 0,706 | 0,522 | 0,637 | 0,529 | 0,595 | 0,691 | 0,160 |
| NV2 PhoBERT + Focal loss | 0,530 | 0,559 | 0,081 | 0,710 | 0,531 | 0,638 | 0,543 | 0,606 | 0,693 | 0,173 |

![Validation và test](nv1/figures/17_test_vs_val.png)

Nhận xét:
1. **Không quá khớp validation.** Stacking đạt 0,499 trên cả hai tập; 14 mô hình lệch val–test từ −0,007 đến
   +0,020, thứ hạng gần như giữ nguyên và stacking vẫn đứng đầu (ngang bản chỉ logit cùng nhãn). Giao thức chọn mọi
   thứ trên OOF của train (mục 3.1) cho điểm validation không lạc quan.
2. **Các kết luận chính lặp lại trên test:** stacking hơn baseline +0,042 (p < 0,001); thêm nội dung giúp +0,019;
   stacking hơn cách ghép của plan +0,021; Classifier Chains không hơn mô hình độc lập từng nhãn.
3. **Hai kết luận không lặp lại, phải nói rõ.** (a) Stacking nhìn logit mọi nhãn hơn bản chỉ cùng nhãn +0,007 trên
   validation nhưng bằng nhau trên test (p = 0,553): lợi ích của quan hệ nhãn qua stacking **không vững**. (b) Cách
   ghép tất cả của plan kém TF-IDF đơn 0,022 trên validation nhưng ngang nhau trên test (p = 0,370). Điều vững là
   stacking hơn cách ghép đó trên cả hai tập.
4. **Question tốt hơn (0,733), Misleading kém hơn (0,173) so với validation.** Misleading dao động mạnh giữa hai tập
   cùng phân phối, khớp kết luận mục 9: nhãn này nhiễu nhất.
5. **Accuracy vẫn gây ảo giác** ở 4/5 nhãn; ràng buộc Detection–Type trên test: F1 0,705, 13,1% bài không clickbait bị
   gán Type, 26,7% bài clickbait không có Type nào (validation: 0,695; 13,4%; 27,9%).
6. **So với NV2 trên cùng test**, PhoBERT fine-tune hơn stacking +0,056 Macro AP và +0,028 Macro-F1, hơn ở cả 5 nhãn.
   Ở Misleading, chênh trên validation chỉ +0,007 AP nhưng trên test là +0,053; cả hai bên vẫn dưới 0,17 AP. Kết luận
   ở mục 8.5 giữ nguyên phần chính (Transformer fine-tune tốt hơn, NV1 rẻ và giải thích được), còn câu "Misleading
   gần như không khác" chỉ đúng trên validation.

---

## 9. Chất lượng nhãn và trần hiệu năng (đóng góp cho cả nhóm)

**Độ tin cậy giữa 2 lượt gán AI độc lập** (13.178 bài train có cả `primary` và `blind_review`; 3.246 bài phải
phân xử):

| Nhãn | Cohen's κ | F1 giữa 2 lượt gán | F1 lượt đầu vs nhãn cuối | F1 mô hình (OOF) vs nhãn cuối |
|---|---:|---:|---:|---:|
| Curiosity | 0,66 | 0,672 | 0,802 | 0,531 |
| Emotional | 0,60 | 0,601 | 0,783 | 0,360 |
| Misleading | 0,46 | 0,474 | 0,593 | 0,071 |
| Exaggeration | 0,46 | 0,466 | 0,530 | 0,129 |
| Question | 0,43 | 0,439 | 0,668 | **0,687** |

- **Trần hiệu năng thấp do chính nhãn**: hai lượt gán AI trên **cùng bài** chỉ đạt F1 0,44–0,67 với nhau.
- **Tự phản biện (trung thực)**: trên tập gán 2 lần này, mô hình **kém một lượt gán AI ở 4/5 nhãn**, chỉ hơn ở
  Question. Nguyên nhân: tập này thuộc pipeline đồng thuận, tỉ lệ dương rất thấp (Exaggeration 0,5–1,2%), trong khi
  mô hình học ngưỡng chung trên dữ liệu trộn với pipeline gán nhanh (tỉ lệ cao gấp 5–19 lần) → dự đoán thừa. Phù hợp
  với Bảng G6. Hướng sửa: ngưỡng theo pipeline (cần biết pipeline lúc dự đoán, điều không có ở thực tế) hoặc tốt hơn,
  **thống nhất chuẩn gán nhãn** trước khi huấn luyện.

**Thiên lệch theo pipeline** (χ², p < 1e-9 mọi nhãn): pipeline nhanh 1 lượt cho Curiosity 25,7%, Exaggeration 23,2%,
Emotional 15,7%; pipeline đồng thuận chỉ 4,8%, 1,2%, 1,2% (**5–19 lần**). Nhưng **15/22 báo chỉ dùng một
pipeline** (Cramér's V nguồn × pipeline = 0,47) → chênh lệch "báo nào nhiều clickbait" **không tách được** khỏi
chênh lệch do cách gán. Không nên kết luận tỉ lệ clickbait theo nguồn từ dữ liệu hiện tại.

**Confident Learning** (Northcutt et al., 2021) trên xác suất OOF của mô hình tốt nhất:

| Nhãn | % train nghi nhãn sai | Odds ratio bất đồng 2 lượt gán (nghi / không nghi) |
|---|---:|---:|
| Curiosity | 8,7% | 12,8 |
| Exaggeration | 9,9% | 7,3 |
| Emotional | 7,1% | 18,9 |
| Question | 3,1% | 415 |
| Misleading | **19,0%** | 10,3 |

Bài bị nghi có tỉ lệ hai lượt gán bất đồng cao gấp **7–415 lần** → phương pháp tìm đúng nhãn mơ hồ/sai, không phải
ngẫu nhiên. Đã xuất **hàng đợi rà soát 17.590 cặp (bài, nhãn)** xếp theo mức nghi ngờ, để nhóm ưu tiên khi làm gold
(lưu ngoài Git vì chứa tiêu đề bài).

![Chất lượng nhãn](nv1/figures/10_chat_luong_nhan.png)

---

## 10. Thêm dữ liệu có giúp không?

**Learning curve trên v2** (cùng validation, mô hình TF-IDF tiêu đề + nội dung + BR):

| Tỉ lệ train | Số bài | Macro AUPRC | Misleading AUPRC |
|---:|---:|---:|---:|
| 10% | 3.686 | 0,361 | 0,071 |
| 25% | 9.222 | 0,400 | 0,087 |
| 50% | 18.423 | 0,416 | 0,091 |
| 75% | 27.632 | 0,430 | 0,100 |
| 100% | 36.834 | 0,437 | 0,099 |

Có giúp nhưng **giảm dần** (50% → 100% chỉ +0,021); Misleading **đứng yên** ~0,10 từ 75% → cần **nhãn tốt hơn và
đặc trưng mức nội dung**, không phải thêm số lượng.

**So với v1** (chỉ để tham khảo: split đã chia lại, 13.022 bài cũ đổi tập, tỉ lệ nhãn khác):

| Chỉ số | v1 | v2 |
|---|---:|---:|
| Train / validation | 19.629 / 4.206 | 36.834 / 7.893 |
| Nhãn/bài | 0,61 | 0,40 |
| Macro-F1 stacking | 0,506 | 0,499 |
| Macro-F1 prior | 0,211 | 0,147 |
| **Khoảng cách với prior** | +0,295 | **+0,352** |
| Macro AUPRC / AUPRC ngẫu nhiên | 0,471 / 0,122 = 3,9× | 0,457 / 0,081 = **5,6×** |
| Độ rộng 95% CI Macro-F1 | 0,035 | **0,028** |
| κ Question (2 lượt gán) | 0,20 | 0,43 |

Macro-F1 tuyệt đối gần như không đổi vì v2 có **ít nhãn dương hơn** (bài toán khó hơn với F1). So với mức ngẫu
nhiên, mô hình v2 **tốt hơn rõ** (5,6× so với 3,9×) và kết luận **chắc chắn hơn** (CI hẹp hơn).

![Learning curve](nv1/figures/12_learning_curve.png)

---

## 11. Khó khăn của bài toán và cách xử lý

Mỗi dòng là một đặc điểm của dữ liệu hoặc của bài toán đa nhãn, không phải sự cố khi làm. Cột "Code" chỉ chỗ cài
cách xử lý; cột cuối là kết quả đo được.

| # | Khó khăn | Vì sao khó | Cách xử lý | Code | Kết quả |
|---|---|---|---|---|---|
| 1 | Nhãn là pseudo-label AI, chưa có gold | Chọn mô hình trên tập dùng để báo điểm làm điểm lạc quan | Mọi lựa chọn (siêu tham số, ngưỡng, kết hợp) trên OOF 5-fold của train; validation chấm 1 lần; test chấm 1 lần sau cùng | `train_type_nv1.py`, `type_nv1_test.py` | OOF và validation chênh ≤ 0,012; stacking validation 0,499 = test 0,499 |
| 2 | Bài trùng, gần trùng | Hai bản gần giống nhau ở hai fold: mô hình "nhớ" bài, OOF cao giả; bootstrap từng bài cho CI hẹp giả | `GroupKFold` theo `leakage_group_id`; bootstrap lấy mẫu cả nhóm | `train_type_nv1.py`, `evaluation.paired_bootstrap` | 0 nhóm vượt split; CI Macro-F1 rộng 0,028 |
| 3 | Nhãn dương hiếm (Misleading 3,5%) | Ngưỡng 0,5 bỏ sót bài dương; Accuracy của "đoán toàn 0" đã 86,6–96,5% | `class_weight="balanced"`; chọn mô hình theo macro AUPRC; ngưỡng từng nhãn chọn trên OOF (lưới 0,02–0,98) | `evaluation.fit_thresholds` | +0,005 đến +0,108 Macro-F1 (Bảng 3); 14/14 mô hình không thua 0,5 |
| 4 | Nhãn đi kèm nhau | P(Curiosity \| Emotional) = 0,45; BR bỏ qua quan hệ này | Classifier Chains, Label Powerset (32 tổ hợp), stacking nhìn logit mọi nhãn; ablation có kiểm định | `multilabel.py` | Chains −0,006 (p = 0,92); stacking mọi nhãn +0,007 (p = 0,006) trên validation, không lặp lại trên test |
| 5 | Đặc trưng khác loại (TF-IDF thưa ~400 nghìn cột, đặc trưng dày ~1.200 cột) | Một LR với một hệ số C: khối thưa chiếm phần lớn trọng số | Late fusion: mỗi khối một mô hình nền, tầng trên là LR trên 25 cột logit OOF | `multilabel.StackingMeta` | +0,042 so với ghép thẳng (p < 0,001); ghép thẳng thua TF-IDF đơn 0,022 |
| 6 | Chiến thuật lẫn chủ đề và nguồn báo | Chỉ biết tên báo đạt 0,258; Fightin' Words cho thấy từ chủ đề (tử vi, sức khoẻ) | Đặc trưng viết từ định nghĩa nhãn; đánh giá bỏ hẳn một báo (LOSO), một chuyên mục (LOCO) | `type_nv1_insights.py`, `type_nv1_gd6.py` | AUPRC giảm trung bình 0,007 (nguồn), 0,032 (chuyên mục) |
| 7 | Nhãn không nhất quán giữa hai pipeline gán nhãn | Tỉ lệ dương lệch gần 6 lần; mô hình học trên dữ liệu trộn | κ hai lượt gán; Confident Learning trên OOF; đọc lỗi theo pipeline | `analysis.py`, `type_nv1_insights.py` | Bài bị nghi bất đồng gấp 7–415 lần; 80% FP ở pipeline nhanh; 17.590 cặp cần rà soát |
| 8 | Misleading cần đối chiếu nội dung | Hình thức tiêu đề không có dấu hiệu rõ (SHAP mạnh nhất 0,20) | Đặc trưng quan hệ tiêu đề–sapo–thân bài, cosine ngữ nghĩa, TF-IDF nội dung | `features.py` | Nội dung giúp Misleading nhiều nhất (+0,034\*); F1 vẫn chỉ 0,208 (mục 14) |
| 9 | Chuyên mục chuẩn hoá chỉ có ở 41% bài | Đánh giá chéo chuyên mục thiếu phủ | Đánh giá trên phần có nhãn chuyên mục, nêu rõ giới hạn | `type_nv1_gd6.py` | Bảng G3 |

---

## 12. Thành quả và đóng góp cá nhân

| Thành phần | File | Nội dung |
|---|---|---|
| Đặc trưng | `src/type_classification/features.py`, `lexicons.py` | 33 đặc trưng tiếng Việt, từ điển 5 chiến thuật |
| Mô hình đa nhãn | `src/type_classification/multilabel.py` | BR, ECC, Label Powerset, OvR SVM/CatBoost, StackingMeta (+ ablation `cross_label`) |
| Đánh giá | `src/type_classification/evaluation.py` | Ngưỡng từng nhãn, metric đa nhãn, bootstrap theo nhóm, kiểm định ghép cặp (macro và từng nhãn) |
| Dữ liệu v2 | `scripts/type_nv1_dataset_v2.py` | Dựng snapshot có kiểm tra, manifest SHA-256 |
| Đặc trưng/cache | `scripts/type_nv1_features.py` | Đặc trưng thủ công + embedding e5-small |
| EDA | `scripts/type_nv1_eda.py` → `nv1/eda.json` | Mann-Whitney + FDR, Fisher, Fightin' Words |
| Huấn luyện | `scripts/train_type_nv1.py`, `configs/type_nv1/experiments.yaml` | 14 cấu hình, OOF GroupKFold, artifact theo contract |
| Báo cáo | `scripts/report_type_nv1.py` → `nv1/results_tables.md`, hình 1–9 | Bảng 1–5, kiểm định |
| Phân tích | `scripts/type_nv1_insights.py` → hình 10–12 | κ, thiên lệch pipeline, Confident Learning, LOSO, learning curve |
| GĐ6 | `scripts/type_nv1_gd6.py` → `nv1/gd6_tables.md`, `nv1/gd6.json`, hình 13–15 | P/R/F1, LOCO, SHAP, lỗi theo pipeline |
| So với NV2 | `scripts/type_nv1_compare_nv2.py` → `nv1/compare_nv2.md`, `nv1/compare_nv2.json`, hình 16 | Kiểm tra cùng dữ liệu, so Macro AP và AP từng nhãn |
| Chấm test | `scripts/type_nv1_test.py` → `nv1/test_tables.md`, `nv1/test.json`, hình 17 | Test một lần, kiểm định ghép cặp, so với NV2 trên cùng test |
| Kiểm thử | `tests/research/test_type_nv1.py` | 15 test trong file, 25 test cả bộ (metric, ngưỡng, stacking không rò rỉ, ablation, bảng test) |

Thành quả cho nhóm: mốc baseline đa nhãn có kiểm định cho NV2/NV3; mốc vi phạm logic Detection–Type cho NV3; danh
sách rà soát nhãn 17.590 cặp cho bước gold; phát hiện thiên lệch pipeline gán nhãn.

---

## 13. Tự phản biện và hỏi đáp trước hội đồng

1. **Sao dùng ML cổ điển mà không deep learning?** Vai trò NV1 theo plan là baseline đa nhãn và nghiên cứu đặc
   trưng; cần giải thích được (SHAP, hệ số) và chạy trên CPU. Transformer do NV2 phụ trách. PhoBERT fine-tune của NV2
   hơn stacking +0,053 Macro AP trên validation và +0,056 trên cùng test, còn PhoBERT đóng băng kém NV1 (mục 8.5,
   8.6). Nghĩa là mô hình lớn có ích khi được fine-tune trên GPU; Misleading thì cả hai bên đều dưới 0,17 AP.
2. **Điểm test thế nào, có dùng test để chọn gì không?** Không. Mọi lựa chọn chốt trên train và validation rồi mới
   chấm test đúng một lần: stacking 0,499, bằng validation (mục 8.6). Test hiện vẫn là nhãn AI; khi có gold, chạy
   lại `type_nv1_test.py` với nhãn gold.
3. **Học trên nhãn AI thì kết quả có ý nghĩa gì?** Đo mức mô hình tái tạo được nhãn của quy trình gán nhãn. Vì vậy
   tôi đo luôn **độ tin cậy của chính nhãn** (κ, F1 giữa 2 lượt gán) và chỉ ra chỗ nhãn yếu (mục 9).
4. **Macro-F1 ~0,5 có thấp không?** So với: prior 0,147; chỉ biết nguồn báo 0,258; hai lượt gán AI trên cùng bài chỉ
   đạt F1 0,44–0,67 với nhau. Trần thấp do nhãn. Tự phản biện: trên tập gán 2 lần, mô hình kém một lượt gán AI ở 4/5
   nhãn vì ngưỡng chung không hợp với pipeline có tỉ lệ dương thấp (mục 9).
5. **v2 nhiều dữ liệu gấp đôi sao Macro-F1 không tăng?** Split đã chia lại và v2 có ít nhãn dương hơn (0,40 so với
   0,61 nhãn/bài) nên F1 khó hơn. Đo đúng: khoảng cách với prior tăng 0,295 → 0,352; AUPRC gấp ngẫu nhiên 3,9× →
   5,6×; learning curve trên **cùng** validation v2 tăng đều 0,361 → 0,437 (mục 10).
6. **Sao chọn siêu tham số theo AUPRC?** Không phụ thuộc ngưỡng, ổn định với nhãn hiếm; ngưỡng chọn ở bước riêng.
7. **Chọn ngưỡng trên OOF có quá khớp?** OOF Macro-F1 ≈ validation Macro-F1 (chênh ≤ 0,012) ở mọi mô hình.
8. **Stacking có rò rỉ?** Meta-model học trên xác suất OOF của mô hình nền; OOF của meta cũng theo cùng fold;
   validation không tham gia. Unit test kiểm tra đặc trưng chỉ fit trên đúng các dòng được giao và stacking bản
   cùng nhãn không nhìn nhãn khác.
9. **Chains không giúp → plan sai?** Plan là gợi ý; kết quả âm có kiểm định cũng là phát hiện. Quan hệ nhãn chỉ giúp
   ít (+0,007) khi học **trên đầu ra mô hình** (stacking) trên validation, và mức này không lặp lại trên test (mục
   8.6). Mô hình cổ điển chưa khai thác được quan hệ nhãn; đây là mốc cho NV3 (GNN/label attention).
10. **Mô hình có học nguồn báo/chuyên mục?** Chỉ biết nguồn đạt 0,258; LOSO giảm trung bình 0,007. Theo chuyên mục
    giảm nhiều hơn (0,032; "Thế giới" 0,123) → đây là **hạn chế thật** khi triển khai sang chuyên mục mới.
11. **SHAP có tin được?** TreeSHAP là chính xác cho mô hình cây (không lấy mẫu); giải thích **mô hình**, không phải
    nhân quả; khớp với kiểm định Mann-Whitney độc lập.
12. **Accuracy cao (86–96%) sao không báo là chính?** Nhãn hiếm: đoán "không" cho mọi bài cũng đạt 86,6–96,5%.
    F1/AUPRC mới phản ánh khả năng tìm bài dương.
13. **Tại sao Misleading kém?** Tỉ lệ dương thấp nhất (3,5%), κ trung bình, Confident Learning nghi 19% nhãn, không
    có dấu hiệu bề mặt (SHAP mạnh nhất 0,20), learning curve đứng yên; định nghĩa cần đối chiếu nội dung dài.
14. **Lỗi mô hình hay lỗi nhãn?** Cả hai, tách được: nhiều lỗi tự tin nhất là nhãn thiếu/thừa (mục 8.3c); lỗi thật
    của mô hình là học chủ đề (tử vi, sức khoẻ) và nhầm câu hỏi thông tin với câu hỏi câu khách.
15. **Đóng góp riêng của bạn?** Bảng mục 12: toàn bộ pipeline NV1, GĐ6 của NV1, phân tích chất lượng nhãn, script
    dựng dữ liệu v2; mọi commit trên nhánh `feat/Type_Classification/Nguyen_Minh_Tuan`.
16. **EDA GĐ4 đề xuất chọn ngưỡng trên validation, sao bạn làm khác?** Chọn ngưỡng và báo điểm trên cùng một tập
    cho điểm lạc quan. Muốn tránh thì phải chấm trên test, mà test cần giữ cho gold. Chọn ngưỡng trên OOF của train
    giữ được cả validation lẫn test; chênh OOF–validation ≤ 0,012 cho thấy cách này không làm mất độ chính xác (mục 3.1).
17. **Sao dữ liệu 52.620 bài mà file gốc có 55.562?** 2.942 bài không đạt bộ lọc `merge_ready` của EDA GĐ4 (nhãn bị
    che, gán chưa xong, thiếu metadata/ảnh; 797 bài có nhãn Unknown). Split của nhóm chỉ chứa bài đạt lọc (mục 2).
18. **So sánh với NV2 có công bằng không?** Macro AP thì công bằng: cùng file nhãn (kiểm SHA-256), cùng định nghĩa
    AP, và nay so được trên cả validation lẫn cùng 7.893 bài test. Macro-F1 trên test cùng tập nhưng mỗi bên chọn
    ngưỡng một cách (NV1 trên OOF, NV2 trên validation); chưa ghép cặp được vì NV2 không commit xác suất từng bài.

---

## 14. Hạn chế và hướng phát triển

- Nhãn là pseudo-label; test đã chấm một lần nhưng vẫn trên nhãn AI. Khi có gold: chạy lại `type_nv1_test.py`
  trên snapshot có nhãn gold; mô hình và ngưỡng giữ nguyên.
- Hai "chuẩn" gán nhãn trộn lẫn là giới hạn lớn nhất. **Đề xuất cho nhóm**: (1) gán lại một **mẫu cầu nối** bằng cả
  hai pipeline (hoặc người) để hiệu chỉnh chênh lệch; (2) dùng hàng đợi Confident Learning để ưu tiên rà soát gold;
  (3) Misleading cần mô hình đọc hiểu quan hệ tiêu đề–nội dung (NV2/NV3).
- Chuyển giao sang chuyên mục mới yếu hơn sang nguồn mới → cần dữ liệu theo chuyên mục; `category_normalized` mới
  phủ 41%.
- SHAP chỉ cho mô hình 33 đặc trưng; với stacking, giải thích bằng hệ số meta-model và hệ số TF-IDF.

---

## 15. Tái lập

Ngoài `requirements/research-dev.txt` (đủ cho test/CI), script huấn luyện và báo cáo cần thêm:

```bash
python -m pip install catboost==1.2.10 matplotlib==3.10.8 transformers==4.57.6
X="<thư mục MÔ TẢ/data2thang12nam2026>"
python -X utf8 scripts/type_nv1_dataset_v2.py --source "$X/GĐ3/Labeled_data/data_v2.csv" --splits "$X/gđ5/splits" --out ../data_pr/dataset_v2.0
python -X utf8 scripts/type_nv1_features.py --dataset-root ../data_pr/dataset_v2.0 --out ../data_pr/nv1_cache_v2 --embeddings
python -X utf8 scripts/type_nv1_eda.py --dataset-root ../data_pr/dataset_v2.0 --cache ../data_pr/nv1_cache_v2
python -X utf8 scripts/train_type_nv1.py --config configs/type_nv1/experiments.yaml --dataset-root ../data_pr/dataset_v2.0 --cache ../data_pr/nv1_cache_v2
python -X utf8 scripts/report_type_nv1.py --dataset-root ../data_pr/dataset_v2.0
python -X utf8 scripts/type_nv1_insights.py --dataset-root ../data_pr/dataset_v2.0 --cache ../data_pr/nv1_cache_v2 --queue ../data_pr/nv1_v2_review_queue.csv
python -X utf8 scripts/type_nv1_gd6.py --dataset-root ../data_pr/dataset_v2.0 --cache ../data_pr/nv1_cache_v2
git fetch origin feat/Type_Classification/Ngoc_Nam
python -X utf8 scripts/type_nv1_compare_nv2.py --dataset-root ../data_pr/dataset_v2.0 --nv2-ref origin/feat/Type_Classification/Ngoc_Nam
python -X utf8 scripts/type_nv1_test.py --dataset-root ../data_pr/dataset_v2.0 --cache ../data_pr/nv1_cache_v2   # chấm test, chạy sau cùng
python -m pytest tests/research -q
```

Thời gian trên CPU: đặc trưng + embedding 1 giờ 28 phút; huấn luyện 14 cấu hình 4 giờ 24 phút; báo cáo, phân tích,
GĐ6 khoảng 40 phút; chấm test 2 phút 30 giây. Để chạy được trên CPU: embedding tính một lần rồi cache, 5 nhãn (hoặc 5 chuỗi) fit song song bằng
joblib, lưới C giữ 2–3 giá trị. Để không trộn kết quả của hai phiên bản dữ liệu: `run_id` chứa `v2-0`,
`metrics.json` ghi `dataset_version`, script báo cáo chỉ đọc run đúng phiên bản. Artifact mỗi run theo `docs/research/RESEARCH_CONTRACTS.md` (ngoài Git):
`experiments/<run_id>/`, `results/<run_id>/{metrics.json, predictions.jsonl, oof_probs.npy, val_probs.npy}`,
`checkpoints/<run_id>/{model.joblib, provenance.json}`; `run_id` có dạng
`type_classification__<model>__v2-0__s20261124__<thời điểm>__<hash>`.

---

## 16. Mã nguồn: file nào làm gì, tham số nào, dùng ra sao

### 16.1 Luồng chạy của code

```mermaid
flowchart TD
  S0["type_nv1_dataset_v2.py<br/>--source data_v2.csv --splits gđ5/splits"] -->|dataset_v2.0/<br/>data.csv, split, manifest| S1
  S1["type_nv1_features.py<br/>--embeddings"] -->|nv1_cache_v2/<br/>33 đặc trưng + 3 embedding| S2
  S1 --> S3
  S2["type_nv1_eda.py"] -->|nv1/eda.json<br/>kiểm định đặc trưng| R
  S3["train_type_nv1.py<br/>--config experiments.yaml"] -->|results/&lt;run_id&gt;/<br/>metrics, xác suất OOF + val| S4
  S4["report_type_nv1.py"] -->|Bảng 1–5, hình 1–9| R
  S3 --> S5["type_nv1_insights.py"] -->|κ, Confident Learning,<br/>LOSO, learning curve, hình 10–12| R
  S3 --> S6["type_nv1_gd6.py"] -->|P/R/F1, LOCO, SHAP,<br/>lỗi, hình 13–15| R
  S3 --> S7["type_nv1_compare_nv2.py"] -->|so với NV2, hình 16| R
  S3 --> S8["type_nv1_test.py<br/>chạy sau cùng"] -->|test một lần, hình 17| R
  R[NV1_REPORT.md]
```

Code dùng chung nằm trong `src/type_classification/`; các script trong `scripts/` chỉ đọc dữ liệu, gọi code dùng
chung và ghi kết quả. Chỉ `type_nv1_test.py` đọc split test, và chỉ dùng checkpoint, ngưỡng đã chốt.

### 16.2 Từng file làm gì

| File | Làm gì | Nhận vào | Ghi ra |
|---|---|---|---|
| `src/type_classification/features.py` | Tính 33 đặc trưng thủ công cho mỗi bài (không học từ dữ liệu, không nhìn nhãn) | tiêu đề, sapo, nội dung | ma trận 33 cột |
| `src/type_classification/lexicons.py` | Từ điển tiếng Việt cho 5 chiến thuật, viết từ định nghĩa nhãn | không | danh sách từ/cụm từ |
| `src/type_classification/multilabel.py` | Khối đặc trưng (TF-IDF, thủ công, embedding) và 6 bộ phân loại: BR, ECC, Label Powerset, OvR SVM, OvR CatBoost, StackingMeta | ma trận đặc trưng, nhãn 5 cột | xác suất 5 nhãn |
| `src/type_classification/evaluation.py` | Chọn ngưỡng, tính chỉ số đa nhãn, AUPRC, bootstrap theo nhóm, bootstrap ghép cặp | xác suất, nhãn, nhóm leakage | dict chỉ số |
| `scripts/type_nv1_dataset_v2.py` | Ghép `data_v2.csv` với split của nhóm thành snapshot, kiểm tra nhãn chỉ là 0/1, logic Detection–Type, nhóm leakage không vượt split | `--source`, `--splits`, `--out` | `dataset_v2.0/` + `manifest.json` (SHA-256) |
| `scripts/type_nv1_features.py` | Tính trước đặc trưng thủ công và embedding e5 cho mọi bài, lưu cache | `--dataset-root`, `--out`, `--embeddings`, `--threads` (mặc định 12) | `nv1_cache_v2/*.npy`, `meta.json` |
| `scripts/type_nv1_eda.py` | Kiểm định đặc trưng trên train: Mann-Whitney + FDR, Fisher cho từ điển, Fightin' Words | `--dataset-root`, `--cache` | `nv1/eda.json`, hình 3–4 |
| `scripts/train_type_nv1.py` | Chạy 14 cấu hình: lưới siêu tham số × 5 fold → chọn theo AUPRC OOF → chọn ngưỡng trên OOF → refit → chấm validation 1 lần | `--config`, `--dataset-root`, `--cache`, `--only` (chạy một số cấu hình) | `results/<run_id>/`, `checkpoints/<run_id>/` |
| `scripts/report_type_nv1.py` | Tổng hợp các run cùng phiên bản dữ liệu, kiểm định ghép cặp, vẽ hình | `--dataset-root`, `--baseline` (mặc định TF-IDF tiêu đề) | `nv1/results.json`, `results_tables.md`, hình 1–9 |
| `scripts/type_nv1_insights.py` | Chất lượng nhãn (κ, χ², Confident Learning), LOSO, learning curve | `--dataset-root`, `--cache`, `--queue` | `nv1/insights.json`, hàng đợi rà soát, hình 10–12 |
| `scripts/type_nv1_gd6.py` | GĐ6: P/R/F1/accuracy, LOCO, SHAP, lỗi theo pipeline | `--dataset-root`, `--cache` | `nv1/gd6.json`, `gd6_tables.md`, hình 13–15 |
| `scripts/type_nv1_compare_nv2.py` | Đọc kết quả NV2 từ nhánh Git của NV2, kiểm tra cùng dữ liệu, so sánh | `--dataset-root`, `--nv2-ref` | `nv1/compare_nv2.{json,md}`, hình 16 |
| `scripts/type_nv1_test.py` | Chấm test một lần bằng checkpoint và ngưỡng đã chốt; CI, kiểm định ghép cặp, so với NV2 trên test | `--dataset-root`, `--cache`, `--nv2-ref` | `results/<run_id>/test_*`, `nv1/test.json`, `test_tables.md`, hình 17 |
| `configs/type_nv1/experiments.yaml` | Khai báo 14 cấu hình: khối đặc trưng, bộ phân loại, lưới tham số | không | không |
| `tests/research/test_type_nv1.py` | 15 unit test (cả `tests/research` 25 test): chỉ số, ngưỡng, stacking không rò rỉ, ablation, bảng test | không | không |

**33 đặc trưng thủ công** chia 4 nhóm: (1) **hình thức tiêu đề** (17): số ký tự, số từ, độ dài từ, có/số lượng/bắt
đầu bằng số, dấu `?`, kết thúc bằng `?`, `!`, `…`, kết thúc bằng `…`, ngoặc kép, `:`, `-`, `,`, tỉ lệ chữ hoa, từ viết
hoa toàn bộ; (2) **từ điển** (5): tò mò, cường điệu, cảm xúc, câu hỏi, gọi thẳng hoặc ra lệnh cho người đọc ("bạn", "hãy", "đừng"); (3) **nội dung** (5): độ
dài (log), độ dài sapo, mật độ từ cảm xúc và cường điệu trên 1.000 từ, số dấu `?`; (4) **quan hệ tiêu đề–nội dung**
(6): độ phủ từ tiêu đề trong đầu bài / toàn bài / sapo, số trong tiêu đề không có trong bài (số lượng và tỉ lệ), tỉ lệ
dài tiêu đề/sapo.

### 16.3 Tham số chính và vì sao chọn

| Tham số | Giá trị | Đặt ở | Vì sao |
|---|---|---|---|
| Seed | 20261124 | `experiments.yaml` | Chạy lại ra đúng số |
| Số fold | 5, GroupKFold có xáo trộn theo `leakage_group_id` | `experiments.yaml`, `train_type_nv1.py` | Bài trùng luôn cùng fold → OOF không bị thổi phồng |
| Tiêu chí chọn siêu tham số | Macro AUPRC trên OOF | `experiments.yaml` | Không phụ thuộc ngưỡng, ổn định với nhãn hiếm |
| Lưới ngưỡng | 0,02 → 0,98, bước 0,01; 3 chế độ: 0,5 cố định / 1 ngưỡng chung / từng nhãn | `evaluation.py` | Ngưỡng tối ưu F1 của nhãn hiếm thường xa 0,5 |
| TF-IDF tiêu đề | từ 1–2-gram (`min_df=2`) + ký tự 2–5-gram `char_wb` (`min_df=3`, tối đa 200.000), `sublinear_tf` | `multilabel.py` | Tiếng Việt tách âm tiết; ký tự bắt được dấu câu, viết hoa |
| TF-IDF nội dung | từ 1–2-gram, `min_df=3`, tối đa 200.000, `sublinear_tf` | `multilabel.py` | Giới hạn kích thước, giảm ảnh hưởng từ lặp nhiều |
| Logistic Regression | `solver="liblinear"`, `class_weight="balanced"`, `max_iter=2000`; C theo lưới của từng cấu hình (0,01–4) | `multilabel.py`, `experiments.yaml` | Cân bằng lớp cho nhãn hiếm; C nhỏ = điều chuẩn mạnh |
| Classifier Chains | 5 chuỗi, thứ tự nhãn ngẫu nhiên, lấy trung bình | `experiments.yaml` | Một thứ tự cố định có thể thiên lệch |
| Label Powerset | LR trên 32 tổ hợp nhãn có trong train, C ∈ {1, 4} | `multilabel.py` | Xác suất nhãn = tổng xác suất các tổ hợp chứa nhãn đó |
| OvR SVM | `LinearSVC(class_weight="balanced")` + hiệu chỉnh Platt (`sigmoid`, 3 fold trong); C ∈ {0,02; 0,05; 0,1; 0,2} | `multilabel.py` | SVM không cho xác suất; cần xác suất để chọn ngưỡng và stacking |
| CatBoost | 600–800 vòng, độ sâu 4–6, `learning_rate=0.05`, `auto_class_weights="Balanced"` | `multilabel.py`, `experiments.yaml` | Bắt quan hệ phi tuyến giữa đặc trưng; SHAP chính xác cho cây |
| Embedding | `intfloat/multilingual-e5-small` (revision cố định), tiền tố `query: `, mean pooling; tối đa 64 / 128 / 256 token cho tiêu đề / sapo / nội dung; nội dung lấy 2.000 ký tự đầu | `type_nv1_features.py` | Mô hình nhỏ chạy được trên CPU; tính 1 lần rồi cache |
| Stacking | Mỗi nhãn 1 LR (C = 1) trên **logit** OOF của 5 mô hình nền (TF-IDF tiêu đề + nội dung BR, Classifier Chains, 33 thủ công CatBoost, Semantic LR, Ghép tất cả LR) × 5 nhãn = 25 cột; `cross_label=false` cho bản ablation chỉ 5 cột cùng nhãn | `multilabel.py`, `experiments.yaml` | Logit có thang đo tốt hơn xác suất; xem mọi nhãn để học quan hệ nhãn |
| Bootstrap | CI 95%: 1.000 lần lấy mẫu lại **theo nhóm leakage**; so sánh ghép cặp: 2.000 lần | `evaluation.py` | Bài cùng nhóm không độc lập, phải lấy mẫu cả nhóm |
| Song song | `NV1_JOBS` (mặc định 5) tiến trình fit nhãn/chuỗi | biến môi trường | Rút thời gian trên CPU |
