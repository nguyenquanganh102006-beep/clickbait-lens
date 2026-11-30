# Báo cáo sơ bộ – Nhánh 3: Title–Content Consistency (GĐ5–GĐ6)

## Tóm tắt

Chưa có mô hình nào nhận diện được hai lớp hiếm tốt hơn baseline "luôn đoán Consistent": macro-F1 trên test chỉ nằm trong khoảng 0,33–0,39, trong khi baseline là 0,330.

- **Mô hình chỉ đọc tiêu đề đạt macro-F1 cao nhất (0,388)**, ngang hoặc nhỉnh hơn mọi mô hình đọc cả nội dung. Các mô hình đang bắt phong cách tiêu đề, chưa thực sự đối chiếu tiêu đề với nội dung.
- **Tín hiệu rất yếu:** AUC khi gộp hai lớp hiếm thành "có vấn đề" chỉ đạt 0,59–0,69 (ngẫu nhiên = 0,5); AP gấp 1,7–3,8 lần tỷ lệ nền 1,9%.
- **Các lần fine-tune Transformer (XLM-R, mDeBERTa-NLI) đều sụp** về dự đoán toàn Consistent khi chưa chỉnh ngưỡng; sau chỉnh ngưỡng trên validation vẫn không vượt baseline đáng kể.
- **Có dấu hiệu nhãn nhiễu:** trong 3 lỗi được xem lại, 1 mẫu gần như chắc chắn gán sai (xem mục Chất lượng nhãn). Nhãn là pseudo-label do LLM gán, chưa có người xác minh.

## Bài toán và dữ liệu

Bài toán là phân loại cặp (tiêu đề, nội dung) thành `consistent`, `inconsistent` hoặc `insufficient_evidence`; đây là Người 1 của Nhánh 3. Bộ dữ liệu có 28.042 bài, nhãn `consistency_tc` do LLM (gemini-3.1-flash-lite, hai lượt đánh giá mù) gán; toàn bộ bài còn `human_review_status = pending`.

| Lớp | Train | Validation | Test |
| --- | --- | --- | --- |
| consistent | 19.258 | 4.127 | 4.128 |
| inconsistent | 273 | 58 | 58 |
| insufficient_evidence | 98 | 21 | 21 |
| Tổng | 19.629 | 4.206 | 4.207 |

- Lớp Consistent chiếm 98,1% mỗi tập, nên một bộ luôn đoán Consistent đã đạt accuracy 98,1%. Accuracy vì vậy không được dùng làm chỉ số chính.
- Chia tập theo `leakage_group_id` có sẵn; kiểm tra cho thấy không có `article_id` hay nhóm nào xuất hiện ở hai tập khác nhau.
- Đầu vào mô hình chỉ gồm `title` và `content`. Không dùng `source`, `source_level`, `label_provider` hay các cột `annotation_*`. Mỗi bài được chia trung bình 7 chunk (khoảng 110 từ).

## Phương pháp

Nhóm đã chạy 8 cấu hình theo kế hoạch C1.1–C1.5, cộng baseline và một ablation chỉ dùng tiêu đề. Chọn siêu tham số và ngưỡng trên validation; test chỉ chấm một lần.

| Mã | Mô hình | Ý tưởng |
| --- | --- | --- |
| C0 | Majority | Luôn dự đoán Consistent |
| C1.1a | TF-IDF cosine + LR | Một đặc trưng: cosine tiêu đề–nội dung |
| C1.1b / c | 24 đặc trưng + LR / HistGB | Độ phủ token tiêu đề, số trong tiêu đề không có trong nội dung, từ tuyệt đối/"có thể" |
| C1.2 | e5-base embedding + MLP | Vector [t; c; \|t−c\|; t·c] + cosine theo chunk |
| C1.4z | NLI zero-shot + LR / HistGB | 9 đặc trưng entailment/neutral/contradiction từ mDeBERTa-xnli, ghép với đặc trưng cũ |
| C1.4 | mDeBERTa-NLI fine-tune | Đầu + cuối nội dung, 384 token |
| C1.5 | Retrieval top-4 chunk + mDeBERTa-NLI | Chọn 4 chunk gần tiêu đề nhất (e5) rồi fine-tune |
| C1.3 | XLM-R fine-tune (chạy ở lần trước, đã tắt) | Hai biến thể: nội dung cắt đầu; đầu + cuối |
| Ablation | TF-IDF 1–2-gram trên tiêu đề + LR | Không nhìn nội dung |

**Thiết lập đánh giá**

- Loss có trọng số lớp; với cross-encoder chỉ giữ 35% mẫu Consistent trong train (val và test giữ nguyên).
- Ngưỡng: cộng bias vào log-xác suất hai lớp hiếm, tìm trên lưới −6…+6 để tối đa macro-F1 trên validation. Báo cáo cả bản `raw` (argmax) lẫn `tuned`.
- Chỉ số: macro-F1 và F1 từng lớp kèm khoảng tin cậy bootstrap 95%; AUC và AP không phụ thuộc ngưỡng; thêm chỉ số gộp "có vấn đề" (hai lớp hiếm so với Consistent) vì đó có 79 mẫu dương mỗi tập, ổn định hơn từng lớp riêng (58 và 21).

## Kết quả trên test

Mô hình tốt nhất trên test chỉ đạt macro-F1 0,388 (chỉ dùng tiêu đề) so với baseline 0,330, và khoảng tin cậy của hầu hết mô hình chồng lên baseline. Số liệu là bản `tuned`, sắp theo macro-F1.

| Mô hình | macro-F1 | CI 95% | F1 Inconsistent | F1 Insufficient | AUC Inconsistent | AUC Insufficient | AP gộp (nền 0,019) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ablation: chỉ tiêu đề (TF-IDF + LR) | 0,388 | – | – | – | 0,608 | 0,624 | 0,037 |
| C1.4z NLI zero-shot + đặc trưng + LR | 0,369 | 0,346–0,396 | 0,090 | 0,053 | 0,588 | 0,668 | 0,073 |
| C1.2 e5 embedding + MLP | 0,356 | 0,334–0,388 | 0,074 | 0,035 | 0,686 | 0,629 | 0,040 |
| C1.1b đặc trưng chồng lấp + LR | 0,350 | 0,331–0,373 | 0,000 | 0,073 | 0,610 | 0,681 | 0,070 |
| C1.1a cosine + LR | 0,345 | 0,330–0,362 | 0,057 | 0,000 | 0,586 | 0,420 | 0,033 |
| C1.1c đặc trưng chồng lấp + HistGB | 0,344 | 0,330–0,363 | 0,052 | 0,000 | 0,628 | 0,648 | 0,034 |
| C1.4z NLI zero-shot + đặc trưng + HistGB | 0,339 | 0,327–0,353 | 0,045 | 0,000 | 0,642 | 0,683 | 0,049 |
| C1.4 mDeBERTa-NLI fine-tune | 0,337 | 0,328–0,359 | 0,026 | 0,000 | 0,627 | 0,576 | 0,032 |
| C1.5 retrieval top-4 + mDeBERTa-NLI | 0,330 | 0,329–0,331 | 0,000 | 0,000 | 0,643 | 0,600 | 0,032 |
| C0 luôn đoán Consistent | 0,330 | 0,329–0,331 | 0,000 | 0,000 | – | – | – |

- Bản `raw` (argmax, chưa chỉnh ngưỡng) của C1.4, C1.5, C1.1c và C1.4z-HistGB đều ra 0,330: mô hình dự đoán toàn Consistent.
- Chọn mô hình theo validation không đáng tin: C1.5 đứng đầu ở validation (0,356) nhưng ra 0,330 trên test.
- Hai biến thể XLM-R (C1.3, chạy ở lần trước) cũng ra đúng 0,330 trên cả validation và test sau 21 phút huấn luyện mỗi lần.
- Khoảng tin cậy của ablation chỉ tiêu đề chưa được in trong log; cần chạy lại để có.

## Phân tích

Đọc thêm nội dung không giúp ích rõ rệt: mô hình chỉ đọc tiêu đề có AUC gộp 0,634, nằm giữa dải 0,585–0,688 của các mô hình dùng cả nội dung.

- **Ablation chỉ tiêu đề:** macro-F1 0,388 trên test và 0,363 trên validation, cao nhất ở cả hai tập. Nhãn liên hệ với phong cách tiêu đề nhiều hơn là với việc đối chiếu nội dung.
- **Đặc trưng đơn lẻ yếu:** tốt nhất chỉ đạt AUC 0,60–0,65 (độ phủ token tiêu đề trong nội dung, `idf_miss_frac`, độ dài tiêu đề, tốc độ xuất hiện từ "có thể" trong nội dung). Cosine tiêu đề–nội dung gần như vô dụng (AUC 0,45 và 0,50).
- **NLI zero-shot:** entailment càng thấp thì càng dễ Inconsistent (AUC 0,404 tức ~0,60 theo chiều ngược), nhưng Insufficient không tách được (AUC 0,45–0,54). Chi phí trích đặc trưng là 21 phút.
- **Retrieval không phải điểm nghẽn:** 4 chunk gần tiêu đề nhất chứa đoạn mà nhãn AI trích dẫn ở 85,8% mẫu (top-1: 44,4%; top-2: 66,5%; n = 4.133, chủ yếu mẫu Consistent).
- **Cross-domain không đo được:** với mô hình nhanh (đặc trưng + HistGB), F1 hai lớp hiếm bằng 0 ở mọi cấu hình: bỏ từng nguồn (8 nguồn), bỏ từng chuyên mục (5 chuyên mục) và tách theo thời gian. Macro-F1 đứng ở 0,326–0,332; hai ngoại lệ nhandan.vn (0,499) và vnexpress.net (1,000) chỉ do nguồn đó gần như không có mẫu hiếm. Mô hình nền chưa học được lớp hiếm nên chưa có gì để "chuyển" giữa miền.
- **Explainability không có nội dung:** permutation importance của HistGB đều xấp xỉ 0 vì bản raw chỉ đoán Consistent. Hệ số LR nhỏ (|hệ số| tối đa 0,43) và không có đặc trưng nào nổi trội.
- **Lỗi theo nguồn chỉ phản ánh tỷ lệ nhãn hiếm:** mô hình được chọn theo validation gần như dự đoán toàn Consistent, nên tỷ lệ lỗi bằng tỷ lệ nhãn hiếm của nguồn (kenh14.vn 3,0%, eva.vn 2,5%, afamily.vn 2,5% so với tuoitre.vn 1,1%).

## Chất lượng nhãn và phân tích lỗi

Nhãn `consistency_tc` là pseudo-label do LLM gán (hai lượt chấm độc lập), toàn bộ còn ở trạng thái `pending`, chưa có người duyệt. Khi đọc lý do (reason) đi kèm các mẫu hiếm, nhóm thấy nhiều dấu hiệu nhãn chưa ổn định:

- **Inconsistent thực chất là "tiêu đề nói quá so với nội dung dè dặt".** Đây là bài toán gần NLI về độ mạnh của khẳng định (ví dụ tiêu đề nêu chắc chắn, thân bài chỉ "dự kiến" hoặc "có thể"), không phải bài toán lệch chủ đề. Vì vậy overlap từ vựng và cosine gần như không phân biệt được.
- **Có mẫu mâu thuẫn giữa nhãn và lý do.** Ví dụ một mẫu WinMart có lý do ghi "ủng hộ chủ đề chính của tiêu đề" nhưng nhãn lại là insufficient_evidence.
- **Có mẫu khó kiểm chứng.** Ví dụ một tiêu đề nói về Bình Thuận trong khi thân bài nói Lâm Đồng; chưa rõ đây là lệch thông tin thật hay do cách gộp tỉnh sau sáp nhập, người chấm khác nhau có thể gán khác nhau.
- **Ranh giới Insufficient/Consistent mờ:** nhiều lý do có ngôn ngữ trộn Anh–Việt và cách diễn đạt không nhất quán giữa các mẫu cùng nhãn.

Những điểm này khớp với kết quả mô hình: nếu nhãn hiếm có tín hiệu rõ trong văn bản thì ít nhất NLI fine-tune phải nhỉnh hơn ablation chỉ tiêu đề, nhưng thực tế ngược lại. Đây là giả thuyết cần kiểm chứng bằng kiểm tra thủ công, chưa phải kết luận.

**Kiểm tra thủ công (đã chuẩn bị):** notebook sinh `audit_sheet_BLIND.csv` gồm 278 dòng (139 validation + 139 test): toàn bộ mẫu hiếm của mỗi tập cộng 60 mẫu Consistent ngẫu nhiên, ẩn nhãn AI. Đáp án AI nằm riêng ở `audit_key_AI.csv`. Hàm `audit_agreement()` tính độ đồng thuận Cohen kappa giữa người và AI sau khi điền.

## Hạn chế và rủi ro

- **Rất ít mẫu hiếm ở test:** 58 Inconsistent và 21 Insufficient. Một vài mẫu đoán đúng hay sai làm F1 từng lớp nhảy mạnh, nên chênh lệch dưới ~0,03 macro-F1 giữa các mô hình không có ý nghĩa thống kê (các khoảng tin cậy chồng nhau).
- **Nhãn là pseudo-label chưa duyệt:** điểm số đo mức khớp với LLM chứ chưa chắc khớp với sự thật. Chưa thể nói mô hình "yếu" hay nhãn "nhiễu" cho tới khi có đối chiếu người.
- **Chọn mô hình theo validation nhiễu:** validation cũng chỉ có 58 và 21 mẫu hiếm, nên mô hình và bias được chọn có thể chỉ khớp ngẫu nhiên (ví dụ C1.5 đứng đầu validation nhưng bằng baseline trên test).
- **Ablation chỉ tiêu đề chưa có khoảng tin cậy và F1 từng lớp** trong log hiện tại; con số 0,388 cần được xác nhận bằng chạy lại có bootstrap.
- **Cross-domain gần như vô nghĩa** với mô hình hiện tại vì mô hình chưa học được lớp hiếm; số mẫu hiếm theo từng nguồn hoặc chuyên mục cũng rất nhỏ.
- **Fine-tune không ổn định:** XLM-R sụp về một lớp; mDeBERTa phụ thuộc nặng vào bias hậu xử lý. Mỗi lần chạy GPU tốn khá nhiều thời gian trên Kaggle (2×T4).


