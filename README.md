# Clickbait Lens

Clickbait Lens là dự án phân tích **clickbait trong tin tức tiếng Việt** của Nhóm 3, học phần Nhập môn Khoa học dữ liệu (IT4142), Đại học Bách khoa Hà Nội. Nhóm xây dựng bộ dữ liệu bài báo đa phương thức, thiết kế quy tắc gán nhãn, phân tích dữ liệu và đánh giá chín hướng thực nghiệm. Công cụ gán nhãn hỗ trợ xây dựng dữ liệu. Dashboard minh họa cách tích hợp các mô hình và rà kết quả theo từng bài.

## Bài toán

| Nhánh | Câu hỏi | Đầu ra |
| --- | --- | --- |
| **Detection** | Bài báo có sử dụng thủ pháp thu hút lượt nhấp không? | Clickbait hoặc non-clickbait. |
| **Type** | Bài báo sử dụng những thủ pháp nào? | Năm nhãn có thể đồng xuất hiện: gợi tò mò, phóng đại, khai thác cảm xúc, dùng câu hỏi làm mồi nhấp và trình bày gây hiểu lầm. |
| **Consistency** | Hai thành phần của bài báo có nhất quán với nhau không? | Consistent, Inconsistent hoặc Insufficient Evidence cho từng cặp tiêu đề–nội dung, tiêu đề–ảnh và ảnh–nội dung. |

Đầu vào là tiêu đề, nội dung bài báo và ảnh đại diện, tùy cấu hình. Consistency đối chiếu bằng chứng bên trong bài. Việc kiểm chứng tính xác thực của sự kiện ngoài đời nằm ngoài phạm vi dự án.

## Dữ liệu và quy trình

1. **Thu thập và chuẩn hóa.** Nhóm tổng hợp 81.259 bài từ 23 nguồn báo. Bản sạch gồm 80.012 bài, mỗi bài có một ảnh đại diện.
2. **Gán nhãn và rà soát.** Bộ quy tắc ghi rõ bằng chứng cho từng nhãn và phân biệt thiếu đầu vào với thiếu bằng chứng. Công cụ Gemini API tạo nhãn và lưu căn cứ để rà lại. Nhóm tổng hợp 55.562 bài có bản ghi nhãn và lọc còn 52.620 bài đủ điều kiện thực nghiệm từ 22 nguồn.
3. **Phân tích khám phá.** Trong bộ dữ liệu thực nghiệm, 14.434 bài mang nhãn clickbait (27,43%). Nhóm khảo sát chênh lệch theo nguồn, mối liên hệ với độ dài tiêu đề, sự đồng xuất hiện giữa các kiểu clickbait và tình trạng mất cân bằng lớp.
4. **Chia tập và đánh giá.** Bộ chia chung có 36.834 bài huấn luyện, 7.893 bài xác thực và 7.893 bài kiểm thử. Bài trùng và các bài liên quan được gom theo nhóm để hạn chế rò rỉ. Mô hình và ngưỡng được lựa chọn theo giao thức của từng nhiệm vụ trước khi báo cáo điểm kiểm thử.

Trong mẫu rà thủ công 2.000 bài, nhãn tự động khớp cả chín quyết định ở 1.321/1.992 bài đủ nhãn (66,32%) và khớp 16.062/17.984 quyết định có thể đối chiếu (89,31%). Hai tỷ lệ này đo mức khớp nhãn trên mẫu rà. Điểm mô hình được tính riêng trên tập kiểm thử.

## Kết quả đại diện

Các điểm dưới đây là **Macro-F1 trên 7.893 bài kiểm thử với nhãn tham chiếu do AI hỗ trợ tạo**. Mỗi hàng đại diện một nhiệm vụ và cần được đọc theo phân bố lớp của nhiệm vụ đó.

| Nhiệm vụ | Cấu hình đại diện | Macro-F1 |
| --- | --- | ---: |
| Detection · Học máy truyền thống | TF-IDF, đặc trưng thủ công và hồi quy logistic | 0,7864 |
| Detection · Học sâu văn bản | XLM-R Head+Tail | 0,7982 |
| Detection · Học sâu đa phương thức | Ghép tiêu đề, nội dung và ảnh, ensemble năm seed | 0,7878 |
| Type · Học máy đa nhãn | Stacking | 0,499 |
| Type · Transformer đa nhãn | PhoBERT, ensemble ba seed | 0,534 |
| Type · Kiến trúc cải tiến | PhoBERT, ensemble hai seed giữ riêng Misleading | 0,5261 |
| Consistency · Tiêu đề–nội dung | E5 theo đoạn và MLP | 0,3722 |
| Consistency · Tiêu đề–ảnh | Fusion MLP, chọn lớp có điểm cao nhất | 0,370 |
| Consistency · Ảnh–nội dung | Attention và mẫu âm khó | 0,3627 |

- **Detection.** Nội dung bổ sung tín hiệu cho một số cấu hình. Thêm ảnh vào tiêu đề và nội dung nâng nhẹ Macro-F1 trong đối chứng ghép vector, đồng thời PR-AUC giảm. [Học máy truyền thống](research/detection/classical/) · [Học sâu văn bản](docs/detection/DETECTION_TEXT_DL_REPORT.md) · [Đa phương thức](research/detection/multimodal/)
- **Type.** Question-based dễ nhận diện hơn Misleading, vốn thường cần đối chiếu ngữ cảnh. Dự đoán cả năm nhãn âm khớp 72,57% bài trên tập kiểm thử nhưng có Macro-F1 bằng 0. Vì vậy, nhóm báo cáo F1 theo từng nhãn cùng với các chỉ số tổng hợp. [Stacking trên tập kiểm thử](docs/type_classification/nv1/test_tables.md) · [Thực nghiệm Transformer](research/type-classification/transformer/) · [Đối chứng nâng cao](docs/type_classification/TYPE_V2_OPTIMIZATION_PLAN.md)
- **Consistency.** Lớp Consistent chiếm trên 98% trong cả ba quan hệ. Ở tiêu đề–nội dung, mô hình đạt Accuracy 98,53% nhưng chỉ phát hiện đúng 2/79 bài Inconsistent trên tập kiểm thử. Các kết quả hiện tại có giá trị khảo sát và cần người đọc kiểm tra bằng chứng khi xem dự đoán. [Đánh giá tiêu đề–ảnh](research/consistency/title-image/REPORT_branch3_title_image_phase6_evaluation_v2.md)

## Bắt đầu

Từ thư mục gốc sau khi clone repo:

| Mục tiêu | Điểm bắt đầu |
| --- | --- |
| **Đọc hoặc tái lập thực nghiệm** | Tra cứu bộ chia, cấu hình, lệnh chạy và kết quả theo nhiệm vụ. Cần bộ dữ liệu, ảnh và checkpoint tương ứng do nhóm quản lý ngoài Git. [Quy ước thực nghiệm](docs/research/RESEARCH_CONTRACTS.md) · [Hồ sơ bộ chia và cấu hình](docs/type_classification/TYPE_V2_OPTIMIZATION_PLAN.md) |
| **Gán nhãn bài báo** | Dùng giao diện Streamlit để nạp CSV và thư mục ảnh, chạy một lượt nhỏ và rà bằng chứng. Luồng hàng loạt có checkpoint để tiếp tục sau khi dừng. [Cài và chạy công cụ](docs/labeling/LABELER.md) · [Quy tắc và kiểm tra](docs/labeling/ANNOTATION.md) · [Worker Gemini](docs/labeling/GEMINI_AUTONOMOUS.md) |
| **Chạy dashboard dự đoán** | Dashboard Flask đọc SQLite để hiển thị thống kê, lọc bài, xem dự đoán và ghi chú rà soát. Worker thu thập và suy luận chạy riêng, dùng các bundle và checkpoint đã chuẩn bị. [Hướng dẫn demo](demo/README.md) |

Dashboard sử dụng cấu hình phục vụ tích hợp. Dự đoán trên dashboard và điểm kiểm thử trong bảng thuộc các phép đo khác nhau. Dữ liệu vận hành, toàn văn, ảnh, checkpoint cục bộ và thông tin xác thực được quản lý ngoài repo.

## Cấu trúc repo

| Đường dẫn | Nội dung |
| --- | --- |
| [research/](research/) | Báo cáo, notebook và kết quả theo nhánh. |
| [docs/](docs/README.md) | Tài liệu gán nhãn, giao thức nghiên cứu và hồ sơ thực nghiệm. |
| [src/](src/) · [scripts/](scripts/) · [configs/](configs/) | Mã dùng chung, lệnh chạy và cấu hình mô hình. |
| [config/](config/) · [prompts/](prompts/) | Lược đồ nhãn và prompt gán nhãn đa phương thức. |
| [data/](data/README.md) | Quy ước dữ liệu và các manifest được lưu trong repo. |
| [demo/](demo/README.md) | Dashboard, lưu trữ SQLite và worker thu thập, suy luận. |
