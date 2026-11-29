# Phát hiện clickbait với học máy truyền thống

Nhiệm vụ 1 huấn luyện mô hình phân loại clickbait trên 19.629 bài trong tập train chính thức của nhóm. Các mô hình dùng tiêu đề và thân bài. So sánh các cấu hình được thực hiện bằng ba fold giữ nguyên nhóm trùng trong train.

## Dữ liệu và cách đánh giá

- Dataset là tệp data.csv của nhóm. Nối theo article_id khớp 19.629/19.629 bài. Nhãn gồm 12.001 bài non-clickbait và 7.628 bài clickbait. Có đủ tiêu đề và thân bài cho toàn bộ bài trong train.
- Tập train gồm 19.409 nhóm chống rò rỉ. Các fold nội bộ giữ nguyên nhóm. Tập validation chính thức có 4.206 bài, test chính thức có 4.207 bài. Lần chạy này sử dụng tập train.
- Toàn bộ nhãn tham chiếu là pseudo-label AI và đang chờ người kiểm duyệt. Kết quả ngoài fold dùng để chọn mô hình và ngưỡng, nên có thể lạc quan. Các điểm này mô tả mức độ khớp với nhãn AI trong train.
- Bộ từ vựng, IDF, phép chiếu LSA và chuẩn hóa được học trong phần fit của mỗi fold. Mỗi head được fit lại trên 19.629 bài sau khi chốt cấu hình. Dấu câu và con số được giữ khi tạo đặc trưng TF-IDF.

## Kết quả ngoài fold trên tập train

| Mô hình | Precision | Recall | F1 clickbait | Macro-F1 | Accuracy | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|
| Luôn đoán lớp đa số | 0,0000 | 0,0000 | 0,0000 | 0,3794 | 0,6114 | 12001 / 0 / 7628 / 0 |
| TF-IDF tiêu đề + Logistic Regression | 0,6825 | 0,7198 | 0,7007 | 0,7509 | 0,7610 | 9446 / 2555 / 2137 / 5491 |
| TF-IDF tiêu đề + Linear SVM | 0,6794 | 0,7230 | 0,7005 | 0,7500 | 0,7597 | 9398 / 2603 / 2113 / 5515 |
| TF-IDF tiêu đề + thân bài + Logistic Regression | 0,7086 | 0,7160 | 0,7123 | 0,7639 | 0,7752 | 9755 / 2246 / 2166 / 5462 |
| TF-IDF tiêu đề + thân bài + Linear SVM | 0,7043 | 0,7170 | 0,7106 | 0,7620 | 0,7730 | 9705 / 2296 / 2159 / 5469 |
| TF-IDF tiêu đề + thân bài + đặc trưng thủ công + Logistic Regression | 0,7241 | 0,7159 | 0,7200 | 0,7718 | 0,7836 | 9920 / 2081 / 2167 / 5461 |
| LSA tiêu đề + thân bài + Logistic Regression | 0,6972 | 0,6931 | 0,6952 | 0,7512 | 0,7638 | 9705 / 2296 / 2341 / 5287 |

Chương trình chọn **TF-IDF tiêu đề + thân bài + đặc trưng thủ công + Logistic Regression** theo Macro-F1 ngoài fold sau khi ưu tiên cấu hình hội tụ. Mô hình đạt Macro-F1 0,7718, F1 clickbait 0,7200 và phát hiện 5461/7628 nhãn clickbait.

- Với Logistic Regression, thêm thân bài thay đổi Macro-F1 từ 0,7509 thành 0,7639. Dự đoán khớp thêm 1178 nhãn và tạo 898 ca lệch nhãn mới.
- Thêm đặc trưng thủ công sau khi đã dùng cả tiêu đề lẫn thân bài thay đổi Macro-F1 từ 0,7639 thành 0,7718. Các đặc trưng gồm độ dài, dấu câu, chữ số, chữ hoa, cụm từ nghi vấn và độ trùng từ giữa tiêu đề với thân bài.

## Ví dụ để thuyết trình

| Bài | Nhãn AI → dự đoán ngoài fold | Cách đọc kết quả |
|---|---|---|
| Nam, nam_0192dbd77b545a24, “Trẻ sơ sinh nên tắm bao nhiêu lần mỗi tuần?” | 0 → 1 | Thân bài trả lời trực tiếp câu hỏi về tần suất tắm. Đây là một trường hợp câu hỏi cung cấp thông tin bị mô hình báo nhầm. |
| Nam, nam_2fc2cfe3db74478c, “Bất ngờ trước ‘quốc gia của những triệu phú’ đông khách du lịch nhất châu Âu” | 1 → 0 | Tiêu đề giữ lại tên quốc gia, thân bài nêu Monaco. Đây là một trường hợp mô hình bỏ sót theo nhãn tham chiếu. |

Ở cấu hình được chọn, số báo nhầm giảm từ 2.246 xuống 2.081 khi thêm đặc trưng thủ công vào mô hình đã dùng thân bài. Số bài clickbait bị bỏ sót tăng từ 2.166 lên 2.167. Mức cải thiện trong phép so sánh này chủ yếu đến từ giảm báo nhầm.

## Phiên bản và mô hình bàn giao

- SHA-256 CSV bài báo là a96fea5354c79eee5b40278c5474c0b2d555c5fc19e64cfca61f6f869b9cc0ea.
- SHA-256 train.csv là 8563105ebef7c13de147c21060703d113e92525daa8169c04571115050a4ece1.
- Môi trường đã chạy gồm Python 3.14.0, NumPy 2.4.6, SciPy 1.18.0 và Pillow 12.2.0.
- Dự đoán theo từng bài, bảng dò tham số và mô hình đã fit nằm trong cùng thư mục kết quả.
