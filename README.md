# Clickbait Detection NV1 trên dữ liệu v2

Phan Trung Kiên · Kết quả GĐ5

Đánh giá ngoài fold trên 36.834 bài thuộc train v2. Ba fold giữ các bài cùng nhóm trong cùng fold. Nhãn tham chiếu do AI tạo và đang chờ người kiểm duyệt.

| Mô hình | Macro-F1 | F1 Clickbait | Accuracy |
|---|---:|---:|---:|
| tfidf_title_content_handcrafted_lr | 0.7791 | 0.6820 | 0.8219 |
| tfidf_title_content_lr | 0.7670 | 0.6667 | 0.8102 |
| tfidf_title_content_svm | 0.7639 | 0.6613 | 0.8085 |
| tfidf_title_svm | 0.7587 | 0.6551 | 0.8031 |
| tfidf_title_lr | 0.7579 | 0.6582 | 0.7990 |
| lsa_title_content_lr | 0.7551 | 0.6481 | 0.8018 |
| sentence_miniLM_title_content_lr | 0.7505 | 0.6385 | 0.8006 |
| handcrafted_catboost | 0.7342 | 0.6142 | 0.7884 |
| majority | 0.4205 | 0.0000 | 0.7257 |

Bảng CSV kèm theo có thêm precision, recall và ma trận nhầm lẫn. Đánh giá trên validation và test thuộc GĐ6.

## Chạy lại

Lấy data_v2.csv và splits/train.csv bản v2 từ kho dữ liệu nhóm. Đặt notebook trong thư mục chứa hai đường dẫn này hoặc trong một thư mục con trực tiếp. Chọn DATASET_VERSION = "v2" và điền mô hình cần chạy vào RUN_MODELS. Xem yêu cầu thư viện trong từng mục của notebook.
