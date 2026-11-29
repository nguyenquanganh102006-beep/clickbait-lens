# Chạy mô hình Type đã chốt

Gói `Best_Type_PhoBERT_SigLIP.zip` gồm hai checkpoint tạo thành một ensemble, backbone PhoBERT, bộ xử lý từ VnCoreNLP, nhánh ảnh SigLIP, phân bố điểm calibration và ngưỡng cho năm nhãn. Điểm của cấu hình đã khóa là 0,5372 trên validation selection và 0,5464 trên 4.207 bài pseudo-test.

Giải nén gói vào một thư mục ngoài Git. Dùng Python 3.12, Java và môi trường `requirements-type-advanced.txt`. Bổ sung `py_vncorenlp==0.1.4` nếu chưa cài. Lệnh sau nhận tiêu đề, tệp thân bài UTF-8 và ảnh đại diện. Có thể dùng `--device cpu`.

```powershell
python scripts/predict_best_type.py --bundle <thu-muc-da-giai-nen> --title "Tiêu đề bài báo" --content-file <bai-bao.txt> --image <anh.jpg>
```

Đầu ra JSON gồm dự đoán 0/1 và percentile score của từng nhãn. Percentile dùng phân bố calibration của ensemble. Gói đi kèm `SHA256SUMS.txt` và thông tin nguồn trong `ensemble.json`.

Nguồn và giấy phép của các thành phần. [PhoBERT-base-v2 AGPL-3.0](https://huggingface.co/vinai/phobert-base-v2) · [SigLIP Apache 2.0](https://huggingface.co/google/siglip-base-patch16-224) · [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP)
