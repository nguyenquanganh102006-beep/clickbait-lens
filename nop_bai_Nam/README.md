# Bài nộp cá nhân – Nam

Nên đọc theo thứ tự: **`00_Bao_cao_tong.md`** (tóm tắt và kết luận) → ba báo cáo con chi tiết.

Folder này **không chứa dữ liệu** (bài báo, ảnh, nhãn). Chỉ có báo cáo, notebook đã chạy, kết quả, hình và checkpoint.

```
nop_bai_Nam/
├── 00_Bao_cao_tong.md                  Báo cáo tổng: kết quả nổi bật, kết luận cả 3 phần
├── 01_Cao_text_va_tien_xu_ly.md        Báo cáo con: cào văn bản + tiền xử lý
├── 02_Cao_anh_va_tien_xu_ly.md         Báo cáo con: cào ảnh + tiền xử lý
├── 03_Deep_learning_phan_loai_kieu.md  Báo cáo con: Transformer, T2.1–T2.6, A/B/C, phân tích lỗi
├── notebooks/
│   ├── 1_clean_text.ipynb              Làm sạch văn bản (đã chạy, có output)
│   ├── 2_clean_image.ipynb             Làm sạch ảnh (đã chạy, có output)
│   └── 3_type_transformer.ipynb        Huấn luyện + thí nghiệm bổ sung (đã chạy trên server)
├── figures/
│   ├── cao_text/   so_do_cao.png (sơ đồ cào) + thống kê bản gộp
│   ├── anh/        phễu ảnh, kích thước, định dạng, độ sáng theo nhãn
│   └── dl/         AP theo nhãn, ngưỡng, prompt, đường cong học, siêu tham số
├── results/
│   ├── 1_cao_text/       test mode 7 báo, báo cáo chất lượng, thống kê, nhật ký làm sạch
│   ├── 2_anh/            báo cáo tải ảnh, nhật ký làm sạch ảnh, ảnh không dùng được
│   └── 3_deep_learning/  12 run chính, 18 run bổ sung, bootstrap, analysis, configs
└── checkpoints/
    └── README.md         Thông tin và cách nạp checkpoint PhoBERT tốt nhất
```

Mã nguồn đầy đủ nằm trong repo của nhóm: `crawler/`, `preprocess/`, `clickbait-lens/src/type_classification/`.
