# Bài nộp cá nhân – Nam

Nên đọc theo thứ tự: **`00_Bao_cao_tong.md`** (tóm tắt và kết luận) → ba báo cáo con chi tiết.

Folder này **không chứa dữ liệu** (bài báo, ảnh, nhãn). Chỉ có báo cáo, notebook đã chạy, kết quả, hình và checkpoint.

```
research/type-classification/transformer/
├── 00_Bao_cao_tong.md                  Báo cáo tổng: kết quả nổi bật, kết luận cả 3 phần
├── 01_Cao_text_va_tien_xu_ly.md        Báo cáo con: cào văn bản + tiền xử lý
├── 02_Cao_anh_va_tien_xu_ly.md         Báo cáo con: cào ảnh + tiền xử lý
├── 03_Deep_learning_phan_loai_kieu.md  Báo cáo con: Transformer, T2.1–T2.6, A/B/C, phân tích lỗi,
│                                       đánh giá đủ chỉ số, cross-domain, explainability (mục 8)
├── notebooks/
│   ├── 1_clean_text.ipynb              Làm sạch văn bản (đã chạy, có output)
│   ├── 2_clean_image.ipynb             Làm sạch ảnh (đã chạy, có output)
│   ├── notebook89edbe6783.ipynb        Kaggle: huấn luyện T2.1–T2.6 (có output)
│   ├── 3_1_type_transformer.ipynb      Kaggle: thí nghiệm bổ sung A/B/C (có output)
│   └── 3_2_explain_occlusion.ipynb     Kaggle: explainability (occlusion + ablation)
├── figures/
│   ├── cao_text/   so_do_cao.png (sơ đồ cào) + thống kê bản gộp
│   ├── anh/        phễu ảnh, kích thước, định dạng, độ sáng theo nhãn
│   └── dl/         AP theo nhãn, ngưỡng, prompt, đường cong học, siêu tham số,
│                   cross-domain theo nguồn báo, occlusion
├── results/
│   ├── 1_cao_text/       test mode 7 báo, báo cáo chất lượng, thống kê, nhật ký làm sạch
│   ├── 2_anh/            báo cáo tải ảnh, nhật ký làm sạch ảnh, ảnh không dùng được
│   └── 3_deep_learning/  12 run chính, 18 run bổ sung, bootstrap, analysis, configs
│       └── gd6/          Đánh giá mô hình: danh_gia_day_du/, cross_domain/, explainability/, scripts/
└── checkpoints/
    ├── model.zip         Trọng số PhoBERT t2_2_phobert_s42 (515 MB; đổi tên thành t2_2_phobert_s42.pt khi dùng)
    └── README.md         Thông tin và cách nạp checkpoint
```

**Theo giai đoạn của nhóm:**
- **Giai đoạn 5 – Xây dựng mô hình:** báo cáo 03 mục 1–6, `notebooks/notebook89edbe6783.ipynb`, `notebooks/3_1_type_transformer.ipynb`, `results/3_deep_learning/configs/`, `checkpoints/`.
- **Giai đoạn 6 – Đánh giá và phân tích:** báo cáo 03 mục 7–8, `results/3_deep_learning/` (`results_T2.csv`, `analysis/`, `gd6/`), `notebooks/3_2_explain_occlusion.ipynb`, `figures/dl/`.

Mã nguồn đầy đủ nằm trong repo của nhóm: `crawler/`, `preprocess/`, `clickbait-lens/src/type_classification/`.
