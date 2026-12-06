# Bài nộp cá nhân – Nguyễn Minh Tuấn (Nhánh 2, NV1: Multi-label ML)

Kết quả GĐ5 và GĐ6 trên **data v2.0** (`data_v2.csv`, 52.620 bài đạt lọc `merge_ready`).
Folder này **không chứa dữ liệu** (bài báo, tiêu đề, nhãn từng bài, xác suất từng bài).

```
research/type-classification/classical/
└── results/runs_T1/<experiment_key>/   14 run GĐ5 (T1.0–T1.5), mỗi run:
    ├── config.yaml          cấu hình chung + cấu hình riêng của thí nghiệm, run_id
    ├── metrics.json         siêu tham số chọn theo OOF, macro AUPRC OOF, chỉ số validation
    │                        theo 3 chế độ ngưỡng (fixed / global / per_label), F1 theo từng báo
    └── interpretation.json  đặc trưng/từ quan trọng nhất theo từng nhãn (run nào có)
```

Giao thức: 5-fold GroupKFold theo `leakage_group_id` trên train → chọn siêu tham số theo
macro AUPRC OOF → ngưỡng từng nhãn fit trên OOF → refit trên train → chấm validation **một lần**.
Tập test không được đọc.

| Run | Macro AUPRC OOF | Macro-F1 val (per_label) | Macro AP val |
|---|---|---|---|
| t1_0_prior | 0,079 | 0,147 | 0,081 |
| t1_0_source_only (chẩn đoán) | 0,162 | 0,258 | 0,163 |
| t1_1_tfidf_title_br | 0,401 | 0,455 | 0,416 |
| t1_1_tfidf_title_content_br | 0,425 | 0,479 | 0,437 |
| t1_2_tfidf_chains | 0,424 | 0,474 | 0,436 |
| t1_2_tfidf_label_powerset | 0,387 | 0,450 | 0,408 |
| t1_2_tfidf_ovr_svm | 0,424 | 0,476 | 0,435 |
| t1_3_hand_lr | 0,355 | 0,428 | 0,357 |
| t1_3_hand_catboost | 0,382 | 0,438 | 0,378 |
| t1_4_semantic_lr | 0,391 | 0,442 | 0,396 |
| t1_4_semantic_hand_catboost | 0,446 | 0,476 | 0,439 |
| t1_5_combined_lr | 0,415 | 0,457 | 0,419 |
| t1_5_stacking_own_label | 0,455 | 0,492 | 0,454 |
| **t1_5_stacking** (tốt nhất) | **0,458** | **0,499** | **0,457** |

Các output khác (đã có trong repo):

- Báo cáo đầy đủ: `docs/type_classification/NV1_REPORT.md`
- Bảng GĐ5: `docs/type_classification/nv1/results_tables.md`
- GĐ6 (bootstrap CI, so sánh cặp, leave-one-source/category-out, learning curve, SHAP, PR):
  `docs/type_classification/nv1/gd6.json`, `gd6_tables.md`
- So sánh với NV2 (Transformer): `docs/type_classification/nv1/compare_nv2.md`, `compare_nv2.json`
- 16 hình: `docs/type_classification/nv1/figures/`
- Cấu hình: `configs/type_nv1/experiments.yaml`; code: `src/type_classification/`, `scripts/type_nv1_*.py`
