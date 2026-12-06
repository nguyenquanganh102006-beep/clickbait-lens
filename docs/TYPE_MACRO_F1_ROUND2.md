# Vòng 2 hướng tới macro-F1 0,7

So sánh trên cùng 2.478 bài selection với mốc 0,4947 đã có. Dùng 1.728 bài calibration để chọn checkpoint, ngưỡng và tỷ lệ pha. Các lượt mới bỏ cơ chế frozen embedding, cập nhật các lớp cuối của encoder bằng nhãn Type. Các báo cáo đều ghi rõ pseudo-label và validation.

- E5-small, 4 lớp cuối, 160 token, weighted BCE, 3 epoch, LR encoder 2e-5.
- PhoBERT-base-v2, 4 lớp cuối, 128 token, weighted BCE, 3 epoch, LR encoder 3e-5. Tách từ bằng VnCoreNLP trước tokenization.
- E5-small ưu tiên đoạn khớp tiêu đề, 6 lớp cuối, 192 token, 4 epoch, LR 3e-5, giảm trọng số negative dễ với gamma 2. Đây là thay đổi nhiều yếu tố trong một cấu hình.
- Thử pha xác suất giữa các encoder và ứng viên MLP + TF-IDF. Quy đổi thành percentile trên calibration trước khi pha và chọn ngưỡng.
- MLP phân cấp dự đoán cả Detection và phân phối Type trên bài clickbait. Tính xác suất Type bằng tích hai đầu dự đoán. Thử unweighted và weighted BCE qua ba seed.
- E5-small với đầu phụ Title–Content Consistency, trọng số loss 0,3. Chỉ dùng nhãn Consistency làm tín hiệu huấn luyện trên train.
- PhoBERT mở đủ 12 lớp encoder, seed 123, 192 token, batch 16, LR 2e-5, 4 epoch và chọn đoạn liên quan. Thử thêm PhoBERT mở 8 lớp với embedding SigLIP đã cache, có dropout riêng cho ảnh.
- So sánh Linear SVM trên TF-IDF ký tự của tiêu đề, TF-IDF từ của đoạn liên quan và 13 đặc trưng bề mặt. Thử C = 0,25/1/4 và trọng số TF-IDF nội dung 0/0,5/1. Chọn C, trọng số và ngưỡng bằng calibration. Đặc trưng chỉ đọc tiêu đề và nội dung.
- Thử đối chứng hard negative cho misleading. Cả hai lượt nạp cùng checkpoint PhoBERT 12 lớp, giữ input 192 token và đoạn liên quan, huấn luyện tiếp 4 lớp cuối trong 2 epoch với seed 123 và LR 1e-5. Một lượt giữ BCE, lượt kia nhân loss của misleading với 3 trên các bài train dương ở Type khác nhưng âm ở misleading. So precision, recall, F1 misleading và macro-F1 trên selection. Ngưỡng và checkpoint vẫn chọn trên calibration.
- Thử ExtraTrees đa nhãn trên embedding text và độ tương đồng tiêu đề–đoạn. Giữ 160 cây và min leaf 8, thay đổi có/không ảnh và có/không cân bằng lớp.
- Thử PhoBERT + SigLIP với nhiệm vụ phụ dự đoán framing, image-text mismatch và context manipulation. Giữ các siêu tham số của đối chứng PhoBERT + SigLIP, thêm trọng số loss 0,35. Nhãn phụ lấy từ nguồn có hash trùng manifest, chỉ lấy bài train. Có 579/923 bài misleading dương có subtype đã ghi. 344 bài dương thiếu subtype vẫn học nhãn chính, phần loss phụ được mask. Báo cáo chính vẫn chỉ chấm 5 Type.
- Đo độ nhạy ảnh của hai checkpoint PhoBERT + SigLIP bằng `ablate_finetuned_type_images.py`. So ảnh thật, vector ảnh bằng 0 và ảnh của bài khác trong selection. Giữ trọng số và ngưỡng cố định, kiểm tra lượt ảnh thật tái lập dự đoán đã lưu. Đây là phép đo độ nhạy với đầu vào, bổ sung cho so sánh giữa các model đã huấn luyện.
- Thử cân bằng nguồn báo trong loss của MLP. Trọng số mỗi bài tỉ lệ nghịch căn bậc hai số bài train của nguồn, chuẩn hóa trung bình 1 rồi chặn trong khoảng 0,3–4. Cùng ba seed, input và số epoch với MLP trước đó. Mô hình lúc dự đoán chỉ dùng văn bản.
- Thử cộng soft macro-F1 vào BCE của MLP với trọng số 0,5. Tính F1 mềm theo xác suất từng nhãn trong batch và bỏ nhãn không có bài dương trong batch khỏi phần loss phụ. Giữ BCE cho mọi nhãn, so 3 seed và hai mức trọng số lớp trên cùng dữ liệu.
- Phân tích số gán thừa/bỏ sót, nhóm nguồn/độ dài và mẫu lỗi theo từng nhãn. Tách nhận xét trên pseudo-label khỏi việc xác minh chất lượng nhãn.

E5 dùng revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, PhoBERT dùng `86cd7fd4c148980922ac11a2cf5e257f2ba639e1` và VnCoreNLP lấy từ revision `62bbc58fe5d113c898eae112656be97dcf50b3a0`. Tệp `config.json` của từng lượt ghi tham số, hash partition và nguồn nhãn. PhoBERT cần Java và `py_vncorenlp==0.1.4`; mô hình tách từ và checkpoint nguồn là tài nguyên cục bộ.

Các lệnh từ checkout nghiên cứu:

```powershell
python scripts/finetune_type.py --dataset-root ../../data_pr/dataset_v1.0 --output results/type-finetune-e5-s42
python scripts/finetune_type.py --dataset-root ../../data_pr/dataset_v1.0 --output results/type-finetune-e5-focus-s42 --epochs 4 --length 192 --batch-size 24 --layers 6 --lr 3e-5 --weight-power 0.25 --negative-gamma 2 --focus-body
python scripts/finetune_type.py --dataset-root ../../data_pr/dataset_v1.0 --output results/type-finetune-e5-tc-s42 --epochs 3 --length 192 --batch-size 24 --layers 6 --lr 3e-5 --weight-power 0.5 --aux-tc 0.3 --focus-body
python scripts/finetune_type.py --dataset-root ../../data_pr/dataset_v1.0 --output results/type-finetune-phobert-s42 --epochs 3 --length 128 --batch-size 32 --layers 4 --lr 3e-5 --phobert data/local/phobert-v2 --phobert-revision 86cd7fd4c148980922ac11a2cf5e257f2ba639e1 --word-segmenter data/local/vncorenlp
```

Checkpoint fine-tune lưu riêng tham số được mở khóa. Nạp encoder theo đúng revision, dựng head theo config và áp dụng `trainable.pt` vào các tên tham số tương ứng. Dự đoán validation mang ID trong `validation.npz`. Dùng `blend_type_validation.py` để pha và `analyze_type_errors.py` để kiểm tra ca lỗi trên cùng partition.

Thử một cấu hình BamiBERT + SigLIP với đầu văn bản 384 token, tối đa 300 từ đầu của nội dung, 6 lớp mở khóa, batch 12, LR encoder 2e-5, 3 epoch và seed 42. Cấu hình này đổi cả encoder lẫn ngữ cảnh so với PhoBERT + SigLIP. Dùng cùng split, cache ảnh và tiêu chí chọn checkpoint. [Model card BamiBERT](https://huggingface.co/Qualcomm-AI-Research/BamiBERT/tree/57bc1340debbe4e348ec549047a763caebe4a977)

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qualcomm-AI-Research/BamiBERT', revision='57bc1340debbe4e348ec549047a763caebe4a977', local_dir='data/local/bamibert-57bc134', allow_patterns=['*.json','model.safetensors'])"
python scripts/finetune_type.py --dataset-root ../../data_pr/dataset_v1.0 --output results/type-finetune-bamibert-image-s42 --bamibert --length 384 --layers 6 --batch-size 12 --epochs 3 --text-cache data/local/type-cache/text-83a33f2b92f6ce93 --image-cache data/local/type-cache/image-cec2ede12190eccd
```

Thử giữ nguyên PhoBERT + SigLIP và dùng `--vote-source ../../data_pr/labels/data_ready_28042.csv --vote-weight 0.35`. Trộn 35% về 0,5 cho từng nhãn train mà phiếu đầu và phiếu rà soát mù bất đồng. Trọng số lớp vẫn tính từ nhãn train gốc. Các lượt phân xử được phản ánh qua nhãn gốc. So trên cùng validation selection với checkpoint và ngưỡng chọn từ calibration.

Thử tăng khả năng học từ phần thân bài qua `--evidence-source ../../data_pr/labels/data_ready_28042.csv`. Với một bài train có dẫn chứng là trích đoạn khớp văn bản mà cửa sổ thông thường bỏ qua, 35% lần gặp bài đó sẽ thay cửa sổ nội dung bằng một đoạn quanh dẫn chứng. Ưu tiên nhãn hiếm khi có nhiều dẫn chứng. Giữ bốn epoch, seed 42, ảnh, đầu vào validation và mọi siêu tham số chính của PhoBERT + SigLIP. Giữ nhãn cứng để đo riêng thay đổi đầu vào train.

Thử PhoBERT chỉ đọc tiêu đề bằng `--title-only --length 96 --batch-size 32 --layers 8 --epochs 4 --lr 2e-5 --weight-power 0.5`. So F1 từng nhãn và thử pha dự đoán để xem các dấu hiệu trong tiêu đề có bổ sung cho mô hình đọc cả nội dung và ảnh hay không.

Thử encoder mDeBERTa đã fine-tune MNLI và XNLI. Dùng 192 token, đoạn nội dung gần tiêu đề, 6 lớp cuối, batch 16, LR 2e-5 và 3 epoch. Train bằng BF16 trên CUDA. Đầu dự đoán huấn luyện trên năm nhãn Type. [Model card mDeBERTa](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli/tree/8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c)

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('MoritzLaurer/mDeBERTa-v3-base-mnli-xnli', revision='8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c', local_dir='data/local/mdeberta-nli-8adb042', allow_patterns=['*.json','spm.model','model.safetensors'])"
python scripts/finetune_type.py --dataset-root ../../data_pr/dataset_v1.0 --output results/type-finetune-mdeberta-nli-s42 --epochs 3 --length 192 --batch-size 16 --layers 6 --lr 2e-5 --focus-body --nli-encoder
```

Giữ nguyên checkpoint PhoBERT + SigLIP. Lấy thêm dự đoán từ 130 từ đầu và 130 từ cuối thân bài. So dự đoán một cửa sổ với trung bình hoặc cực đại của ba cửa sổ theo từng nhãn. Chọn cách tổng hợp và ngưỡng trên calibration. Cả ba cửa sổ dùng cùng tiêu đề và ảnh.

```powershell
python scripts/ablate_finetuned_type_images.py --run results/type-finetune-phobert-image-s42 --output results/type-phobert-body-windows-v1 --subtype-source ../../data_pr/labels/data_ready_28042.csv --body-windows
```

Thử thêm điểm entailment và contradiction của đầu NLI gốc vào dự đoán `misleading_presentation`. Dùng tiêu đề làm giả thuyết, thân bài làm tiền đề. So bản gốc với hồi quy logistic có `C` bằng 0,1, 1 hoặc 10 trong năm fold calibration theo `leakage_group_id`.

```powershell
python scripts/check_type_nli_signal.py --dataset-root ../../data_pr/dataset_v1.0 --partition results/type-macro-f1-opt-v1/validation_partition.csv --base results/type-vote-blend-v1 --output results/type-nli-signal-v1 --subtype-source ../../data_pr/labels/data_ready_28042.csv
```

Đối chứng loss trên PhoBERT + SigLIP bằng `--negative-gamma 1`. Giữ tham số, cache, seed và split của lượt `type-finetune-phobert-image-s42`. Loss giảm đóng góp của những mẫu âm đã được xếp điểm thấp cho từng nhãn.

## Pilot rà nhãn và tìm đoạn dẫn chứng

Lấy 100 bài train ngẫu nhiên theo mức nguồn (10/20/70) và 100 bài train có phiếu bất đồng ở ít nhất một trong ba nhãn trọng tâm. Giữ một bài mỗi leakage group, seed 42, ưu tiên ca bất đồng misleading. Đọc `review_inputs.jsonl` cùng mẫu `reviewer_a.jsonl` hoặc `reviewer_b.jsonl`. Mỗi lượt điền năm nhãn, bằng chứng và lý do, đánh giá cùng ảnh gốc từ `image_path`. Mở `reference_after_review.jsonl` sau khi hoàn tất hai lượt. Báo cáo tỷ lệ đổi nhãn theo từng nhóm lấy mẫu. Chỉ tạo overlay train sau khi xác nhận nhãn sửa qua hai lượt hoặc phân xử.

Đồng thời đo tỷ lệ có đoạn dẫn chứng trong các cửa sổ ứng viên trên calibration. So cửa sổ PhoBERT hiện tại, đầu bài + hai đoạn xếp theo độ khớp tiêu đề và ba đoạn xếp cao nhất. Phép này đối chiếu chuỗi trước token hóa. Cần đo lại sau token hóa trước khi dùng span làm tín hiệu huấn luyện.

```powershell
python scripts/prepare_type_evidence_pilot.py --dataset-root ../../data_pr/dataset_v1.0 --source ../../data_pr/labels/data_ready_28042.csv --partition results/type-macro-f1-opt-v1/validation_partition.csv --output results/type-evidence-pilot-v1
```

Các bước thực thi tiếp:

- Dùng `finalize_type_train_review.py` để kiểm tra hai phiếu độc lập. Điền `types` bằng số 0/1 và `evidence` bằng chuỗi dẫn chứng theo tên nhãn đối với từng nhãn dương. Với bài có bất đồng, phiếu phân xử ghi lại đủ năm nhãn, dẫn chứng, người phân xử và lý do. Truyền `--adjudication <jsonl>` khi có những bài đó. Kết quả chỉ ghi vào overlay riêng. So PhoBERT cùng cấu hình hai lượt có và không có `--train-overlay <overlay.json>`.
- Pilot Qwen3-VL 2B Instruct Q4_K_M trên mẫu calibration làm giàu ca khó. Hai chế độ dùng chung tiêu đề và 1–3 đoạn, khác việc có đưa ảnh. `pilot_type_qwen.py` ghi theo ID và chế độ, tiếp tục từ output đã lưu khi digest và cấu hình trùng. Không so Macro-F1 mẫu làm giàu trực tiếp với 0,5372 toàn selection.
- Đối chứng PhoBERT seed 42, hai epoch, 160 token mỗi cặp tiêu đề–đoạn, batch 8, 4 lớp mở, LR 2e-5. Bản cửa sổ cũ dùng `--focus-body`. Bản ba đoạn dùng `--passage-source ../../data_pr/labels/data_ready_28042.csv --passage-loss 0.3`. Học thêm ưu tiên đoạn có chuỗi token dẫn chứng thật trên train. Lấy log-mean-exp điểm từng nhãn qua các đoạn hợp lệ. Dùng cùng calibration để chọn checkpoint/ngưỡng.

```powershell
python scripts/finalize_type_train_review.py --dataset-root ../../data_pr/dataset_v1.0 --pilot results/type-evidence-pilot-v1 --output results/type-evidence-pilot-v1/train_overlay.json
ollama pull qwen3-vl:2b-instruct
python scripts/pilot_type_qwen.py --dataset-root ../../data_pr/dataset_v1.0 --source ../../data_pr/labels/data_ready_28042.csv --partition results/type-macro-f1-opt-v1/validation_partition.csv --base results/type-vote-blend-v1 --output results/type-qwen-pilot-v1
```

So lỗi theo từng ID bằng `compare_type_errors.py --partition <validation_partition.csv> --baseline <run> --candidate <run>`, thêm `--baseline-variant shared_weights` hoặc `--variant shared_weights` khi dùng ensemble. Khoảng chênh Macro-F1 lấy mẫu theo `leakage_group_id` với 2.000 lượt.

Sau khi chọn cấu hình, khóa bằng `evaluate_finetuned_type.py freeze --dataset-root <dataset> --run <run> --output <freeze.json>` hoặc `--blend <rank_ensemble>`. Dùng `score --dataset-root <dataset> --frozen <freeze.json> --output <result>` cùng `--verify-validation` để kiểm tra tái lập, rồi dùng output mới với `--gold-csv <gold.csv>` hoặc `--allow-pseudo-test` theo phương án đã chốt. Lệnh `score` kiểm tra hash checkpoint, code và split, dùng đúng ngưỡng và phân bố tham chiếu đã khóa.

Sau lượt ba đoạn, dùng `evaluate_finetuned_type.py audit-passages --dataset-root <dataset> --run <run> --output <report.json>` để đối chiếu đoạn có điểm cao nhất cho từng Type với bằng chứng nguyên văn sau token hóa. Báo độ phủ, số đoạn model chọn trúng, số đoạn đầu trúng và kỳ vọng nếu chọn ngẫu nhiên trong các đoạn hợp lệ.

## Chốt vòng thử ngày 2026-11-28

- Bỏ bước rà nhãn train theo quyết định của nhóm. Dùng nhãn của dataset v1.0 cho các lượt đối chứng đã chạy.
- PhoBERT một cửa sổ đạt 0,5309 Macro-F1 trên 2.478 bài validation selection. Bản ba đoạn kèm loss dẫn chứng đạt 0,5132. Lưới pha dự đoán vẫn chọn bản PhoBERT + SigLIP 50/50 đã có với 0,5372.
- Qwen3-VL 2B Instruct trên mẫu calibration 120 bài đạt 0,3278 có ảnh và 0,2409 chỉ văn bản. PhoBERT đối chứng trên chính mẫu đạt 0,5783. Kết thúc nhánh Qwen tại pilot theo tiêu chí đã đặt.
- Khóa bản pha đã chọn bằng `results/type-evidence-round-frozen.json`. Chạy lại khớp 0,5371796249 trên validation selection. Trên 4.207 bài pseudo-test, bản khóa đạt 0,5464 Macro-F1 và F1 misleading 0,2721. Dự đoán và phân tích lỗi lưu trong `results/type-evidence-round-pseudo-test/`.
