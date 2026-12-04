# Kế hoạch tối ưu Clickbait Type trên v2

## Mục tiêu và thứ tự chạy

Tối ưu **Macro-F1 của năm nhãn Type**, đồng thời theo dõi khả năng phát hiện `misleading_presentation` và chi phí suy luận. Mốc để quyết định vòng tiếp theo là **0,5217 Macro-F1 và 0,2184 F1 misleading trên validation selection** của PhoBERT đã khóa. SVM là đối chứng nhẹ. Hard negative 1,5 là đối chứng phụ vì đã tăng Macro-F1 trên selection nhưng giảm F1 misleading, với khoảng tin cậy chênh lệch Macro-F1 chứa 0.

Thứ tự ưu tiên là **kiểm tra quy trình → thử ngữ cảnh → cải thiện nhãn hiếm → so backbone → đo đóng góp của ảnh → kết hợp và xác nhận**. Chạy hướng rẻ trước để biết nhánh nào đáng dùng GPU. Các hướng học phụ, LoRA và soft label chỉ đi tiếp khi dữ liệu hoặc phép đối chứng ở vòng trước ủng hộ.

## Giao thức đánh giá

- Dùng 52.620 bài đạt bộ lọc theo ba split v2 đã chốt. Train 36.834, validation 7.893, pseudo-test 7.893. DataLoader nối bằng `article_id` và đối chiếu SHA-256 với bộ chia chung.
- Chia nội bộ validation theo `leakage_group_id` bằng hàm băm cố định, khoảng 40% calibration và 60% selection. Calibration chọn ngưỡng theo từng nhãn. Selection chọn cấu hình và so với baseline. Sau khi khóa cấu hình, dùng pseudo-test để chấm kết quả của vòng đã khóa.
- Huấn luyện lại từ backbone gốc. Có 2.924 ID chung giữa train v1 và pseudo-test v2. Có thể dùng lại embedding tạo bằng encoder đóng băng nếu revision, đầu vào và hash khớp. Áp dụng quy tắc này cho ảnh, văn bản và token cache.
- Metric chính là Macro-F1 năm nhãn. Báo thêm Micro-F1, khớp đủ nhãn, mAP và precision/recall/F1 cùng số mẫu dương của từng nhãn. Theo dõi riêng `misleading_presentation`. Báo thêm F1 theo mức nguồn khi phân nhóm đủ mẫu.
- Khởi đầu seed huấn luyện 42. Chạy thêm seed 123 và 2026 cho cấu hình vào vòng cuối nếu cần kiểm tra độ ổn định. Giữ cùng cách chia dữ liệu.
- V2 có 1.278 bài train và 274 bài pseudo-test mang nhãn misleading. Cần hiệu chỉnh lại ngưỡng vì tỷ trọng nhãn này trong tập đạt giảm so với v1.
- Pseudo-test v2 đã được mở ở vòng đầu. Các vòng tối ưu tiếp theo chỉ đọc train và validation. Sau khi khóa ứng viên, có thể chấm lại pseudo-test v2 để đối chiếu với vòng đầu và ghi rõ đây là **đánh giá tiếp nối trên tập đã dùng**. Kết luận độc lập cho toàn bộ quá trình tối ưu cần một tập mới ngoài dữ liệu đã dùng để học hoặc chọn mô hình, có nhãn được xác minh nếu nhóm có nguồn lực.
- Mỗi cấu hình có hai cặp kết quả khi cần phân tích nguyên nhân. Một cặp dùng ngưỡng đã chốt riêng của từng cấu hình, một cặp áp dụng cùng thủ tục calibration cho đối chứng và biến thể. Dùng cùng ID, thứ tự nhãn và cùng nhóm bootstrap cho các phép so sánh. Chỉ báo mAP trên score gốc hoặc ghi rõ khi score là percentile đã pha.

## Rà code v1

| Thành phần | Kết luận và hành động |
| --- | --- |
| `scripts/finetune_type.py` | Đã có weighted BCE, hard negatives, SigLIP, subtype, phiếu bất đồng và nhiều đoạn. Dùng lại để dựng đối chứng. Lần trước BamiBERT và bản nhiều đoạn có loss dẫn chứng kém đối chứng PhoBERT, vì vậy mỗi nhánh mới cần thay một yếu tố rõ ràng. |
| `src/common/dataset.py` và `scripts/validate_research_dataset.py` | Loader yêu cầu snapshot, schema và cột split. Validator thí nghiệm cũ so cứng với manifest v1. Dựng snapshot v2 gọn theo bộ chia chung và đối chiếu checksum riêng, giữ các quy ước nhãn và file dự đoán. |
| Cache token, ảnh và embedding | Cache v1 đã gắn hash dữ liệu. Đổi phiên bản cần cache có nguồn v2 đã kiểm tra. Đối chiếu hash ảnh cho thấy 28.081 ảnh v2 có embedding SigLIP đóng băng có thể tái sử dụng, còn 24.539 ảnh cần mã hóa. Fine-tune multimodal hiện nạp cả E5 text cache dù chỉ dùng ảnh. Ưu tiên đường nạp SigLIP độc lập khi chạy góc ảnh. |
| Classifier được chọn ở v1 | Ensemble PhoBERT + SigLIP đạt 0,5464 Macro-F1 trên pseudo-test v1. Bản text-only đạt 0,5499. Chênh lệch chưa rõ. `misleading` của bản khóa đạt F1 0,2721, precision 0,2051. Tách đối chứng text, ảnh và hiệu chỉnh nhãn khi tái lập trên v2. |
| Chấm pseudo-test | Một số script tổng hợp v1 đọc các đường dẫn kết quả v1 cố định. Dùng đường dẫn run v2 tường minh, chốt hash data, split, partition, config và checkpoint trước khi chấm. |

## Các vòng thí nghiệm

| Vòng | Đối chứng và biến thể | Quyết định từ validation |
| --- | --- | --- |
| 0. Baseline tái lập | SVM TF-IDF với công thức đã chốt ở v1. PhoBERT văn bản với đoạn thân bài chọn theo tiêu đề. PhoBERT + SigLIP nhãn cứng, sau đó thử nhãn mềm nếu có đủ phiếu hợp lệ. | Lấy từng bản v2 làm mốc trên cùng selection. |
| 1. Ngữ cảnh và mô hình nhẹ | SVM chỉ tiêu đề, thêm phần kết thân bài, logistic trực tiếp và logistic phân cấp P(Detection) × P(Type khi Detection dương). | Kiểm tra thêm nội dung, chọn mô hình hai tầng và độ nhạy với nhãn hiếm. |
| 2. Backbone và độ dài | PhoBERT 128/192 token, 4 lớp mở làm đối chứng nhẹ, rồi tăng 8 lớp. Đối chiếu BamiBERT với cùng cửa sổ trước khi thử 384 token. | Giữ cấu hình tốt xét cả Macro-F1, F1 misleading và thời gian. |
| 3. Nhãn hiếm và nhiễu | So weighted BCE với negative focusing. Thử nhẹ hệ số hard negative 1,5 hoặc 2,0 cho ca có Type khác dương. Đo phiếu bất đồng theo train trước khi tạo nhãn mềm. | Báo TP/FP/FN và precision/recall misleading. Chọn theo Macro-F1, kiểm tra giảm F1 ở nhãn khác. |
| 4. Đối chiếu tiêu đề và nội dung | So cửa sổ đơn với hai hoặc ba cửa sổ ở inference. Thử điểm entailment/contradiction hoặc head riêng misleading nếu cửa sổ có thêm tín hiệu. | Đo phủ dẫn chứng sau tokenization khi có dữ liệu. Tách đóng góp retrieval và tác động của loss dẫn chứng. |
| 5. Ảnh và pha dự đoán | So cùng encoder với ảnh thật, ablation ảnh và ảnh tráo trong selection. So concat với late fusion có trọng số chung. Chỉ thử trọng số riêng theo nhãn trên lưới nhỏ. | Giữ ảnh hoặc ensemble khi cải thiện đủ ổn định trên selection và nhóm nguồn. |
| 6. Khóa và báo cáo | Khóa baseline và cấu hình chọn được trong từng vòng đã hoàn thành. Xuất metric, dự đoán theo ID, config, hash và phân tích lỗi. | Báo riêng các vòng chạy xong, vòng đang chạy và phần dự kiến. |

Các baseline nhanh dùng toàn bộ train v2. Giới hạn pilot GPU phải được ghi rõ trong bảng. Vòng đầu không yêu cầu gán lại nhãn train.

### Nhánh mở rộng sau vòng đầu

1. **Rerank riêng cho misleading.** Sinh dự đoán ngoài fold ở train theo nhóm leakage, lấy các ca báo nhầm điểm cao và ghép bài âm có dấu hiệu tiêu đề tương tự. Huấn luyện đầu rerank trên cặp tiêu đề và đoạn bằng chứng. So với cách nhân loss hard negative cũ bằng cùng shortlist, đồng thời đo tỷ lệ giữ được bài dương qua tầng lọc.
2. **Học phụ cả ba quan hệ nhất quán.** Thử các đầu TC/TI/IC trên mô hình văn bản và ảnh, dùng mask và trọng số loss riêng. So với TC-only và mô hình 5 Type tiêu chuẩn. Lúc dự đoán, các đầu phụ lấy tín hiệu từ encoder, không đọc giá trị nhãn Consistency của bài.
3. **Kiểm tra chuyển miền theo mức nguồn.** Dùng cùng checkpoint và ngưỡng toàn cục, xem F1 và số mẫu dương theo Mức 1–3. Nếu một mức giảm mạnh, thử trọng số nhóm trong train hoặc kiểm tra ổn định với một lượt bỏ nhóm nguồn trong train/validation. Báo kết quả này như chẩn đoán riêng.
4. **Tinh chỉnh tham số ít bằng LoRA.** So với mở 4 lớp cuối PhoBERT trên cùng chiều dài và số lượt cập nhật. So Macro-F1, F1 misleading, VRAM và thời gian trước khi tăng độ dài.

## Thiết kế thực thi từng vòng

### A. Kiểm tra dữ liệu, cache và khả năng tái lập

1. Chạy `prepare_type_v2.py` và kiểm tra manifest. Lấy đúng 36.834/7.893/7.893 ID theo các CSV đã chốt. Kiểm tra không giao ID, nhóm leakage hoặc định danh ảnh giữa các tập. Lấy validation partition hiện có gồm 3.208 calibration và 4.685 selection, giữ tất cả bài cùng nhóm trong một phần.
2. Đọc lại `validation.npz` của PhoBERT và SVM theo đúng thứ tự ID. Tính lại score, ngưỡng và F1. Xác minh cấu hình có seed, mã băm snapshot, split, partition, checkpoint, revision tokenizer/encoder và code. Cache token mới phải xác minh được thứ tự ID, revision và tham số chọn đoạn.
3. Tách thao tác chọn trên validation và mở pseudo-test thành hai lệnh hoặc chế độ rõ ràng. Lệnh lựa chọn xuất bảng score và receipt đã khóa, có hash các thành phần. Lệnh test kiểm tra receipt trước khi đọc nhãn test. Scorer vòng đầu hiện thực hiện hai bước trong cùng lệnh, nên cần tách trước khi dùng cho các vòng mở rộng.
4. Dùng SVM và PhoBERT đã chạy làm mốc. Giữ weighted BCE với `weight_power=0.5`, seed 42, 4 lớp mở, batch hiệu dụng 24, 2 epoch cho các đối chứng PhoBERT đầu tiên. Dò batch nhỏ trước nếu tăng độ dài, dùng gradient accumulation nếu cần giữ batch hiệu dụng. Ghi thời gian, VRAM, số tham số train được và phần cứng. Một lượt PhoBERT 128 token đã mất khoảng 6–7 phút huấn luyện trên RTX 4050 6 GB, chưa tính token hóa.

### B. Kiểm tra ngữ cảnh trước khi train lại

| Mã | Thay đổi cần thử | Cách đo |
| --- | --- | --- |
| B1 | Dùng checkpoint PhoBERT gốc, thử riêng đoạn đầu, đoạn khớp tiêu đề và đoạn cuối. | Đo từng cửa sổ, sau đó thử trung bình logit và ghép trung bình/xếp hạng ở inference. Giữ cùng giới hạn 128 token mỗi lượt. Calibration học ngưỡng cho mỗi công thức. |
| B2 | So chọn đoạn hiện tại với BM25 theo tiêu đề. Chấm riêng các ca có tên người, số liệu hoặc phủ định trong tiêu đề. | Đo Macro-F1, F1 misleading, số lượt đọc đoạn và độ trễ. Nếu trích dẫn gốc xuất hiện nguyên văn, đo tỷ lệ xuất hiện **sau khi cắt token**. Dẫn chứng chỉ dùng để đo coverage hoặc học trong train. |
| B3 | Train lại cấu hình 192 token trên cửa sổ tốt nhất, so với 128 token trên cùng cửa sổ. | Giữ seed, số epoch, lớp mở và loại loss. Nếu dấu hiệu cải thiện đến riêng từ nhiều cửa sổ, kiểm tra một đối chứng matched có cùng ngân sách lượt đọc trước khi thử loss dẫn chứng. |

Ưu tiên B1 và B2 vì chỉ cần inference trên validation. Chỉ train B3 nếu coverage hoặc F1 misleading nhích lên và mức giảm Macro-F1 nằm trong giới hạn đã chốt.

### C. Tăng chất lượng nhãn hiếm

1. **Ngưỡng và đường precision–recall.** Dùng các score có sẵn để so ngưỡng 0,5, ngưỡng F1 theo nhãn và bootstrap theo nhóm. Tạo thêm hai điểm vận hành chỉ để phân tích misleading, ưu tiên precision hoặc recall. Báo TP/FP/FN và precision tại các mốc recall quan sát được. Chọn điểm vận hành trên calibration.
2. **Loss.** Từ baseline PhoBERT, thử negative focusing `gamma=1`, rồi so `weight_power=0.25` với `0.5`. Mỗi lượt đổi một biến. Dùng lượt hard negative 1,5 đã có làm đối chứng. Hoãn hệ số 2,0 nếu đầu nhánh vẫn giảm F1 misleading.
3. **Reranker misleading.** Tạo OOF scores trên train bằng GroupKFold. Lấy mẫu dương, mẫu âm được chấm cao và mẫu âm cùng dấu hiệu phóng đại hoặc tò mò. Đầu rerank đọc tiêu đề và bằng chứng. Ghi `positive_recall_at_gate`, tỷ lệ bài qua cổng, F1 trước và sau rerank. Cổng phải giữ ít nhất 80% mẫu dương trên calibration mới chạy phép thử tốn GPU. Nếu cổng không đạt, mở rộng shortlist hoặc giữ mô hình một tầng.
4. **Soft label và head phụ.** Đếm số phiếu độc lập hợp lệ, số bất đồng từng nhãn và phân bố theo contributor trên train. Chỉ làm mềm nhãn có hai phiếu hợp lệ bất đồng. Với subtype hoặc TC/TI/IC, dùng mask cho lớp không có bằng chứng phù hợp và so một đầu phụ mỗi lượt. Dừng nếu độ phủ thấp hoặc tín hiệu tập trung ở một nhóm nguồn đến mức không đủ để đánh giá tác dụng chung. Vòng này giữ nguyên nhãn train gốc và chỉ thử loss hoặc đầu phụ có đối chứng.

### D. Backbone, ảnh và mô hình kết hợp

- **Backbone.** So PhoBERT với BamiBERT ở cùng chiều dài, cửa sổ, seed và ngân sách cập nhật trước. Thử 384 token như một lượt riêng nếu BamiBERT có tín hiệu trên selection. mDeBERTa ưu tiên thử vai trò đối chiếu tiêu đề–đoạn cho misleading, đo thêm chi phí inference. LoRA là đối chứng chi phí với PhoBERT mở bốn lớp.
- **Ảnh.** Tách nạp cache SigLIP khỏi E5 text cache và sửa validator cache nhận manifest v2. Kiểm tra revision, preprocessing, dtype, mã băm ảnh, thứ tự ID và các cờ mask. Chỉ tái dùng embedding từ backbone đóng băng với hash ảnh khớp. Mã hóa phần còn lại cho train/validation trước, rồi mã hóa test khi cấu hình được khóa. So text-only với text + ảnh thật, sau đó kiểm tra ảnh zero và ảnh tráo có seed trên cùng checkpoint đa phương thức. Báo riêng so sánh giữa hai mô hình và phép thử độ nhạy đầu vào.
- **Kết hợp.** Lấy hai mô hình có lỗi bổ sung nhau trên selection. Chọn trọng số chung từ lưới 0,25 / 0,5 / 0,75 trên calibration. So trung bình xác suất và pha percentile, rồi kiểm tra lại tỷ lệ khớp nhãn. Khi thử trọng số theo nhãn, giới hạn mỗi nhãn vào cùng lưới và đánh dấu đây là phân tích thăm dò.
- **Mức nguồn.** Báo số mẫu dương và F1 theo Mức 1–3. Khi một mức có ít dương, đưa TP/FP/FN cùng điểm. Nếu cần thử trọng số nhóm, chỉ dùng metadata mức nguồn để tính trọng số trong train. Mô hình suy luận từ văn bản và ảnh và dùng ngưỡng chung đã học.

### E. Cổng quyết định và đầu ra

| Cổng | Điều kiện để đi tiếp |
| --- | --- |
| Qua pilot | Chạy đủ ID và tái lập được dự đoán. Đề xuất đưa vào vòng xác nhận nếu Macro-F1 selection tăng từ 0,5 điểm phần trăm, hoặc F1 misleading tăng từ 2 điểm trong khi Macro-F1 giảm tối đa 0,5 điểm. Các mốc này dùng để ưu tiên tài nguyên. |
| Qua xác nhận | Chạy 3 seed `42, 123, 2026` cho baseline và tối đa hai ứng viên tốt nhất nếu ngân sách cho phép. Báo trung bình ± độ lệch chuẩn, chênh lệch bootstrap theo nhóm, thời gian, VRAM và các trade-off từng nhãn. Nếu bằng chứng còn yếu, giữ cấu hình đơn giản hơn làm mốc và ghi kết quả biến thể. |
| Chấm kết quả khóa | Khóa config, checkpoint, revision, ngưỡng, score kind và các hash trước khi chấm. Xuất dự đoán đúng 7.893 ID test. Điểm v2 vòng đầu được giữ để đối chiếu. Cập nhật nhãn hoặc đổi split cần ghi phiên bản và ghi rõ ảnh hưởng đến khả năng so sánh. |

Mỗi lượt lưu `config.yaml` hoặc `config.json`, `run.json`, `metrics.json` và `predictions_validation.jsonl` có đủ ID, score, ngưỡng và nhãn dự đoán. Vòng đã khóa thêm `selection_frozen.json`, `predictions_test.jsonl`, bảng baseline–ứng viên, phân tích lỗi và lệnh suy luận. Giữ checkpoint của baseline và bản được chọn để tái lập. Lưu log theo vòng với trạng thái, thời lượng, lý do dừng và lỗi phát sinh. Báo cáo bàn giao ghi rõ cột validation selection, pseudo-test, từng nhãn và từng mức nguồn.

## Tái lập vòng đầu

Các lệnh chạy từ thư mục repo nghiên cứu. Dùng phiên bản Python của môi trường đã cài PyTorch CUDA cho lượt PhoBERT.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/prepare_type_v2.py --source ../../data_pr/labels_v2 --output data/local/type-dataset-v2
& $py scripts/run_type_v2_lexical.py --dataset-root data/local/type-dataset-v2 --output results/type-v2-round1/lexical
& $py scripts/finetune_type.py --dataset-root data/local/type-dataset-v2 --partition data/local/type-dataset-v2/validation_partition.csv --output results/type-v2-round1/phobert-focus-s42 --seed 42 --epochs 2 --length 128 --batch-size 24 --layers 4 --lr 2e-5 --weight-power 0.5 --focus-body --phobert data/local/phobert-v2 --phobert-revision 86cd7fd4c148980922ac11a2cf5e257f2ba639e1 --word-segmenter data/local/vncorenlp --device cuda
& $py scripts/score_type_v2_round.py --dataset-root data/local/type-dataset-v2 --lexical results/type-v2-round1/lexical --neural results/type-v2-round1/phobert-focus-s42 --output results/type-v2-round1/evaluation
```

Bộ scorer so baseline, biến thể lexical đã chọn, PhoBERT, bản pha theo thứ hạng và bản PhoBERT dùng ngưỡng trung vị qua 128 mẫu bootstrap nhóm calibration. Trọng số pha và ngưỡng học từ calibration. Vòng này khóa một bản được chọn ở selection và xuất dự đoán test cho baseline cùng bản khóa. Khi hai bản trùng nhau, chỉ xuất một lượt. Kết quả được lưu theo từng ID để đối chiếu lỗi.

## Kết quả vòng đầu trên 4.685 bài validation selection

| Cấu hình | Macro-F1 | F1 misleading |
| --- | ---: | ---: |
| SVM chỉ tiêu đề | 0,4327 | 0,1118 |
| SVM tiêu đề và đoạn liên quan, baseline v2 | 0,4706 | 0,1390 |
| SVM thêm đoạn cuối | 0,4728 | 0,1348 |
| Logistic Regression trực tiếp | 0,4760 | 0,1510 |
| Logistic Regression phân cấp | 0,4761 | 0,1656 |
| PhoBERT văn bản, ngưỡng F1 từ calibration | 0,5212 | 0,2184 |
| PhoBERT và logistic phân cấp, pha theo thứ hạng | 0,5214 | 0,2006 |
| **PhoBERT văn bản, ngưỡng bootstrap** | **0,5217** | **0,2184** |

Bản chốt dùng PhoBERT-base-v2, mở 4 lớp cuối, giới hạn 128 token, đọc tiêu đề và một đoạn nội dung được chọn. Chọn checkpoint epoch 1 trong 2 epoch dựa trên calibration. Tăng chính đến từ chuyển sang PhoBERT. Hai chiến lược ngưỡng PhoBERT cách nhau khoảng 0,05 điểm phần trăm Macro-F1 trên selection và cho cùng F1 misleading.

## Kết quả vòng đầu trên 7.893 bài pseudo-test

| Cấu hình | Macro-F1 | Micro-F1 | mAP | Khớp đủ 5 nhãn | F1 misleading |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVM tiêu đề và đoạn liên quan | 0,4821 | 0,5162 | 0,4380 | 67,63% | 0,1461 |
| **PhoBERT với ngưỡng bootstrap** | **0,5212** | **0,5601** | **0,5154** | **71,09%** | **0,2099** |

Mức tăng Macro-F1 là 3,91 điểm phần trăm. Bootstrap ghép cặp theo 7.830 nhóm leakage cho CI 95% từ +2,66 đến +5,19 điểm phần trăm. Cấu hình đã được khóa trước khi chấm. Cả hai bộ dự đoán đã được kiểm tra đủ ID validation và test.

Baseline luôn dự đoán cả năm nhãn bằng 0 đạt 72,57% khớp đủ nhãn do có 5.728 bài non-clickbait, đồng thời Macro-F1 bằng 0. Vì vậy, tỷ lệ khớp đủ nhãn được đọc cùng Macro-F1 và F1 từng nhãn.

| Nhãn | F1 SVM | F1 PhoBERT | Số bài dương trên test |
| --- | ---: | ---: | ---: |
| Curiosity gap | 0,5515 | 0,5938 | 1.057 |
| Exaggeration | 0,4866 | 0,5253 | 828 |
| Emotional bait | 0,4890 | 0,5444 | 622 |
| Question-based | 0,7375 | 0,7329 | 397 |
| Misleading presentation | 0,1461 | 0,2099 | 274 |

PhoBERT giảm số báo nhầm misleading từ 259 xuống 144 và tăng số đoán đúng từ 42 lên 49. Precision là 25,39% và recall là 17,88%. Trong 144 báo nhầm, 83 bài mang nhãn tham chiếu exaggeration và 57 bài mang curiosity gap, có thể chồng lấn. Với Mức 1, mô hình bỏ sót 12/12 ca misleading. Với Mức 2 bắt được 2/81 và Mức 3 bắt được 47/181. Tổng hợp v2 cần báo hiệu quả theo mức nguồn và đi kèm số mẫu.

Tệp cấu hình đã khóa, dự đoán và bảng điểm nằm ở `results/type-v2-round1/evaluation/`. Vòng đầu dùng seed 42. Nhãn tham chiếu pseudo và cơ cấu v2 khác v1, vì vậy mức 0,5212 mô tả vòng này trên v2.

## Đối chứng hard negative 1,5 trên validation

Trong đối chứng này, loss của misleading nhân 1,5 ở bài train âm với misleading và dương với ít nhất một Type khác. Giữ seed, cửa sổ văn bản, chiều dài, batch và số epoch như PhoBERT vòng đầu. Calibration chọn checkpoint epoch 2. Trên 4.685 bài selection, Macro-F1 đạt 0,5272, tăng 0,55 điểm phần trăm so với bản khóa. CI 95% ghép cặp cho chênh lệch là −0,36 đến +1,40 điểm phần trăm. F1 misleading giảm từ 0,2184 xuống 0,2079, với precision 0,1878 và recall 0,2327.

Kết quả của đối chứng chỉ dùng validation. Bản PhoBERT với ngưỡng bootstrap vẫn là bản đã khóa và đã chấm của vòng đầu. Chi tiết đối chứng nằm trong `results/type-v2-round1/phobert-focus-hardneg15-s42/selection_comparison.json`.

## Vòng 2 trên validation

Dùng checkpoint PhoBERT vòng đầu, seed 42. Mỗi biến thể suy luận 7.893 bài validation. Chọn ngưỡng trên 3.208 bài calibration và tính điểm trên 4.685 bài selection. Nhóm bootstrap theo `leakage_group_id`.

| Cấu hình | Macro-F1 | F1 misleading |
| --- | ---: | ---: |
| Đoạn khớp tiêu đề, baseline đã khóa | 0,5217 | 0,2184 |
| Đoạn đầu | 0,5219 | 0,2154 |
| Đoạn cuối | 0,5206 | 0,2283 |
| Trung bình đoạn khớp tiêu đề và đoạn cuối | 0,5232 | 0,2159 |
| Trung bình ba cửa sổ | 0,5228 | 0,2172 |
| Max ba cửa sổ | 0,5210 | 0,2114 |
| Chỉ phối hợp đoạn cuối cho misleading | 0,5222 | 0,2214 |

Khoảng tin cậy 95% cho chênh lệch Macro-F1 của bản trung bình hai đoạn là −0,96 đến +1,25 điểm phần trăm. Thử nghiệm theo nhãn chọn 75% điểm đoạn cuối trên calibration. Trên selection có 58 TP, 307 FP và 101 FN cho misleading. Giữ baseline một cửa sổ vì gain chưa vượt ngưỡng pilot.

Phối hợp điểm của baseline và checkpoint hard negative cũng chưa cải thiện nhãn này. Trọng số chung chọn toàn bộ mô hình hard negative. Trọng số riêng từng nhãn đạt 0,5225 Macro-F1 và 0,2079 F1 misleading.

Tái lập so sánh cửa sổ bằng `scripts/compare_type_v2_windows.py --run results/type-v2-round1/phobert-focus-s42 --output results/type-v2-round2/windows-reproduction`. Artifact hiện tại nằm trong `results/type-v2-round2/windows-s42-retry/`. Điểm từ hai checkpoint nằm trong `results/type-v2-round2/blend-hardneg-s42/`.

### Phạm vi phiếu có thể dùng để thử nhãn mềm

Trong 36.834 bài train v2, 13.178 bài có đủ cặp phiếu gốc primary và blind_review. Số cặp bất đồng theo Type là 414 cho curiosity gap, 117 cho exaggeration, 126 cho emotional bait, 485 cho question-based và 308 cho misleading. Các cặp phiếu gốc tập trung không đều giữa người gán. Lượt rà Sol có 1.000 bài train riêng, với 199 bất đồng misleading. Số liệu này dùng để lập đối chứng về nhiễu nhãn. Train chỉ nhận các phiếu thuộc đúng ID train v2. Chi tiết nằm trong hai tệp coverage của vòng 2.

### Negative focusing trên validation

Đối chứng `negative_gamma=1` chạy đủ hai epoch và chọn epoch 1 bằng calibration. Với cùng quy trình bootstrap ngưỡng, Macro-F1 selection là **0,5198**, so với **0,5217** của baseline. CI 95% ghép cặp cho chênh lệch là −0,63 đến +0,35 điểm phần trăm. F1 misleading lần lượt là **0,2186** và **0,2184**. Gamma bắt thêm 2 ca dương nhưng thêm 16 báo nhầm, đưa precision từ 23,88% xuống 22,37%. Giữ weighted BCE làm đối chứng và đi tiếp bằng nhãn mềm trên phiếu bất đồng.

### Huấn luyện bằng nhãn mềm từ cặp phiếu gốc

Chỉ làm mềm quyết định Type mà hai phiếu gốc bất đồng, blend nhãn gốc với 0,5 ở trọng số 0,35. Chọn checkpoint epoch 2 qua calibration. Cùng quy trình bootstrap ngưỡng, Macro-F1 selection là **0,5276** và F1 misleading là **0,2050**. So với baseline, CI 95% của chênh lệch Macro-F1 là −0,37 đến +1,47 điểm phần trăm. Misleading bắt thêm 9 ca đúng nhưng thêm 98 báo nhầm. Giữ baseline và chuyển sang kiểm tra cách chọn đoạn.

### BM25 và độ phủ dẫn chứng

Với cùng checkpoint 128 token, BM25 đạt **0,5235** Macro-F1 selection và **0,2123** F1 misleading. CI 95% của chênh lệch Macro-F1 là −0,32 đến +0,65 điểm phần trăm. Trong 159 ca misleading dương trên selection, có 125 ca chứa nguyên văn dẫn chứng trong thân bài. Sau tách từ và cắt token, số dẫn chứng giữ được là **36/125** với cửa sổ baseline 128 token, **40/125** với baseline 192 token, **32/125** với BM25 128 token và **36/125** với BM25 192 token. Lượt 192 token dùng cùng cách chọn đoạn với baseline để kiểm tra mức tăng độ phủ có cải thiện F1 hay không.

### Chuẩn bị đối chứng ảnh

Cache SigLIP-base v2 trên train/validation có 44.727 vector 768 chiều. Đã đối chiếu hash ảnh trước khi tạo từng shard. Dùng lại 19.606 vector train và 4.254 vector validation từ cache đã khóa revision và mã hóa 17.228 ảnh train và 3.639 ảnh validation còn lại. Kiểm tra loader đúng thứ tự ID, mask và chuẩn L2. Vector được dùng lại khớp từng giá trị với nguồn. Lệnh sau tạo cache.

```powershell
& $py scripts/cache_type_features.py --dataset-root data/local/type-dataset-v2 --output data/local/type-cache --modality image --batch-size 32 --reuse-images-from ../../data_pr/dataset_v1.0 data/local/type-cache/image-cec2ede12190eccd
```

Lượt train có ảnh dùng cache `data/local/type-cache/image-2d8e5a15fac7b233` và cùng cấu hình văn bản 128 token như baseline. So hai checkpoint bằng cùng cách chọn ngưỡng trên calibration, rồi đo ảnh thật, bỏ ảnh và tráo ảnh trên cùng checkpoint đa phương thức.

### PhoBERT + SigLIP trên validation

Checkpoint ảnh + văn bản chọn epoch 2. Với bootstrap ngưỡng trên calibration, cấu hình đạt **0,5225 Macro-F1**, so với **0,5217** của PhoBERT văn bản. CI 95% chênh lệch là −0,87 đến +0,98 điểm phần trăm. F1 misleading giảm từ **0,2184 xuống 0,1916**. Hai mô hình cùng 32 TP, nhưng số FP tăng từ 102 lên 143 khi thêm ảnh. Bản có ảnh bỏ sót 5/5 ca Mức 1 và 50/50 ca Mức 2 trên selection. Giữ PhoBERT văn bản làm baseline.

Trên cùng checkpoint đa phương thức và giữ ngưỡng checkpoint cố định, Macro-F1 là 0,5220 với ảnh thật, 0,5214 khi bỏ ảnh và 0,5167 khi tráo ảnh giữa các bài selection. F1 misleading lần lượt là 0,1950, 0,1869 và 0,1836. Lượt ảnh thật tái lập dự đoán đã lưu. Mô hình phản ứng với ảnh, nhưng thử nghiệm matched text-only có F1 misleading cao hơn.

### Chẩn đoán thứ hạng misleading

Trên selection, Average Precision của baseline là 0,1292, negative focusing 0,1277, nhãn mềm 0,1256, ảnh 0,1249 và hard negative 0,1231. Khi đặt điều kiện precision ≥25% trên calibration, hard negative và nhãn mềm không có ngưỡng với recall dương. Ảnh đạt điều kiện trên calibration nhưng chỉ giữ 10/159 ca dương trên selection, so với 32/159 ở baseline. Đây là phép chẩn đoán điểm vận hành, dùng cùng các score đã lưu.

### 192 token trên cùng cửa sổ baseline

Train đủ hai epoch, giữ seed 42 và cùng cách chọn đoạn. Epoch 2 nhỉnh hơn epoch 1 trên calibration. Với bootstrap ngưỡng dùng chung, Macro-F1 selection là **0,5214** và F1 misleading **0,2127**. CI 95% của chênh lệch Macro-F1 là −1,01 đến +0,95 điểm phần trăm. Misleading có 42 TP và 194 FP so với 32 TP và 102 FP ở 128 token. Hai epoch mất 430,9 giây, so với khoảng 294–296 giây ở các đối chứng 128 token gần đây. Giữ 128 token.

Đối chứng kế tiếp dùng đầu phụ TC với trọng số 0,1, giữ đầu vào và loss Type như baseline. Trong train v2, 304/370 bài TC Inconsistent có nhãn misleading, đồng thời 937/1.278 bài misleading có TC Consistent. Dùng TC làm tín hiệu học phụ từ tiêu đề và nội dung. Đầu vào suy luận của Type chỉ gồm văn bản.

### Phối hợp điểm riêng cho misleading trên calibration

Thử logistic chỉ thay điểm misleading. Học ngưỡng từ dự đoán ngoài fold trên calibration với bốn fold theo leakage group. Tổ hợp focus, tail và BM25 đạt F1 misleading 0,2227 trên selection, với 53 TP và 264 FP. Thêm điểm mô hình nhãn mềm và mô hình ảnh đạt F1 0,2222 với 54 TP và 273 FP. Dùng cả năm điểm Type của một checkpoint đạt F1 0,2130 với 41 TP và 185 FP. Baseline có 32 TP, 102 FP và F1 0,2184. Các tổ hợp tăng recall bằng cách báo nhầm nhiều hơn. Giữ baseline và thử tín hiệu học phụ.

### Đầu phụ nhất quán tiêu đề–nội dung

Với trọng số loss TC 0,1, checkpoint epoch 2 đạt **0,5259** Macro-F1 selection và **0,1930** F1 misleading theo cùng calibration bootstrap. CI 95% cho chênh lệch Macro-F1 là −0,42 đến +1,26 điểm phần trăm. So với baseline, misleading bắt thêm 1 ca đúng và thêm 48 báo nhầm. Giữ baseline văn bản và kiểm tra backbone BamiBERT với cùng ngân sách đầu vào.

### Đối chứng backbone 128 token

BamiBERT dùng đầu vào 128 token, cùng cách chọn đoạn, batch, số lớp mở và lịch train. Trên selection, Macro-F1 **0,5176** và F1 misleading **0,1907**. CI 95% của chênh lệch Macro-F1 là −1,70 đến +0,89 điểm phần trăm. BamiBERT bắt thêm 7 ca misleading nhưng thêm 109 báo nhầm. Dựa trên điều kiện chọn vòng xác nhận, tiếp tục với PhoBERT và kiểm tra mức tăng Macro-F1 của nhãn mềm qua seed khác.

### Rerank có shortlist train ngoài fold

Gate SVM TF-IDF dùng ba fold theo nhóm trên train. Fit vectorizer riêng từng fold. Học logistic rerank từ score ngoài fold, đặc trưng đối chiếu tiêu đề–nội dung và các ca âm qua gate. Ngưỡng gate giữ 92/115 ca dương trên calibration. Trên selection, shortlist giữ 132/159 ca dương và chiếm 2.875/4.685 bài (61,4%). Rerank đạt F1 misleading **0,1786**, với 41 TP và 259 FP. Gate hiện lọc quá ít bài để đáng thêm tầng và rerank chưa cải thiện precision. Lệnh tái lập dùng `scripts/run_type_v2_misleading_reranker.py`. Bảng điểm nằm trong `results/type-v2-round4/misleading-reranker/`.

### Xác nhận nhãn mềm qua seed khác

Ở seed 123, baseline đạt **0,5208 Macro-F1** và **0,1884 F1 misleading**. Nhãn mềm đạt **0,5210 Macro-F1** và **0,1915 F1 misleading**. Chênh lệch Macro-F1 chỉ +0,02 điểm phần trăm, CI 95% từ −0,23 đến +0,34 điểm phần trăm. Mức tăng ở seed 42 nhỏ đi rõ rệt. Chạy seed 2026 với hai cấu hình để hoàn tất đối chứng.

### Ensemble nhiều seed

Trung bình xác suất của hai seed nhãn cứng (42 và 123) cho bốn Type, giữ nguyên score và ngưỡng misleading từ seed 42, đạt **0,5285 Macro-F1** và **0,2184 F1 misleading** trên selection. Chênh lệch Macro-F1 so với baseline seed 42 là +0,68 điểm phần trăm, CI 95% +0,10 đến +1,25. Thêm seed 2026 vào cùng công thức đưa Macro-F1 xuống 0,5260 và giữ F1 misleading 0,2184. Bản hai seed hiện được ưu tiên để kiểm tra tiếp vì đạt điểm cao hơn và cần hai lượt suy luận.

### Kết quả chốt đợt tối ưu trên v2

Trung bình ba seed trên selection, nhãn cứng đạt Macro-F1 **0,5221 ± 0,0016**, nhãn mềm đạt **0,5245 ± 0,0033**. F1 misleading trung bình lần lượt là **0,2006** và **0,1978**. Chọn ensemble nhãn cứng seed 42 và 123 đã kiểm tra ở trên. Bốn nhãn dùng trung bình xác suất hai checkpoint và ngưỡng riêng từ calibration. Misleading dùng nguyên điểm và ngưỡng seed 42. Khóa công thức và SHA-256 các đầu vào trước khi chấm pseudo-test v2 đã dùng ở vòng đầu.

| Tập và cấu hình | Macro-F1 | Micro-F1 | mAP | F1 misleading |
| --- | ---: | ---: | ---: | ---: |
| Selection, baseline | 0,5217 | 0,5610 | 0,5088 | 0,2184 |
| Selection, ensemble | 0,5285 | 0,5691 | 0,5149 | 0,2184 |
| Pseudo-test, baseline | 0,5212 | 0,5601 | 0,5154 | 0,2099 |
| Pseudo-test, ensemble | **0,5261** | **0,5662** | **0,5207** | **0,2099** |

Chênh lệch Macro-F1 pseudo-test là **+0,49 điểm phần trăm**, CI 95% ghép cặp theo 7.830 nhóm là **+0,11 đến +0,86** điểm phần trăm. F1 của curiosity gap tăng 0,5938 → 0,6020, exaggeration 0,5253 → 0,5297 và emotional bait 0,5444 → 0,5625. Question-based giảm 0,7329 → 0,7264. Bản ensemble cần hai lượt suy luận. Trên RTX 4050, checkpoint thứ nhất dùng 46,2 giây gồm lần đầu chuẩn bị token cho cả tập. Checkpoint thứ hai dùng thêm 14,6 giây khi token đã có trong bộ nhớ.

Đã xác minh đủ 7.893 ID đúng thứ tự cho mỗi cấu hình trên validation và pseudo-test. Quyết định baseline pseudo-test khớp từng nhãn với lần chạy vòng đầu. Toàn bộ điểm, ngưỡng và dự đoán misleading của hai cấu hình khớp nhau trên cả hai tập. Kết quả vẫn dùng pseudo-label của v2. Dữ liệu đánh giá mới có phân xử sẽ đo được độ khái quát độc lập và làm rõ các ca làm nhiễu nhãn misleading.

Receipt, dự đoán và metrics nằm trong `results/type-v2-round4/selected-hard-ensemble/`. Tái chấm công thức đã khóa bằng:

```powershell
& $py scripts/score_type_v2_seed_ensemble_test.py evaluate --receipt results/type-v2-round4/selected-hard-ensemble/frozen.json --output results/type-v2-round4/reproduction
```
