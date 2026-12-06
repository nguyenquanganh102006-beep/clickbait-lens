# So sánh mô hình Type trên cùng pseudo-test

Dataset v1.0 có 19.629 bài train, 4.206 bài validation và 4.207 bài test. Validation gồm 1.728 bài calibration và 2.478 bài selection trong vòng tối ưu. Tất cả hàng dưới đây dùng cùng 4.207 ID test với nhãn AI tham chiếu.

Các lượt dùng checkpoint đã có và ngưỡng đã chọn trên validation. Kết quả test trình bày để đối chiếu. Bản chốt vẫn theo lựa chọn trên validation. Dấu — nghĩa là cấu hình cũ không có số liệu trên đúng validation selection này.

| Mô hình và phương pháp | Macro-F1 validation selection | Macro-F1 pseudo-test | Micro-F1 pseudo-test | Khớp đủ 5 nhãn |
| --- | ---: | ---: | ---: | ---: |
| PhoBERT văn bản, mở bốn lớp | 0,5234 | 0,5499 | 0,5713 | 58,64% |
| PhoBERT + SigLIP, nhãn mềm | 0,5328 | 0,5464 | 0,5685 | 58,47% |
| **Bản đã chốt · PhoBERT + SigLIP, pha nhãn gốc và nhãn mềm 50/50** | 0,5372 | 0,5464 | 0,5696 | 59,38% |
| PhoBERT, đối chứng một cửa sổ | 0,5309 | 0,5458 | 0,5755 | 59,45% |
| PhoBERT + SigLIP, nhãn gốc | 0,5320 | 0,5437 | 0,5654 | 59,42% |
| PhoBERT + SigLIP, thêm dẫn chứng trong train | 0,5321 | 0,5434 | 0,5657 | 58,26% |
| PhoBERT + SigLIP, học thêm subtype | 0,5197 | 0,5403 | 0,5635 | 59,73% |
| PhoBERT + MLP/TF-IDF, ensemble văn bản | 0,5316 | 0,5374 | 0,5711 | 59,76% |
| PhoBERT + SigLIP, giảm trọng số mẫu âm dễ | 0,5184 | 0,5362 | 0,5599 | 59,42% |
| PhoBERT, hard negative hệ số 3 | 0,5099 | 0,5359 | 0,5558 | 60,02% |
| PhoBERT văn bản, mở 12 lớp | 0,5252 | 0,5346 | 0,5513 | 59,45% |
| PhoBERT, chỉ tiêu đề | 0,5220 | 0,5327 | 0,5728 | 59,76% |
| PhoBERT, đối chứng hard negative | 0,5170 | 0,5303 | 0,5523 | 58,93% |
| PhoBERT, ba đoạn và loss dẫn chứng | 0,5132 | 0,5286 | 0,5615 | 58,09% |
| BamiBERT + SigLIP, 384 token | 0,5062 | 0,5265 | 0,5599 | 59,42% |
| mDeBERTa MNLI/XNLI, fine-tune | 0,4902 | 0,5206 | 0,5413 | 58,90% |
| E5-small, học thêm nhất quán tiêu đề–nội dung | 0,5069 | 0,5164 | 0,5419 | 56,74% |
| E5-small, chọn đoạn và giảm trọng số mẫu âm dễ | 0,4973 | 0,5135 | 0,5440 | 57,48% |
| E5-small, fine-tune | 0,4802 | 0,5072 | 0,5393 | 56,48% |
| E5 MLP + TF-IDF, ensemble gốc | 0,4947 | 0,5000 | 0,5353 | 54,86% |
| E5 MLP, BCE cộng soft macro-F1 | 0,4929 | 0,4966 | 0,5338 | 55,27% |
| T3.1c · MLP văn bản, trung bình ba seed | — | 0,4935 | 0,5274 | 54,48% |
| Linear SVM, TF-IDF và đặc trưng bề mặt | 0,4938 | 0,4929 | 0,5216 | 52,48% |
| T3.5 · Học chung Detection và Type, trung bình ba seed | — | 0,4815 | 0,5080 | 53,85% |
| T3.6 · Học chung và thêm ràng buộc logic, trung bình ba seed | — | 0,4785 | 0,5037 | 53,45% |
| T3.4b · Attention đa phương thức theo nhãn, trung bình ba seed | — | 0,4770 | 0,5064 | 52,13% |
| E5 k-NN | 0,4319 | 0,4269 | 0,4623 | 50,13% |
| ExtraTrees trên embedding | 0,3902 | 0,4085 | 0,4680 | 51,75% |

PhoBERT văn bản mở bốn lớp có điểm test cao nhất quan sát được. Chênh lệch Macro-F1 so với bản đã chốt là +0,0035, với khoảng bootstrap ghép cặp 95% từ −0,0071 đến +0,0133 theo 4.161 nhóm leakage. Khoảng này mang tính mô tả vì mô hình dẫn đầu được nhận diện sau khi xem bảng test.

Qwen3-VL được đánh giá riêng trong pilot 120 bài calibration có nhiều ca khó. Bảng này so các mô hình đã có cấu hình để chấm toàn test.
