"""Build the comparison only after all expected pseudo-test runs are available."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.common.dataset import file_sha256, read_csv


TRANSFORMERS = {
    "type-finetune-phobert-image-s42": "PhoBERT + SigLIP, nhãn gốc",
    "type-finetune-phobert-votes-s42": "PhoBERT + SigLIP, nhãn mềm",
    "type-finetune-phobert-evidence-s42": "PhoBERT + SigLIP, thêm dẫn chứng trong train",
    "type-evidence-mil-control-s42": "PhoBERT, đối chứng một cửa sổ",
    "type-evidence-mil-passage-s42": "PhoBERT, ba đoạn và loss dẫn chứng",
    "type-finetune-phobert-title-s42": "PhoBERT, chỉ tiêu đề",
    "type-finetune-phobert-subtype-s42": "PhoBERT + SigLIP, học thêm subtype",
    "type-finetune-phobert-image-focusneg-s42": "PhoBERT + SigLIP, giảm trọng số mẫu âm dễ",
    "type-finetune-phobert-s42": "PhoBERT văn bản, mở bốn lớp",
    "type-finetune-phobert-deep-s123": "PhoBERT văn bản, mở 12 lớp",
    "type-finetune-phobert-hardneg-1": "PhoBERT, đối chứng hard negative",
    "type-finetune-phobert-hardneg-3": "PhoBERT, hard negative hệ số 3",
    "type-finetune-e5-s42": "E5-small, fine-tune",
    "type-finetune-e5-focus-s42": "E5-small, chọn đoạn và giảm trọng số mẫu âm dễ",
    "type-finetune-e5-tc-s42": "E5-small, học thêm nhất quán tiêu đề–nội dung",
    "type-finetune-bamibert-image-s42": "BamiBERT + SigLIP, 384 token",
    "type-finetune-mdeberta-nli-s42": "mDeBERTa MNLI/XNLI, fine-tune",
}
BASELINES = {
    "type-vote-blend-v1": "**Bản đã chốt · PhoBERT + SigLIP, pha nhãn gốc và nhãn mềm 50/50**",
    "type-blend-phobert-v1": "PhoBERT + MLP/TF-IDF, ensemble văn bản",
    "type-macro-f1-opt-v1": "E5 MLP + TF-IDF, ensemble gốc",
    "type-macro-f1-softloss": "E5 MLP, BCE cộng soft macro-F1",
    "type-lexical-context-v1": "Linear SVM, TF-IDF và đặc trưng bề mặt",
    "type-trees-v1": "ExtraTrees trên embedding",
    "type-knn-e5-v1": "E5 k-NN",
}
ADVANCED = {
    "T3.1c": "MLP văn bản",
    "T3.4b": "Attention đa phương thức theo nhãn",
    "T3.5": "Học chung Detection và Type",
    "T3.6": "Học chung và thêm ràng buộc logic",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value):
    return "—" if value is None else f"{value:.4f}".replace(".", ",")


def run(args):
    root, results = args.dataset_root, args.results
    split = root / "split_assignments.csv"
    split_hash = file_sha256(split)
    counts = Counter(r["split"] for r in read_csv(split))
    if counts != {"train": 19629, "validation": 4206, "test": 4207}:
        raise ValueError(f"Unexpected split counts: {counts}")
    ids = [r["article_id"] for r in read_csv(root / "splits/test.csv")]
    scores = []
    for directory, models in (("transformers", TRANSFORMERS), ("baselines", BASELINES)):
        for name, title in models.items():
            folder = results / directory / name
            metric = read(folder / "metrics.json")
            if (
                metric["split_sha256"] != split_hash
                or metric["rows"] != len(ids)
                or metric["label_origin"] != "pseudo"
            ):
                raise ValueError(f"Invalid test scope for {name}")
            with np.load(folder / "predictions.npz") as p:
                if p["ids"].tolist() != ids:
                    raise ValueError(f"Invalid test IDs for {name}")
            scores.append(
                (
                    title,
                    metric.get("validation_selection_macro_f1"),
                    metric["macro_f1"],
                    metric["micro_f1"],
                    metric["exact_match"],
                )
            )
    advanced = read(results / "baselines/advanced/metrics.json")
    for member in advanced["runs"]:
        path = results / "baselines/advanced" / (member["run_id"] + ".jsonl")
        predictions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if ids != [r["article_id"] for r in predictions] or any(
            r["split"] != "test" or r["label_origin"] != "pseudo" for r in predictions
        ):
            raise ValueError(f"Invalid test IDs in {path}")
    for key, label in ADVANCED.items():
        record = advanced["across_seeds"][key]
        if len(record["seeds"]) != 3:
            raise ValueError(f"Expected three seeds for {key}")
        m = record["validation_thresholds"]
        scores.append(
            (
                f"{key} · {label}, trung bình ba seed",
                None,
                m["macro_f1"]["mean"],
                m["micro_f1"]["mean"],
                m["exact_match"]["mean"],
            )
        )
    lead = read(results / "baselines/type-vote-blend-v1/metrics.json")
    previous = read(results.parent / "type-evidence-round-pseudo-test/metrics.json")
    if abs(lead["macro_f1"] - previous["macro_f1"]) > 1e-12:
        raise ValueError("Replayed locked ensemble does not reproduce its earlier test score")

    lines = [
        "# So sánh mô hình Type trên cùng pseudo-test",
        "",
        "Dataset v1.0 có 19.629 bài train, 4.206 bài validation và 4.207 bài test. Validation gồm 1.728 bài calibration và 2.478 bài selection trong vòng tối ưu. Tất cả hàng dưới đây dùng cùng 4.207 ID test với nhãn AI tham chiếu.",
        "",
        "Các lượt dùng checkpoint đã có và ngưỡng đã chọn trên validation. Kết quả test trình bày để đối chiếu. Bản chốt vẫn theo lựa chọn trên validation. Dấu — nghĩa là cấu hình cũ không có số liệu trên đúng validation selection này.",
        "",
        "| Mô hình và phương pháp | Macro-F1 validation selection | Macro-F1 pseudo-test | Micro-F1 pseudo-test | Khớp đủ 5 nhãn |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for title, val, macro, micro, exact in sorted(scores, key=lambda row: -row[2]):
        percent = f"{100 * exact:.2f}%".replace(".", ",")
        lines.append(f"| {title} | {number(val)} | {number(macro)} | {number(micro)} | {percent} |")
    lines.extend(
        [
            "",
            "Qwen3-VL được đánh giá riêng trong pilot 120 bài calibration có nhiều ca khó. Bảng này so các mô hình đã có cấu hình để chấm toàn test.",
            "",
        ]
    )
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(scores)} comparison rows: {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset-root", "results", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
