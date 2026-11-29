"""T2.2 / T2.3 / T2.4 / T2.6 – Fine-tune encoder cho phân loại 5 loại clickbait.

Chọn epoch tốt nhất theo val mAP (không phụ thuộc ngưỡng), rồi dự đoán test bằng trạng thái đó.
Kết quả: <out-dir>/runs/<exp_id>_s<seed>/{probs_val,probs_test}.csv, metrics.json, config.yaml
và thêm một dòng vào <out-dir>/results.csv.

Ví dụ (Kaggle):
  python -m src.type_classification.transformer.train --config configs/type_classification/t2_2_phobert.yaml \
      --data /kaggle/working/type_data_seg.parquet --out-dir /kaggle/working/type_clf --seed 42
Chạy thử nhanh: thêm --limit 64 --epochs 1
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.type_classification.labels import TYPE_LABELS
from src.type_classification.metrics import multilabel_report

from .losses import build_loss
from .model import TypeClassifier
from .run_utils import finish_run, label_arrays, load_config, set_seed, take_limit
from .text import build_text_pairs


def uses_segmentation(cfg: dict) -> bool:
    """PhoBERT cần tách từ; encoder khác thì không. Có thể ép bằng khoá 'segment' trong config."""
    return bool(cfg.get("segment", "phobert" in cfg["encoder"].lower()))


def encode(tokenizer, frame: pd.DataFrame, cfg: dict) -> list[list[int]]:
    text_a, text_b = build_text_pairs(frame, cfg["input"], uses_segmentation(cfg))
    # truncation=True = longest_first: cắt phần dài hơn (nội dung) trước, giữ nguyên tiêu đề.
    # Tokenizer chậm in cảnh báo "overflowing tokens" cho TỪNG cặp bị cắt (~80% bài) -> tắt tạm.
    from transformers.utils import logging as hf_logging

    old = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        enc = tokenizer(text_a, text_b, truncation=True, max_length=int(cfg["max_length"]))
    finally:
        hf_logging.set_verbosity(old)
    return enc["input_ids"]


class TypeDataset(Dataset):
    def __init__(self, ids: list[list[int]], y: np.ndarray, mask: np.ndarray):
        self.ids, self.y, self.mask = ids, np.nan_to_num(y, nan=0.0), mask

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.y[i], self.mask[i]


def make_collate(pad_id: int):
    def collate(batch):
        longest = max(len(ids) for ids, _, _ in batch)
        input_ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch), longest), dtype=torch.long)
        for row, (ids, _, _) in enumerate(batch):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            attention[row, : len(ids)] = 1
        y = torch.tensor(np.stack([b[1] for b in batch]), dtype=torch.float32)
        m = torch.tensor(np.stack([b[2] for b in batch]), dtype=torch.float32)
        return input_ids, attention, y, m

    return collate


@torch.no_grad()
def predict(
    model, ids: list[list[int]], pad_id: int, device, batch_size: int, use_amp: bool
) -> np.ndarray:
    """Xác suất (n, K). Sắp theo độ dài để đỡ padding, rồi trả về đúng thứ tự gốc."""
    model.eval()
    order = np.argsort([len(x) for x in ids])
    k = len(TYPE_LABELS)
    dummy = np.zeros((len(ids), k), dtype="float32")
    loader = DataLoader(
        TypeDataset([ids[i] for i in order], dummy, dummy),
        batch_size=batch_size,
        collate_fn=make_collate(pad_id),
    )
    chunks = []
    for input_ids, attention, _, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids.to(device), attention.to(device))
        chunks.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs = np.concatenate(chunks)
    out = np.empty_like(probs)
    out[order] = probs
    return out


def train_pos_weight(train: pd.DataFrame) -> list[float]:
    y, mask = label_arrays(train)
    pos = np.nansum(y, axis=0)
    known = mask.sum(axis=0)
    return ((known - pos) / np.maximum(pos, 1)).tolist()


def build_optimizer(model: TypeClassifier, cfg: dict) -> torch.optim.Optimizer:
    lr, head_lr, wd = (
        float(cfg["lr"]),
        float(cfg.get("head_lr", cfg["lr"])),
        float(cfg.get("weight_decay", 0.01)),
    )
    groups = {"enc_decay": [], "enc_no_decay": [], "head": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not name.startswith("encoder."):
            groups["head"].append(param)
        elif name.endswith("bias") or "LayerNorm" in name or "layer_norm" in name:
            groups["enc_no_decay"].append(param)
        else:
            groups["enc_decay"].append(param)
    return torch.optim.AdamW(
        [
            {"params": groups["enc_decay"], "lr": lr, "weight_decay": wd},
            {"params": groups["enc_no_decay"], "lr": lr, "weight_decay": 0.0},
            {"params": groups["head"], "lr": head_lr, "weight_decay": wd},
        ]
    )


def linear_warmup(optimizer, total_steps: int, warmup_ratio: float):
    warmup = max(1, int(total_steps * warmup_ratio))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path, help="type_data(_seg).parquet")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, help="Chạy thử: số dòng tối đa mỗi split")
    parser.add_argument("--epochs", type=int, help="Ghi đè số epoch trong config")
    parser.add_argument("--encoder", help="Ghi đè encoder trong config")
    parser.add_argument("--input", choices=["title", "full"], help="Ghi đè input trong config")
    parser.add_argument(
        "--exp-id", help="Đặt tên thí nghiệm khác (nên dùng khi ghi đè encoder/input)"
    )
    parser.add_argument("--save-model", action="store_true", help="Lưu trọng số tốt nhất (~0,5 GB)")
    args = parser.parse_args(argv)

    cfg = load_config(
        args.config,
        {
            "epochs": args.epochs,
            "encoder": args.encoder,
            "input": args.input,
            "exp_id": args.exp_id,
        },
    )
    if args.limit:
        cfg["exp_id"] = f"smoke_{cfg['exp_id']}"
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and bool(cfg.get("fp16", True))
    print(f"Thiết bị: {device} | AMP: {use_amp} | config: {cfg}")

    frame = take_limit(pd.read_parquet(args.data), args.limit, args.seed)
    splits = {
        name: frame[frame["split"] == name].reset_index(drop=True)
        for name in ("train", "validation", "test")
    }

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["encoder"])
    pad_id = tokenizer.pad_token_id
    t0 = time.time()
    ids = {name: encode(tokenizer, part, cfg) for name, part in splits.items()}
    lens = np.array([len(x) for x in ids["train"]])
    print(
        f"Tokenize xong ({time.time() - t0:.0f}s). Độ dài train: median={np.median(lens):.0f}, "
        f"chạm max_length={np.mean(lens >= int(cfg['max_length'])):.1%}"
    )

    y_train, m_train = label_arrays(splits["train"])
    y_val, _ = label_arrays(splits["validation"])
    loader = DataLoader(
        TypeDataset(ids["train"], y_train, m_train),
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        collate_fn=make_collate(pad_id),
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = TypeClassifier(
        cfg["encoder"],
        len(TYPE_LABELS),
        cfg.get("pooling", "cls"),
        float(cfg.get("dropout", 0.1)),
        bool(cfg.get("freeze_encoder", False)),
    ).to(device)
    loss_fn = build_loss(cfg.get("loss") or {"name": "bce"}, train_pos_weight(splits["train"])).to(
        device
    )
    optimizer = build_optimizer(model, cfg)
    accum = int(cfg.get("grad_accum", 1))
    epochs = int(cfg["epochs"])
    total_steps = math.ceil(len(loader) / accum) * epochs
    scheduler = linear_warmup(optimizer, total_steps, float(cfg.get("warmup_ratio", 0.1)))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    eval_bs = int(cfg.get("eval_batch_size", 64))

    best = {"score": -1.0, "epoch": 0, "state": None, "p_val": None}
    patience, bad_epochs, history = int(cfg.get("patience", 2)), 0, []
    t_train = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, n_batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, (input_ids, attention, y, m) in enumerate(loader, start=1):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids.to(device), attention.to(device))
            loss = loss_fn(logits, y.to(device), m.to(device))
            scaler.scale(loss / accum).backward()
            if step % accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg.get("max_grad_norm", 1.0))
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running += loss.item()
            n_batches += 1

        p_val = predict(model, ids["validation"], pad_id, device, eval_bs, use_amp)
        rep = multilabel_report(y_val, p_val, 0.5)
        score = float(
            np.nan_to_num(rep["mAP"], nan=0.0)
        )  # NaN khi val không có mẫu dương (chạy thử)
        history.append(
            {
                "epoch": epoch,
                "train_loss": running / max(1, n_batches),
                "val_mAP": score,
                "val_macro_f1@0.5": rep["macro_f1"],
                "val_micro_f1@0.5": rep["micro_f1"],
            }
        )
        print(
            f"epoch {epoch}: loss={history[-1]['train_loss']:.4f} val mAP={score:.4f} "
            f"macroF1@0.5={rep['macro_f1']:.4f} ({time.time() - t_train:.0f}s)"
        )
        if score > best["score"]:
            best = {
                "score": score,
                "epoch": epoch,
                "p_val": p_val,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Dừng sớm sau epoch {epoch}")
                break

    train_seconds = time.time() - t_train
    model.load_state_dict(best["state"])
    p_test = predict(model, ids["test"], pad_id, device, eval_bs, use_amp)
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    finish_run(
        cfg,
        args.seed,
        args.out_dir,
        splits["validation"],
        best["p_val"],
        splits["test"],
        p_test,
        {
            "method": "finetune",
            "best_epoch": best["epoch"],
            "train_seconds": round(train_seconds),
            "peak_gpu_gb": round(peak_mem, 2),
            "history": history,
        },
    )
    if args.save_model:
        path = args.out_dir / "runs" / f"{cfg['exp_id']}_s{args.seed}" / "model.pt"
        torch.save(best["state"], path)
        print(f"Đã lưu trọng số: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
