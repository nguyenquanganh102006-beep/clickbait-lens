"""T2.1 – Encoder đóng băng + MLP.

1) Tính embedding (CLS và mean) một lần cho mọi bài, lưu ở <out-dir>/emb/*.npz (dùng lại cho mọi seed).
2) Train MLP trên embedding, chọn epoch theo val mAP, dự đoán test.

Ví dụ (Kaggle):
  python -m src.type_classification.transformer.frozen_mlp --config configs/type_classification/t2_1_phobert.yaml \
      --data /kaggle/working/type_data_seg.parquet --out-dir /kaggle/working/type_clf
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.type_classification.labels import TYPE_LABELS
from src.type_classification.metrics import multilabel_report

from .losses import build_loss
from .model import MLPHead, pool
from .run_utils import finish_run, label_arrays, load_config, set_seed, take_limit
from .train import encode, make_collate, uses_segmentation


@torch.no_grad()
def compute_embeddings(
    frame: pd.DataFrame, cfg: dict, device, batch_size: int = 64
) -> dict[str, np.ndarray]:
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["encoder"])
    encoder = AutoModel.from_pretrained(cfg["encoder"]).to(device).eval()
    ids = encode(tokenizer, frame, cfg)
    order = np.argsort([len(x) for x in ids])
    collate = make_collate(tokenizer.pad_token_id)
    dummy = np.zeros(len(TYPE_LABELS), dtype="float32")
    use_amp = device.type == "cuda"
    cls_parts, mean_parts = [], []
    for start in range(0, len(order), batch_size):
        batch = [(ids[i], dummy, dummy) for i in order[start : start + batch_size]]
        input_ids, attention, _, _ = collate(batch)
        input_ids, attention = input_ids.to(device), attention.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            hidden = encoder(input_ids=input_ids, attention_mask=attention).last_hidden_state
        cls_parts.append(pool(hidden, attention, "cls").float().cpu().numpy())
        mean_parts.append(pool(hidden, attention, "mean").float().cpu().numpy())
    out = {}
    for name, parts in (("cls", cls_parts), ("mean", mean_parts)):
        arr = np.concatenate(parts)
        restored = np.empty_like(arr)
        restored[order] = arr
        out[name] = restored
    return out


def cached_embeddings(
    frame: pd.DataFrame, cfg: dict, out_dir: Path, device
) -> dict[str, np.ndarray]:
    slug = re.sub(r"[^A-Za-z0-9]+", "-", cfg["encoder"]).strip("-")
    path = out_dir / "emb" / f"{slug}_{cfg['input']}_{cfg['max_length']}_n{len(frame)}.npz"
    if path.is_file():
        data = np.load(path, allow_pickle=False)
        if list(data["article_id"]) == frame["article_id"].tolist():
            print(f"Dùng embedding đã lưu: {path}")
            return {"cls": data["cls"], "mean": data["mean"]}
    t0 = time.time()
    emb = compute_embeddings(frame, cfg, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, article_id=frame["article_id"].to_numpy(dtype=str), **emb)
    print(f"Tính embedding xong ({time.time() - t0:.0f}s): {path}")
    return emb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--encoder")
    parser.add_argument("--input", choices=["title", "full"])
    parser.add_argument("--exp-id")
    args = parser.parse_args(argv)

    cfg = load_config(
        args.config, {"encoder": args.encoder, "input": args.input, "exp_id": args.exp_id}
    )
    if args.limit:
        cfg["exp_id"] = f"smoke_{cfg['exp_id']}"
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị: {device} | tách từ: {uses_segmentation(cfg)} | config: {cfg}")

    frame = take_limit(pd.read_parquet(args.data), args.limit, args.seed).reset_index(drop=True)
    emb = cached_embeddings(frame, cfg, args.out_dir, device)[cfg.get("pooling", "mean")]

    mlp_cfg = cfg.get("mlp", {})
    idx = {
        s: np.flatnonzero(frame["split"].to_numpy() == s) for s in ("train", "validation", "test")
    }
    x = {s: torch.tensor(emb[i], dtype=torch.float32, device=device) for s, i in idx.items()}
    y_train, m_train = label_arrays(frame.iloc[idx["train"]])
    y_val, _ = label_arrays(frame.iloc[idx["validation"]])
    yt = torch.tensor(np.nan_to_num(y_train), device=device)
    mt = torch.tensor(m_train, device=device)

    pos = np.nansum(y_train, 0)
    pos_weight = ((m_train.sum(0) - pos) / np.maximum(pos, 1)).tolist()
    loss_fn = build_loss(cfg.get("loss") or {"name": "bce"}, pos_weight).to(device)
    head = MLPHead(
        emb.shape[1],
        len(TYPE_LABELS),
        int(mlp_cfg.get("hidden", 512)),
        float(mlp_cfg.get("dropout", 0.2)),
    ).to(device)
    opt = torch.optim.AdamW(
        head.parameters(),
        lr=float(mlp_cfg.get("lr", 1e-3)),
        weight_decay=float(mlp_cfg.get("weight_decay", 0.01)),
    )
    bs, epochs, patience = (
        int(mlp_cfg.get("batch_size", 256)),
        int(mlp_cfg.get("epochs", 100)),
        int(mlp_cfg.get("patience", 8)),
    )
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    def probs_of(split: str) -> np.ndarray:
        head.eval()
        with torch.no_grad():
            return torch.sigmoid(head(x[split])).cpu().numpy()

    best = {"score": -1.0, "epoch": 0, "state": None}
    bad, history, t0 = 0, [], time.time()
    for epoch in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(yt), generator=gen).to(device)
        total = 0.0
        for start in range(0, len(perm), bs):
            b = perm[start : start + bs]
            loss = loss_fn(head(x["train"][b]), yt[b], mt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        rep = multilabel_report(y_val, probs_of("validation"), 0.5)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / len(perm),
                "val_mAP": rep["mAP"],
                "val_macro_f1@0.5": rep["macro_f1"],
            }
        )
        score = float(np.nan_to_num(rep["mAP"], nan=0.0))
        if score > best["score"]:
            best = {
                "score": score,
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in head.state_dict().items()},
            }
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    print(f"MLP: epoch tốt nhất {best['epoch']} / {len(history)}, val mAP={best['score']:.4f}")
    head.load_state_dict(best["state"])
    finish_run(
        cfg,
        args.seed,
        args.out_dir,
        frame.iloc[idx["validation"]].reset_index(drop=True),
        probs_of("validation"),
        frame.iloc[idx["test"]].reset_index(drop=True),
        probs_of("test"),
        {
            "method": "frozen_mlp",
            "pooling": cfg.get("pooling", "mean"),
            "best_epoch": best["epoch"],
            "train_seconds": round(time.time() - t0),
            "history": history,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
