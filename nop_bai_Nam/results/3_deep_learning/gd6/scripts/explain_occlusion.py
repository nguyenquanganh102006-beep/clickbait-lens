"""Explainability cho PhoBERT phan loai kieu clickbait (t2_2_phobert_s42) bang occlusion.

Chay tren server H100 / Kaggle, trong thu muc co src/type_classification/ (giai nen tu type_code.zip):

    python explain_occlusion.py --data type_data_seg.parquet --ckpt model.zip --out explain_out --limit 2000

Phuong phap
- Occlusion (leave-one-word-out) tren TIEU DE: bo tung tu (token pyvi) khoi tieu de, giu nguyen phan noi dung,
  do muc giam xac suat cua tung nhan. delta > 0 = tu do day xac suat nhan len.
- Ablation: bo ca tieu de / bo ca noi dung, do xac suat va macro-F1 thay doi the nao.
Khong can cai them package ngoai torch + transformers + pandas + matplotlib (da co trong env train).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys

TYPE_LABELS = ("curiosity_gap", "exaggeration", "emotional_bait", "question_based", "misleading_presentation")
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

THR = np.array([0.30, 0.25, 0.38, 0.44, 0.13])  # nguong rieng cua t2_2_phobert_s42 (metrics.json)
ENCODER, MAX_LEN = "vinai/phobert-base-v2", 256


def macro_f1(Y, P, thr):
    pred = P >= thr
    f = []
    for j in range(Y.shape[1]):
        tp = (pred[:, j] & (Y[:, j] == 1)).sum()
        fp = (pred[:, j] & (Y[:, j] == 0)).sum()
        fn = (~pred[:, j] & (Y[:, j] == 1)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f)), f


@torch.no_grad()
def predict(model, tok, pairs, device, bs=256):
    """pairs: list[(text_a, text_b|None)] -> (n, K) xac suat."""
    out = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        ids = [tok(a, b, truncation=True, max_length=MAX_LEN)["input_ids"] if b else
               tok(a, truncation=True, max_length=MAX_LEN)["input_ids"] for a, b in chunk]
        L = max(len(x) for x in ids)
        x = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
        m = torch.zeros((len(ids), L), dtype=torch.long)
        for r, s in enumerate(ids):
            x[r, :len(s)] = torch.tensor(s)
            m[r, :len(s)] = 1
        with torch.autocast(device.type, dtype=AMP_DTYPE, enabled=device.type == "cuda"):
            logits = model(x.to(device), m.to(device))
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="type_data_seg.parquet (da tach tu pyvi)")
    ap.add_argument("--ckpt", required=True, type=Path, help="model.zip / t2_2_phobert_s42.pt")
    ap.add_argument("--out", default=Path("explain_out"), type=Path)
    ap.add_argument("--limit", default=2000, type=int, help="so bai test lay mau (0 = toan bo)")
    ap.add_argument("--min-count", default=15, type=int)
    ap.add_argument("--probs", type=Path, help="runs/t2_2_phobert_s42/probs_test.csv de kiem tra checkpoint")
    ap.add_argument("--code-dir", default=Path("."), type=Path, help="thu muc chua src/ (giai nen type_code.zip)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.code_dir.resolve()))
    from src.type_classification.transformer.model import TypeClassifier
    from src.type_classification.transformer.text import build_text_pairs, segment_frame
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER)
    model = TypeClassifier(ENCODER, n_labels=len(TYPE_LABELS), pooling="cls", dropout=0.1)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.to(device).eval()

    df = pd.read_parquet(args.data)
    df = df[df["split"] == "test"].reset_index(drop=True)
    if args.limit and args.limit < len(df):
        df = df.sample(args.limit, random_state=0).reset_index(drop=True)
    if "title_seg" not in df.columns:  # type_data.parquet chua tach tu -> tach rieng cac bai da chon (can pyvi)
        df = segment_frame(df)
    ycols = [f"type_{l}" for l in TYPE_LABELS]
    Y = df[ycols].fillna(0).to_numpy(int)
    titles, contents = build_text_pairs(df, "full", segmented=True)
    print(f"{len(df)} bai test, device={device}")

    # 1) Du doan goc + ablation
    P = predict(model, tok, list(zip(titles, contents)), device)
    if args.probs and args.probs.is_file():  # kiem tra nap dung checkpoint
        ref = pd.read_csv(args.probs).set_index("article_id").loc[df["article_id"], [f"p_{l}" for l in TYPE_LABELS]]
        diff = np.abs(ref.to_numpy() - P).max()
        print(f"chenh lech toi da so voi probs_test.csv: {diff:.4f} (nen < 0.02)")
    P_no_title = predict(model, tok, [("", b) for b in contents], device)
    P_no_content = predict(model, tok, [(a, None) for a in titles], device)
    rows = []
    for name, PP in [("day_du", P), ("bo_tieu_de", P_no_title), ("bo_noi_dung", P_no_content)]:
        mf, per = macro_f1(Y, PP, THR)
        rows.append({"dau_vao": name, "macro_F1": mf, **{f"F1_{l}": v for l, v in zip(TYPE_LABELS, per)},
                     **{f"p_tb_{l}": v for l, v in zip(TYPE_LABELS, PP.mean(0))}})
    pd.DataFrame(rows).round(4).to_csv(args.out / "ablation_tieu_de_noi_dung.csv", index=False)
    print(pd.DataFrame(rows).round(3)[["dau_vao", "macro_F1"]].to_string(index=False))

    # 2) Occlusion tung tu trong tieu de
    pairs, owner = [], []
    words_of = [t.split() for t in titles]
    for i, ws in enumerate(words_of):
        for k in range(len(ws)):
            pairs.append((" ".join(ws[:k] + ws[k + 1:]), contents[i]))
            owner.append((i, k))
    print(f"occlusion: {len(pairs)} bien the")
    Pocc = predict(model, tok, pairs, device)
    rec = []
    for (i, k), p in zip(owner, Pocc):
        d = P[i] - p  # > 0: bo tu nay thi xac suat giam -> tu day nhan len
        rec.append({"row": i, "pos": k, "word": words_of[i][k].lower(),
                    **{f"d_{l}": d[j] for j, l in enumerate(TYPE_LABELS)}})
    occ = pd.DataFrame(rec)
    occ.insert(0, "article_id", df["article_id"].values[occ["row"]])
    occ.round(5).to_csv(args.out / "occlusion_tung_tu.csv.gz", index=False)

    # 2a) Global: trung binh delta theo tu (chi tinh tren bai mo hinh du doan co nhan do)
    g = []
    pred = P >= THR
    for j, l in enumerate(TYPE_LABELS):
        sub = occ[pred[occ["row"], j]]
        agg = sub.groupby("word")[f"d_{l}"].agg(["mean", "count"])
        agg = agg[agg["count"] >= args.min_count]
        for w, r in agg.sort_values("mean", ascending=False).head(25).iterrows():
            g.append({"label": l, "word": w, "so_lan": int(r["count"]), "delta_tb": r["mean"]})
    glob = pd.DataFrame(g).round(4)
    glob.to_csv(args.out / "occlusion_tu_quan_trong_global.csv", index=False)

    # 2b) Local: vi du TP / FN / FP cho tung nhan, kem 5 tu anh huong nhat
    loc = []
    for j, l in enumerate(TYPE_LABELS):
        kinds = {"TP": np.where(pred[:, j] & (Y[:, j] == 1))[0],
                 "FN": np.where(~pred[:, j] & (Y[:, j] == 1))[0],
                 "FP": np.where(pred[:, j] & (Y[:, j] == 0))[0]}
        for kind, idx in kinds.items():
            idx = idx[np.argsort(-np.abs(P[idx, j] - THR[j]))][:5]  # chac chan nhat / sai nang nhat
            for i in idx:
                s = occ[occ["row"] == i].sort_values(f"d_{l}", ascending=False).head(5)
                loc.append({"label": l, "loai": kind, "article_id": df["article_id"][i], "p": round(P[i, j], 3),
                            "tieu_de": df["title"][i],
                            "tu_day_len": ", ".join(f"{w} ({d:+.2f})" for w, d in zip(s["word"], s[f"d_{l}"]))})
    pd.DataFrame(loc).to_csv(args.out / "occlusion_vi_du.csv", index=False)

    # 3) Hinh: top 10 tu moi nhan
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    for ax, l in zip(axes, TYPE_LABELS):
        s = glob[glob["label"] == l].head(10)[::-1]
        ax.barh(s["word"].str.replace("_", " "), s["delta_tb"], color="#3b6ea5")
        ax.set_title(l, fontsize=11)
        ax.set_xlabel("Giảm xác suất khi bỏ từ")
    fig.suptitle("Occlusion trên tiêu đề – PhoBERT t2_2_s42 (bài được dự đoán có nhãn)")
    fig.tight_layout()
    fig.savefig(args.out / "fig_occlusion_top_words.png", dpi=150)
    json.dump({"n_bai": len(df), "n_bien_the": len(pairs), "thr": THR.tolist()},
              open(args.out / "info.json", "w"), indent=2)
    print("xong ->", args.out)


if __name__ == "__main__":
    main()
