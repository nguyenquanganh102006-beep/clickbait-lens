"""Bang metric day du + cross-domain + explainability theo tu (khong can model).

Chi doc file co san (probs_*.csv, metrics.json cua runs_T2 + data/input/data_v2.csv de lay nguon bao, chuyen muc).
Chay tu goc repo clickbait-lens:
    python research/type-classification/transformer/results/3_deep_learning/gd6/scripts/gd6_eval.py . research/type-classification/transformer/results/3_deep_learning/gd6
Output: danh_gia_day_du/bang1-2, cross_domain/bang3a-e, explainability/tuong_quan_tu_tieu_de.csv
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
RES = ROOT / "research/type-classification/transformer/results/3_deep_learning"
BASE = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "out_gd6"
OUT_A, OUT_B, OUT_C = BASE / "danh_gia_day_du", BASE / "cross_domain", BASE / "explainability"
for _d in (OUT_A, OUT_B, OUT_C):
    _d.mkdir(parents=True, exist_ok=True)
L = ["curiosity_gap", "exaggeration", "emotional_bait", "question_based", "misleading_presentation"]
SHORT = {"curiosity_gap": "curiosity", "exaggeration": "exagg", "emotional_bait": "emotional",
         "question_based": "question", "misleading_presentation": "misleading"}
MAIN = ["curiosity_gap", "exaggeration", "emotional_bait", "question_based", "misleading_presentation"]
MAINSTREAM = {"vnexpress.net", "tuoitre.vn", "znews.vn", "dantri.com.vn", "thanhnien.vn",
              "tienphong.vn", "vietnamnet.vn", "nhandan.vn", "baochinhphu.vn"}


def ap(y, s):
    n = y.sum()
    if n == 0:
        return np.nan
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    idx = np.r_[np.where(np.diff(s))[0], len(y) - 1]
    tp = np.cumsum(y)[idx]
    prec = tp / (idx + 1)
    rec = tp / n
    return float(np.sum((rec - np.r_[0, rec[:-1]]) * prec))


def report(Y, P, thr):
    pred = (P >= thr).astype(int)
    tp = ((Y == 1) & (pred == 1)).sum(0)
    fp = ((Y == 0) & (pred == 1)).sum(0)
    fn = ((Y == 1) & (pred == 0)).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
    T, FP, FN = tp.sum(), fp.sum(), fn.sum()
    mp, mr = T / max(T + FP, 1), T / max(T + FN, 1)
    aps = np.array([ap(Y[:, j], P[:, j]) for j in range(Y.shape[1])])
    return dict(
        macro_P=p.mean(), macro_R=r.mean(), macro_F1=f.mean(),
        micro_P=mp, micro_R=mr, micro_F1=2 * mp * mr / (mp + mr) if mp + mr else 0,
        mAP=np.nanmean(aps), exact_match=(Y == pred).all(1).mean(),
        hamming=(Y != pred).mean(), label_acc=(Y == pred).mean(),
        per_label=dict(P=p, R=r, F1=f, AP=aps, support=Y.sum(0)),
    )


def load_run(name):
    d = RES / "runs_T2" / name
    m = json.loads((d / "metrics.json").read_text(encoding="utf8"))
    te = pd.read_csv(d / "probs_test.csv")
    return m, te


def arrays(df):
    return df[[f"y_{c}" for c in L]].to_numpy(int), df[[f"p_{c}" for c in L]].to_numpy(float)


# ---------- 1. Bang so sanh mo hinh (nguong rieng hoc tren val) ----------
runs = sorted(p.name for p in (RES / "runs_T2").iterdir() if p.is_dir())
rows = []
for name in runs:
    m, te = load_run(name)
    Y, P = arrays(te)
    thr = np.array(m["per_label_thresholds"])
    r = report(Y, P, thr)
    rows.append({"run": name, **{k: v for k, v in r.items() if k != "per_label"}})
    # tham chieu: nguong 0.5
    r5 = report(Y, P, 0.5)
    rows[-1]["macro_F1@0.5"] = r5["macro_F1"]
comp = pd.DataFrame(rows)
# Ensemble 3 seed PhoBERT
seeds = [n for n in runs if n.startswith("t2_2_phobert_s")]
Ps, thr_e = [], None
for n in seeds:
    m, te = load_run(n)
    Y, P = arrays(te)
    Ps.append(P)
te_ids = te.article_id
P_ens = np.mean(Ps, 0)
# nguong ensemble: hoc tren val ensemble
Pv, Yv = [], None
for n in seeds:
    v = pd.read_csv(RES / "runs_T2" / n / "probs_val.csv")
    Yv, pv = arrays(v)
    Pv.append(pv)
Pv = np.mean(Pv, 0)
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)


def tune(Yv, Pv):
    out = []
    for j in range(Yv.shape[1]):
        best = max(grid, key=lambda t: report(Yv[:, [j]], Pv[:, [j]], t)["macro_F1"])
        out.append(best)
    return np.array(out)


thr_e = tune(Yv, Pv)
r_ens = report(Y, P_ens, thr_e)
comp = pd.concat([comp, pd.DataFrame([{"run": "t2_2_phobert_ensemble3", **{k: v for k, v in r_ens.items() if k != "per_label"},
                                       "macro_F1@0.5": report(Y, P_ens, 0.5)["macro_F1"]}])])
# baseline tam thuong: doan toan 0
Z = report(Y, np.zeros_like(P_ens), 0.5)
comp = pd.concat([comp, pd.DataFrame([{"run": "baseline_doan_toan_0", **{k: v for k, v in Z.items() if k != "per_label"},
                                       "macro_F1@0.5": Z["macro_F1"]}])])
comp = comp.round(4)
comp.to_csv(OUT_A / "bang1_so_sanh_mo_hinh.csv", index=False)

# ---------- 2. Theo nhan cho mo hinh de xuat (s42) va ensemble ----------
m42, te42 = load_run("t2_2_phobert_s42")
Y42, P42 = arrays(te42)
thr42 = np.array(m42["per_label_thresholds"])
pl = []
for tag, (YY, PP, tt) in {"s42": (Y42, P42, thr42), "ensemble3": (Y, P_ens, thr_e)}.items():
    r = report(YY, PP, tt)["per_label"]
    for j, c in enumerate(L):
        pl.append(dict(model=tag, label=c, threshold=tt[j], precision=r["P"][j], recall=r["R"][j],
                       f1=r["F1"][j], ap=r["AP"][j], support=int(r["support"][j])))
pd.DataFrame(pl).round(4).to_csv(OUT_A / "bang2_theo_nhan.csv", index=False)

# ---------- 3. Cross-domain ----------
meta = pd.read_csv(ROOT / "data/input/data_v2.csv", dtype=str,
                   usecols=["article_id", "title", "source", "category_normalized", "annotation_prompt_version"])
meta = meta.set_index("article_id").loc[te42.article_id].reset_index()
meta["category_normalized"] = meta["category_normalized"].fillna("Không rõ")
meta["nhom_bao"] = np.where(meta.source.isin(MAINSTREAM), "chinh_thong", "giai_tri_doi_song")
assert (meta.article_id.values == te_ids.values).all()

rng = np.random.default_rng(0)


def group_table(col, YY, PP, tt, min_n=150):
    out = []
    for g, idx in meta.groupby(col).indices.items():
        if len(idx) < min_n:
            continue
        r = report(YY[idx], PP[idx], tt)
        # bootstrap CI cho macro-F1
        bs = []
        for _ in range(300):
            s = rng.choice(idx, len(idx))
            bs.append(report(YY[s], PP[s], tt)["macro_F1"])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        row = dict(group=g, n=len(idx), ti_le_co_nhan=(YY[idx].sum(1) > 0).mean(),
                   ti_le_v41=(meta.annotation_prompt_version.iloc[idx].str.contains("v4.1")).mean(),
                   macro_P=r["macro_P"], macro_R=r["macro_R"], macro_F1=r["macro_F1"],
                   macro_F1_CI_lo=lo, macro_F1_CI_hi=hi, micro_F1=r["micro_F1"], mAP=r["mAP"],
                   exact_match=r["exact_match"])
        for j, c in enumerate(L):
            row[f"F1_{SHORT[c]}"] = r["per_label"]["F1"][j]
        out.append(row)
    return pd.DataFrame(out).sort_values("macro_F1", ascending=False).round(4)


for col, fname in [("source", "bang3a_theo_nguon_bao.csv"), ("category_normalized", "bang3b_theo_chuyen_muc.csv"),
                   ("nhom_bao", "bang3c_theo_nhom_bao.csv"), ("annotation_prompt_version", "bang3d_theo_prompt.csv")]:
    group_table(col, Y, P_ens, thr_e).to_csv(OUT_B / fname, index=False)

# Tach nhieu: nhom bao x prompt
rows = []
for (a, b), idx in meta.groupby(["nhom_bao", "annotation_prompt_version"]).indices.items():
    r = report(Y[idx], P_ens[idx], thr_e)
    rows.append(dict(nhom_bao=a, prompt=b, n=len(idx), macro_F1=r["macro_F1"], mAP=r["mAP"]))
pd.DataFrame(rows).round(4).to_csv(OUT_B / "bang3e_nhom_bao_x_prompt.csv", index=False)

# ---------- 4. Explainability theo tu (model-agnostic, tren tieu de) ----------
def toks(t):
    w = re.findall(r"[\wÀ-ỹ]+|[?!]", str(t).lower())
    return set(w) | {f"{a} {b}" for a, b in zip(w, w[1:])}


T = [toks(t) for t in meta.title]
cnt = Counter(x for s in T for x in s)
vocab = [w for w, c in cnt.items() if c >= 30]
idx_of = {w: i for i, w in enumerate(vocab)}
X = np.zeros((len(T), len(vocab)), dtype=bool)
for i, s in enumerate(T):
    for w in s:
        j = idx_of.get(w)
        if j is not None:
            X[i, j] = True
n_w = X.sum(0)
rows = []
for j, c in enumerate(L):
    p, y = P_ens[:, j], Y[:, j]
    mp_in = (X * p[:, None]).sum(0) / n_w
    mp_out = ((~X) * p[:, None]).sum(0) / (len(p) - n_w)
    yr_in = (X * y[:, None]).sum(0) / n_w
    lift = mp_in - mp_out
    top = np.argsort(-lift)[:20]
    for rank, k in enumerate(top, 1):
        rows.append(dict(label=c, rank=rank, tu=vocab[k], so_bai=int(n_w[k]),
                         p_tb_khi_co=mp_in[k], p_tb_khi_khong=mp_out[k], tang_xac_suat=lift[k],
                         ti_le_nhan_that_khi_co=yr_in[k], ti_le_nhan_that_chung=y.mean()))
pd.DataFrame(rows).round(4).to_csv(OUT_C / "tuong_quan_tu_tieu_de.csv", index=False)

print(comp.to_string(index=False))
print("thr_ensemble", thr_e)
for f in sorted(OUT_B.glob("bang3*.csv")):
    print("\n==", f.name); print(pd.read_csv(f).to_string(index=False))
d4 = pd.read_csv(OUT_C / "tuong_quan_tu_tieu_de.csv")
for c in L:
    s = d4[d4.label == c].head(12)
    print("\n==", c, " | ".join(f"{t}({l:+.2f}, y={y:.2f})" for t, l, y in zip(s.tu, s.tang_xac_suat, s.ti_le_nhan_that_khi_co)))
