"""Ve hinh macro-F1 theo nguon bao (ensemble 3 seed PhoBERT, nguong rieng) tu bang3a.

Chay tu goc repo clickbait-lens:
    python research/type-classification/transformer/results/3_deep_learning/gd6/scripts/fig_cross_domain.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

N = Path("research/type-classification/transformer")
d = pd.read_csv(N / "results/3_deep_learning/gd6/cross_domain/bang3a_theo_nguon_bao.csv")
d = d.sort_values("macro_F1")
color = ["#c4572f" if v > 0.5 else "#3b6ea5" for v in d["ti_le_v41"]]

fig, ax = plt.subplots(figsize=(9, 7))
err = [d["macro_F1"] - d["macro_F1_CI_lo"], d["macro_F1_CI_hi"] - d["macro_F1"]]
ax.barh(d["group"], d["macro_F1"], xerr=err, color=color, capsize=2, ecolor="#555")
for y, (n, r) in enumerate(zip(d["n"], d["ti_le_co_nhan"])):
    ax.text(0.71, y, f"n={n}, {r:.0%} có nhãn", va="center", fontsize=8, color="#444")
ax.set_xlabel("macro-F1 (thanh lỗi = khoảng tin cậy 95%, bootstrap)")
ax.set_xlim(0, 0.9)
ax.set_title("macro-F1 theo nguồn báo – ensemble 3 seed PhoBERT")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#3b6ea5", label="Nhãn gán bằng prompt fast-v1"),
                   Patch(color="#c4572f", label="Nhãn gán bằng prompt v4.1")],
          loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9, frameon=False)
fig.tight_layout()
fig.savefig(N / "figures/dl/fig_cross_domain_nguon_bao.png", dpi=150)
print("ok")
