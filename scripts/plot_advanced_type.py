"""Generate research figures from saved audit and training artifacts."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "advanced-type-final"


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(figure, stem):
    for extension in ("png", "pdf"):
        figure.savefig(OUTPUT / f"{stem}.{extension}", bbox_inches="tight", dpi=180)
    plt.close(figure)


def main():
    conditional = table(RESULTS / "advanced-type-audit/label_conditional.csv")
    labels = [row["label"] for row in conditional]
    short = ["Curiosity", "Exaggeration", "Emotional", "Question", "Misleading"]
    matrix = np.array([[float(row[name]) for name in labels] for row in conditional])
    figure, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(5), short, rotation=26, ha="right")
    ax.set_yticks(range(5), short)
    ax.set(
        xlabel="Co-occurring label j",
        ylabel="Observed label i",
        title="Train label co-occurrence probability P(j | i)",
    )
    for i, j in np.ndindex(matrix.shape):
        ax.text(
            j,
            i,
            f"{matrix[i,j]:.2f}",
            ha="center",
            va="center",
            color="white" if matrix[i, j] > 0.58 else "#183149",
        )
    figure.colorbar(image, ax=ax)
    save(figure, "train_label_conditional")

    summary = table(OUTPUT / "validation_summary.csv")
    models = [r for r in summary if r["max_epochs"] == "30" and int(r["seeds"]) == 3]
    if not models:
        raise ValueError("No three-seed comparison available")
    models.reverse()
    y = np.arange(len(models))
    figure, ax = plt.subplots(figsize=(8, max(3.8, len(y) * 0.48)))
    for setting, shift, color, legend in [
        ("fixed_0_5", -0.17, "#32668a", "Fixed threshold 0.5"),
        ("tuned_on_validation", 0.17, "#bc673a", "Thresholds tuned on validation"),
    ]:
        mean = [float(row[f"{setting}_macro_f1_mean"]) for row in models]
        std = [float(row[f"{setting}_macro_f1_std"]) for row in models]
        ax.barh(y + shift, mean, xerr=std, height=0.30, color=color, capsize=3, label=legend)
    ax.set_yticks(y, [r["experiment"] for r in models])
    ax.set(
        xlabel="Macro-F1, mean ± sample SD across 3 seeds", title="Validation against pseudo-labels"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    save(figure, "validation_macro_f1")

    shortlist = json.loads((OUTPUT / "frozen_shortlist.json").read_text())
    figure, ax = plt.subplots(figsize=(8, 4))
    for run in shortlist["runs"]:
        if run["seed"] != 42:
            continue
        log = ROOT / run["config"]
        rows = [json.loads(line) for line in log.with_name("events.jsonl").read_text().splitlines()]
        epochs = [r for r in rows if r["event"] == "epoch"]
        ax.plot(
            [r["step"] for r in epochs],
            [r["validation_macro_f1"] for r in epochs],
            marker="o",
            markersize=3,
            label=run["experiment"],
        )
    ax.set(xlabel="Epoch", ylabel="Validation macro-F1 at 0.5", title="Learning curves, seed 42")
    ax.grid(alpha=0.25)
    ax.legend()
    save(figure, "learning_curves")


if __name__ == "__main__":
    main()
