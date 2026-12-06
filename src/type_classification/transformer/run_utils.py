"""Tiện ích chung cho train.py và frozen_mlp.py: config, seed, nhãn, lưu probs và kết quả."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.type_classification.labels import DETECTION_COLUMN, MASK_COLUMNS, TYPE_COLUMNS, TYPE_LABELS
from src.type_classification.metrics import flatten_report, multilabel_report

from .thresholds import tune_per_label


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for key, value in (overrides or {}).items():
        if value is not None:
            cfg[key] = value
    for key in ("exp_id", "encoder", "input"):
        if key not in cfg:
            raise KeyError(f"Config {path} thiếu khoá '{key}'")
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def label_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(y, mask): y (n, K) float với NaN ở ô chưa biết; mask (n, K) 0/1."""
    mask = frame[list(MASK_COLUMNS)].to_numpy(dtype="float32")
    y = frame[list(TYPE_COLUMNS)].to_numpy(dtype="float32")
    y = np.where(mask == 1, y, np.nan)
    return y, mask


def take_limit(frame: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """Chạy thử nhanh: lấy tối đa `limit` dòng mỗi split."""
    if not limit:
        return frame
    parts = [
        g.sample(min(len(g), limit), random_state=seed)
        for _, g in frame.groupby("split", sort=False)
    ]
    return pd.concat(parts).reset_index(drop=True)


def run_name(cfg: dict, seed: int) -> str:
    return f"{cfg['exp_id']}_s{seed}"


def save_probs(frame: pd.DataFrame, probs: np.ndarray, path: Path) -> None:
    """article_id, split, prompt, y_*, p_* (+ clickbait_label) – định dạng chung để bàn giao cho Người 3."""
    out = frame[["article_id", "split", "annotation_prompt_version", DETECTION_COLUMN]].copy()
    y, _ = label_arrays(frame)
    for j, name in enumerate(TYPE_LABELS):
        out[f"y_{name}"] = y[:, j]
    for j, name in enumerate(TYPE_LABELS):
        out[f"p_{name}"] = np.round(probs[:, j], 6)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, encoding="utf-8")


def finish_run(
    cfg: dict,
    seed: int,
    out_dir: Path,
    val: pd.DataFrame,
    p_val: np.ndarray,
    test: pd.DataFrame,
    p_test: np.ndarray,
    extra: dict,
) -> dict:
    """Lưu probs val/test, metrics.json, config, và thêm 1 dòng vào out_dir/results.csv."""
    run_dir = out_dir / "runs" / run_name(cfg, seed)
    save_probs(val, p_val, run_dir / "probs_val.csv")
    save_probs(test, p_test, run_dir / "probs_test.csv")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    y_val, _ = label_arrays(val)
    y_test, _ = label_arrays(test)
    rep_val = multilabel_report(y_val, p_val, 0.5)
    rep_test = multilabel_report(y_test, p_test, 0.5)
    thr = tune_per_label(
        y_val, p_val
    )  # xem trước T2.5; phân tích đầy đủ ở thresholds.compare_strategies
    rep_test_tuned = multilabel_report(y_test, p_test, thr)
    metrics = {
        "val@0.5": rep_val,
        "test@0.5": rep_test,
        "per_label_thresholds": thr.tolist(),
        "test@tuned": rep_test_tuned,
        **extra,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    row = {
        "run": run_name(cfg, seed),
        "exp_id": cfg["exp_id"],
        "encoder": cfg["encoder"],
        "input": cfg["input"],
        "method": extra.get("method", ""),
        "loss": (cfg.get("loss") or {}).get("name", ""),
        "seed": seed,
        **{k: v for k, v in extra.items() if k != "method" and not isinstance(v, (dict, list))},
        **flatten_report(rep_val, "val_"),
        **flatten_report(rep_test, "test_"),
        "test_tuned_macro_f1": rep_test_tuned["macro_f1"],
        "test_tuned_micro_f1": rep_test_tuned["micro_f1"],
    }
    results = out_dir / "results.csv"
    frame = pd.DataFrame([row])
    if results.is_file():
        frame = pd.concat([pd.read_csv(results), frame], ignore_index=True)
    frame.to_csv(results, index=False)
    print(
        f"[{row['run']}] val macroF1={rep_val['macro_f1']:.4f} mAP={rep_val['mAP']:.4f} | "
        f"test macroF1@0.5={rep_test['macro_f1']:.4f} @tuned={rep_test_tuned['macro_f1']:.4f}"
    )
    return metrics
