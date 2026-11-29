"""Text-based deep learning package for binary clickbait detection."""

from src.detection.text_dl.dataset import TextClickbaitDataset, verify_text_dataset
from src.detection.text_dl.models import (
    DualEncoderDetector,
    FrozenMLPDetector,
    HierarchicalChunkDetector,
    MLPDetectionHead,
    TextBackbone,
    TextClassifierDetector,
)
from src.detection.text_dl.trainer import (
    evaluate_frozen,
    load_config,
    predict_article,
    run_experiment,
    run_source_folds,
)

__all__ = [
    "DualEncoderDetector",
    "FrozenMLPDetector",
    "HierarchicalChunkDetector",
    "MLPDetectionHead",
    "TextBackbone",
    "TextClassifierDetector",
    "TextClickbaitDataset",
    "evaluate_frozen",
    "load_config",
    "predict_article",
    "run_experiment",
    "run_source_folds",
    "verify_text_dataset",
]
