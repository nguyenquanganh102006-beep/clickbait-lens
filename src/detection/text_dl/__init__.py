"""Text-based deep learning package for binary clickbait detection."""

from src.detection.text_dl.dataset import (
    TextClickbaitDataset,
    export_slim_text_dataset,
    verify_text_dataset,
)
from src.detection.text_dl.models import build_model
from src.detection.text_dl.trainer import evaluate_frozen, load_config, run_experiment

__all__ = [
    "TextClickbaitDataset",
    "build_model",
    "evaluate_frozen",
    "export_slim_text_dataset",
    "load_config",
    "run_experiment",
    "verify_text_dataset",
]
