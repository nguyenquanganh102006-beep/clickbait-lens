"""Extract reusable train/validation embeddings; excludes the held-out test."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from scripts.validate_research_dataset import validate
from src.type_classification.features import cache_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/local/type-cache"))
    parser.add_argument("--modality", choices=["text", "image"], required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunks", type=int, choices=range(2, 9), default=3)
    parser.add_argument("--chunk-tokens", type=int, choices=range(64, 497), default=192)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and optional limit must be positive")
    validate(args.dataset_root)
    torch.set_num_threads(4)
    cache_features(
        args.dataset_root,
        args.output,
        ("train", "validation"),
        args.modality,
        torch.device(args.device),
        args.batch_size,
        args.chunks,
        args.chunk_tokens,
        args.limit,
    )


if __name__ == "__main__":
    main()
