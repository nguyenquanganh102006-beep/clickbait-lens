"""Fixed label order for the Type task. Every model, metric and probs file uses this order."""

from __future__ import annotations

# Order matters: column k of every probability matrix is TYPE_LABELS[k].
TYPE_LABELS: tuple[str, ...] = (
    "curiosity_gap",
    "exaggeration",
    "emotional_bait",
    "question_based",
    "misleading_presentation",
)

TYPE_COLUMNS: tuple[str, ...] = tuple(f"type_{name}" for name in TYPE_LABELS)

DETECTION_COLUMN = "clickbait_label"

# Columns of data.csv that are empty legacy fields (schema v1.0, 7 types). Never use them.
LEGACY_TYPE_COLUMNS: tuple[str, ...] = (
    "type_misleading_framing",
    "type_image_text_mismatch",
    "type_context_manipulation",
)

# annotation_schema.json -> do_not_use_as_label. We also keep them out of model inputs.
FORBIDDEN_INPUT_COLUMNS: tuple[str, ...] = (
    "source",
    "source_level",
    "contributor",
    "source_version",
)


def mask_column(label: str) -> str:
    """Name of the 0/1 column that says whether the label of `label` may be used."""
    return f"mask_{label}"


MASK_COLUMNS: tuple[str, ...] = tuple(mask_column(name) for name in TYPE_LABELS)
