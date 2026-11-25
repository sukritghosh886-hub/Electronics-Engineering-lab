"""Failure mode taxonomy classifier for VLM multimodal reasoning evaluation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Sequence

FAILURE_CATEGORIES = (
    "visual_perception_ocr_miss",
    "reasoning_step_error",
    "modality_shortcut_prior",
    "option_parsing_error",
)


@dataclass
class FailureRecord:
    sample_id: str
    dataset: str
    vision_only: bool
    parsed_option: str | None
    gold_answer: str
    visual_roi_recall: float
    text_prior_confidence: float
    formula_step_valid: bool


def classify_failure(record: FailureRecord) -> str:
    """Assign a primary failure category from diagnostic execution signals."""
    if record.parsed_option is None:
        return "option_parsing_error"
    if record.text_prior_confidence >= 0.72 and record.visual_roi_recall < 0.35:
        return "modality_shortcut_prior"
    if record.visual_roi_recall < 0.45:
        return "visual_perception_ocr_miss"
    if not record.formula_step_valid:
        return "reasoning_step_error"
    return "reasoning_step_error"


def summarize_failures(records: Sequence[FailureRecord]) -> Dict[str, Dict[str, float]]:
    """Aggregate counts and percentages across failure categories."""
    counts = Counter(classify_failure(r) for r in records)
    total = max(len(records), 1)
    summary: Dict[str, Dict[str, float]] = {}
    for cat in FAILURE_CATEGORIES:
        c = counts.get(cat, 0)
        summary[cat] = {
            "count": float(c),
            "share_pct": round((c / total) * 100.0, 2),
        }
    return summary
