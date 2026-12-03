"""Public benchmark loaders for MMMU-Pro (Standard & Vision-Only), AI2D, and ChartQA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class BenchmarkSample:
    sample_id: str
    dataset: str
    subject: str
    image: Any
    prompt: str
    options: List[str]
    answer: str
    vision_only: bool


def format_mmmu_pro_prompt(
    question: Optional[str],
    options: List[str],
    vision_only: bool = False,
) -> str:
    """Format prompt strictly according to MMMU-Pro standard vs vision-only protocols.

    In vision-only mode, the question and multiple-choice options are embedded inside
    the visual screenshot itself, preventing text-only prior shortcuts.
    """
    if vision_only:
        return (
            "Read the problem statement and all multiple-choice options directly from "
            "the image. Reason step by step grounded in visual evidence, then output "
            "the final option letter in the form 'Answer: <LETTER>'."
        )
    formatted_opts = "\n".join(
        f"({chr(65 + idx)}) {opt}" for idx, opt in enumerate(options)
    )
    return (
        f"{question or ''}\n\nOptions:\n{formatted_opts}\n\n"
        "Solve step by step using the visual figure, then finish with 'Answer: <LETTER>'."
    )


def load_public_benchmark(
    hf_id: str,
    subset: str,
    vision_only: bool = False,
    limit: Optional[int] = None,
) -> List[BenchmarkSample]:
    """Load real public evaluation splits via HuggingFace `datasets`."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "HuggingFace `datasets` is required to download real benchmarks. "
            "Install dependencies from requirements.txt."
        ) from exc

    ds = load_dataset(hf_id, subset, split="test")
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))

    samples: List[BenchmarkSample] = []
    for idx, row in enumerate(ds):
        options = list(row.get("options", []))
        question = row.get("question")
        image = row.get("image") or row.get("image_1")
        samples.append(
            BenchmarkSample(
                sample_id=str(row.get("id", f"{hf_id}_{idx}")),
                dataset=hf_id,
                subject=str(row.get("subject", subset)),
                image=image,
                prompt=format_mmmu_pro_prompt(question, options, vision_only=vision_only),
                options=options,
                answer=str(row.get("answer", "")).strip(),
                vision_only=vision_only,
            )
        )
    return samples
