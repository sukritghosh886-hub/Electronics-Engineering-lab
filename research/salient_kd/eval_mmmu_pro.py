"""Evaluation harness for MMMU-Pro (Standard & Vision-Only), AI2D, and ChartQA."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .config import load_config, set_global_seed
from .data import BenchmarkSample, load_public_benchmark

OPTION_PATTERN = re.compile(r"(?:Answer|Final Answer|Option)\s*[:\-]?\s*\(?([A-J])\)?", re.IGNORECASE)


@dataclass
class EvalPrediction:
    sample_id: str
    dataset: str
    vision_only: bool
    gold_answer: str
    raw_output: str
    parsed_option: Optional[str]
    is_correct: bool
    visual_tokens_used: int
    reasoning_tokens_generated: int


def extract_option_letter(model_output: str, valid_letters: str = "ABCDEFGHIJ") -> Optional[str]:
    """Deterministically parse multiple-choice answer letter from VLM reasoning output."""
    match = OPTION_PATTERN.search(model_output)
    if match:
        cand = match.group(1).upper()
        if cand in valid_letters:
            return cand
    tail = model_output.strip()[-24:]
    fallback = re.findall(r"\b([A-J])\b", tail)
    if fallback and fallback[-1] in valid_letters:
        return fallback[-1]
    return None


def summarize_eval_run(predictions: Sequence[EvalPrediction]) -> Dict[str, float]:
    """Compute accuracy, parsing rate, and token/compute cost per evaluation run."""
    total = len(predictions)
    if total == 0:
        return {
            "total": 0,
            "accuracy": 0.0,
            "parse_success_rate": 0.0,
            "mean_visual_tokens": 0.0,
            "mean_reasoning_tokens": 0.0,
            "total_eval_tokens": 0.0,
        }

    correct = sum(1 for p in predictions if p.is_correct)
    parsed = sum(1 for p in predictions if p.parsed_option is not None)
    vis_tokens = sum(p.visual_tokens_used for p in predictions)
    gen_tokens = sum(p.reasoning_tokens_generated for p in predictions)

    return {
        "total": float(total),
        "accuracy": round((correct / total) * 100.0, 2),
        "parse_success_rate": round((parsed / total) * 100.0, 2),
        "mean_visual_tokens": round(vis_tokens / total, 1),
        "mean_reasoning_tokens": round(gen_tokens / total, 1),
        "total_eval_tokens": float(vis_tokens + gen_tokens),
    }


def evaluate_model_on_samples(
    samples: Sequence[BenchmarkSample],
    predictor_fn,
) -> List[EvalPrediction]:
    predictions: List[EvalPrediction] = []
    for sample in samples:
        raw_out, vis_toks, gen_toks = predictor_fn(sample)
        parsed = extract_option_letter(raw_out)
        predictions.append(
            EvalPrediction(
                sample_id=sample.sample_id,
                dataset=sample.dataset,
                vision_only=sample.vision_only,
                gold_answer=sample.answer.upper(),
                raw_output=raw_out,
                parsed_option=parsed,
                is_correct=(parsed == sample.answer.upper()),
                visual_tokens_used=vis_toks,
                reasoning_tokens_generated=gen_toks,
            )
        )
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM checkpoint on MMMU-Pro splits.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_global_seed(cfg.seed)
    for bench in cfg.evaluation.get("benchmarks", []):
        samples = load_public_benchmark(
            hf_id=bench["hf_id"],
            subset=bench["subset"],
            vision_only=bool(bench.get("vision_only", False)),
            limit=args.limit,
        )
        print(f"Loaded {len(samples)} samples for {bench['name']} (vision_only={bench.get('vision_only')})")


if __name__ == "__main__":
    main()
