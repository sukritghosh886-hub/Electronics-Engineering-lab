"""Visual-token salience scoring and Top-K temperature reweighting.

Supports both PyTorch tensors (for GPU training) and pure-Python sequences
(for deterministic unit tests and lightweight analysis).
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Union

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

SequenceLike = Union[Sequence[float], "torch.Tensor"]


def _is_tensor(x: object) -> bool:
    return HAS_TORCH and isinstance(x, torch.Tensor)


def _normalize_min_max_list(vals: Sequence[float], eps: float = 1e-8) -> List[float]:
    if not vals:
        return []
    lo = min(vals)
    hi = max(vals)
    span = hi - lo
    if span < eps:
        return [1.0 / len(vals) for _ in vals]
    return [(v - lo) / span for v in vals]


def compute_attention_mass_salience(
    cross_attn_weights: Sequence[Sequence[float]],
    visual_token_indices: Sequence[int] | None = None,
) -> List[float]:
    """Aggregate teacher cross-attention mass over reasoning tokens per visual patch.

    Args:
        cross_attn_weights: Matrix of shape [num_reasoning_tokens, num_visual_tokens].
        visual_token_indices: Optional subset of visual patch indices to retain.

    Returns:
        Normalized salience vector in [0, 1] across visual tokens.
    """
    if _is_tensor(cross_attn_weights):
        attn = cross_attn_weights.detach().float()
        if attn.dim() == 3:
            # [heads, reasoning_tokens, visual_tokens] -> average over heads
            attn = attn.mean(dim=0)
        mass = attn.mean(dim=0)
        if visual_token_indices is not None:
            mass = mass[list(visual_token_indices)]
        lo = mass.min()
        hi = mass.max()
        norm = (mass - lo) / (hi - lo + 1e-8)
        return [float(x) for x in norm.cpu().tolist()]

    if not cross_attn_weights:
        return []
    num_vis = len(cross_attn_weights[0])
    if num_vis == 0:
        return []

    totals = [0.0] * num_vis
    for row in cross_attn_weights:
        for idx, weight in enumerate(row):
            totals[idx] += float(weight)

    n_rows = max(len(cross_attn_weights), 1)
    means = [t / n_rows for t in totals]
    if visual_token_indices is not None:
        means = [means[i] for i in visual_token_indices]
    return _normalize_min_max_list(means)


def compute_perturbation_drop_salience(
    base_target_logprob: float,
    perturbed_target_logprobs: Sequence[float],
    kl_divergences: Sequence[float] | None = None,
) -> List[float]:
    """Quantify visual token salience via reasoning target drop under spatial occlusion.

    A patch whose occlusion causes a large drop in the teacher's ground-truth
    reasoning log-probability (or high output KL divergence) receives high salience.
    """
    if _is_tensor(perturbed_target_logprobs):
        drops = torch.clamp(base_target_logprob - perturbed_target_logprobs.float(), min=0.0)
        if kl_divergences is not None:
            kl = torch.clamp(kl_divergences.float(), min=0.0)
            drops = 0.5 * drops + 0.5 * kl
        lo, hi = drops.min(), drops.max()
        norm = (drops - lo) / (hi - lo + 1e-8)
        return [float(x) for x in norm.cpu().tolist()]

    drops_list: List[float] = []
    for idx, p_lp in enumerate(perturbed_target_logprobs):
        drop = max(0.0, float(base_target_logprob) - float(p_lp))
        if kl_divergences is not None:
            drop = 0.5 * drop + 0.5 * max(0.0, float(kl_divergences[idx]))
        drops_list.append(drop)
    return _normalize_min_max_list(drops_list)


def combine_salience_scores(
    attn_scores: Sequence[float],
    perturb_scores: Sequence[float],
    rule: str = "hybrid",
    attn_weight: float = 0.5,
    perturb_weight: float = 0.5,
) -> List[float]:
    """Fuse attention-mass and perturbation-drop salience according to ablation rule."""
    n = max(len(attn_scores), len(perturb_scores))
    if n == 0:
        return []
    if rule == "uniform":
        return [1.0 for _ in range(n)]
    if rule == "attention":
        return _normalize_min_max_list([float(x) for x in attn_scores])
    if rule == "perturbation":
        return _normalize_min_max_list([float(x) for x in perturb_scores])
    if rule == "hybrid":
        if len(attn_scores) != len(perturb_scores):
            raise ValueError("Attention and perturbation score vectors must match in length.")
        total_w = max(attn_weight + perturb_weight, 1e-8)
        raw = [
            (attn_weight * float(a) + perturb_weight * float(p)) / total_w
            for a, p in zip(attn_scores, perturb_scores)
        ]
        return _normalize_min_max_list(raw)
    raise ValueError(f"Unsupported salience rule: {rule}")


def build_topk_salience_weights(
    scores: Sequence[float],
    top_k_ratio: float = 0.35,
    temperature: float = 0.7,
    rule: str = "hybrid",
) -> List[float]:
    """Select top-K salient visual patches and apply temperature-scaled softmax weighting.

    Returns weights summing to 1.0 across retained visual tokens (0.0 for masked tokens).
    """
    n = len(scores)
    if n == 0:
        return []
    if not 0.0 < top_k_ratio <= 1.0:
        raise ValueError(f"top_k_ratio must be in (0, 1], got {top_k_ratio}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    if rule == "uniform" or top_k_ratio >= 1.0 and rule == "uniform":
        return [1.0 / n for _ in range(n)]

    k = max(1, min(n, int(math.ceil(n * top_k_ratio))))
    ranked_indices = sorted(range(n), key=lambda i: scores[i], reverse=True)
    kept_set = set(ranked_indices[:k])

    kept_logits = [(i, float(scores[i]) / temperature) for i in range(n) if i in kept_set]
    max_logit = max(val for _, val in kept_logits)
    exps = {i: math.exp(val - max_logit) for i, val in kept_logits}
    denom = sum(exps.values())

    weights = [0.0] * n
    for i, e_val in exps.items():
        weights[i] = e_val / denom
    return weights
