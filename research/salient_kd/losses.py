"""Salient-Token Knowledge Distillation losses and credit-assignment diagnostics."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def _kl_div_probs(p_teacher: Sequence[float], p_student: Sequence[float], eps: float = 1e-12) -> float:
    kl = 0.0
    for pt, ps in zip(p_teacher, p_student):
        pt_c = max(pt, eps)
        ps_c = max(ps, eps)
        kl += pt_c * math.log(pt_c / ps_c)
    return kl


def salient_token_kd_loss(
    student_logits: Sequence[Sequence[float]],
    teacher_logits: Sequence[Sequence[float]],
    token_salience_weights: Sequence[float],
    ce_losses_per_token: Sequence[float] | None = None,
    kd_temperature: float = 2.0,
    alpha_kd: float = 0.7,
    alpha_ce: float = 0.3,
):
    """Compute salience-weighted KL divergence + cross-entropy distillation loss.

    Tokens linked to salient visual evidence receive amplified gradient credit,
    counteracting uniform averaging and text-only shortcut drift.
    """
    if HAS_TORCH and isinstance(student_logits, torch.Tensor):
        t = kd_temperature
        s_log_probs = F.log_softmax(student_logits / t, dim=-1)
        t_probs = F.softmax(teacher_logits.detach() / t, dim=-1)
        kl_per_token = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1) * (t * t)

        weights = token_salience_weights.float()
        weights = weights / (weights.sum() + 1e-8)
        weighted_kd = (kl_per_token * weights).sum()

        if ce_losses_per_token is not None:
            weighted_ce = (ce_losses_per_token * weights).sum()
        else:
            weighted_ce = torch.tensor(0.0, device=student_logits.device)
        return alpha_kd * weighted_kd + alpha_ce * weighted_ce

    n_tokens = len(student_logits)
    if n_tokens == 0:
        return 0.0
    if len(teacher_logits) != n_tokens or len(token_salience_weights) != n_tokens:
        raise ValueError("Logits and token_salience_weights must share the same sequence length.")

    w_sum = sum(token_salience_weights)
    norm_w = [w / w_sum for w in token_salience_weights] if w_sum > 0 else [1.0 / n_tokens] * n_tokens

    weighted_kd = 0.0
    weighted_ce = 0.0
    for idx in range(n_tokens):
        p_t = _softmax(teacher_logits[idx], kd_temperature)
        p_s = _softmax(student_logits[idx], kd_temperature)
        kl = _kl_div_probs(p_t, p_s) * (kd_temperature ** 2)
        weighted_kd += norm_w[idx] * kl
        if ce_losses_per_token is not None:
            weighted_ce += norm_w[idx] * float(ce_losses_per_token[idx])

    return alpha_kd * weighted_kd + alpha_ce * weighted_ce


def visual_projection_alignment_loss(
    student_vis_feats: Sequence[Sequence[float]],
    teacher_vis_feats: Sequence[Sequence[float]],
    patch_weights: Sequence[float],
) -> float:
    """Align student visual projector embeddings with teacher embeddings on salient patches."""
    if HAS_TORCH and isinstance(student_vis_feats, torch.Tensor):
        s_norm = F.normalize(student_vis_feats.float(), dim=-1)
        t_norm = F.normalize(teacher_vis_feats.detach().float(), dim=-1)
        cos_loss = 1.0 - (s_norm * t_norm).sum(dim=-1)
        w = patch_weights.float()
        w = w / (w.sum() + 1e-8)
        return (cos_loss * w).sum()

    n = len(student_vis_feats)
    if n == 0:
        return 0.0
    w_sum = sum(patch_weights)
    norm_w = [w / w_sum for w in patch_weights] if w_sum > 0 else [1.0 / n] * n

    total = 0.0
    for s_vec, t_vec, w in zip(student_vis_feats, teacher_vis_feats, norm_w):
        s_mag = math.sqrt(sum(float(x) ** 2 for x in s_vec)) + 1e-8
        t_mag = math.sqrt(sum(float(y) ** 2 for y in t_vec)) + 1e-8
        dot = sum((float(x) / s_mag) * (float(y) / t_mag) for x, y in zip(s_vec, t_vec))
        total += w * (1.0 - dot)
    return total


def compute_credit_assignment_metrics(
    weights: Sequence[float],
    ground_truth_roi_mask: Sequence[int],
) -> Dict[str, float]:
    """Measure how accurately distillation weights concentrate on causal visual ROI patches."""
    if len(weights) != len(ground_truth_roi_mask) or not weights:
        raise ValueError("weights and ground_truth_roi_mask must be non-empty and equal length.")

    total_w = sum(weights) or 1.0
    roi_mass = sum(w for w, m in zip(weights, ground_truth_roi_mask) if m == 1) / total_w
    bg_leakage = 1.0 - roi_mass
    active_patches = sum(1 for w in weights if w > 1e-6)
    active_ratio = active_patches / len(weights)
    roi_count = max(sum(1 for m in ground_truth_roi_mask if m == 1), 1)
    top_indices = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)[:roi_count]
    roi_precision_at_r = sum(1 for i in top_indices if ground_truth_roi_mask[i] == 1) / roi_count

    return {
        "roi_attention_mass": round(roi_mass, 4),
        "background_leakage": round(bg_leakage, 4),
        "active_visual_token_ratio": round(active_ratio, 4),
        "roi_precision_at_r": round(roi_precision_at_r, 4),
    }
