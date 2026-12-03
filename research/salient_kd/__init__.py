"""Salient-Token Knowledge Distillation (SalientKD) for Vision-Language Models."""

from .config import ExperimentConfig, load_config, set_global_seed
from .salience import (
    build_topk_salience_weights,
    combine_salience_scores,
    compute_attention_mass_salience,
    compute_perturbation_drop_salience,
)
from .losses import (
    compute_credit_assignment_metrics,
    salient_token_kd_loss,
    visual_projection_alignment_loss,
)

__all__ = [
    "ExperimentConfig",
    "load_config",
    "set_global_seed",
    "build_topk_salience_weights",
    "combine_salience_scores",
    "compute_attention_mass_salience",
    "compute_perturbation_drop_salience",
    "compute_credit_assignment_metrics",
    "salient_token_kd_loss",
    "visual_projection_alignment_loss",
]
