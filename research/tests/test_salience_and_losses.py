"""Unit tests for salience scoring, top-K masking, KD loss weighting, and error taxonomy."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from salient_kd.ablations import build_single_variable_ablations
from salient_kd.config import load_config
from salient_kd.error_analysis import FailureRecord, classify_failure, summarize_failures
from salient_kd.eval_mmmu_pro import extract_option_letter
from salient_kd.losses import (
    compute_credit_assignment_metrics,
    salient_token_kd_loss,
    visual_projection_alignment_loss,
)
from salient_kd.salience import (
    build_topk_salience_weights,
    combine_salience_scores,
    compute_attention_mass_salience,
    compute_perturbation_drop_salience,
)


class SalientKDTests(unittest.TestCase):
    def test_attention_and_perturbation_salience_ordering(self) -> None:
        attn = compute_attention_mass_salience(
            [
                [0.05, 0.70, 0.15, 0.10],
                [0.10, 0.65, 0.15, 0.10],
            ]
        )
        perturb = compute_perturbation_drop_salience(
            base_target_logprob=-0.4,
            perturbed_target_logprobs=[-0.42, -1.85, -0.60, -0.41],
        )
        self.assertEqual(attn.index(max(attn)), 1)
        self.assertEqual(perturb.index(max(perturb)), 1)
        hybrid = combine_salience_scores(attn, perturb, rule="hybrid")
        self.assertEqual(hybrid.index(max(hybrid)), 1)

    def test_topk_masking_prunes_background_patches(self) -> None:
        scores = [0.05, 0.92, 0.84, 0.10, 0.02, 0.12]
        weights = build_topk_salience_weights(scores, top_k_ratio=0.33, temperature=0.5)
        non_zero = [i for i, w in enumerate(weights) if w > 0]
        self.assertEqual(set(non_zero), {1, 2})
        self.assertAlmostEqual(sum(weights), 1.0, places=6)

    def test_uniform_baseline_keeps_all_patches_equal(self) -> None:
        scores = [0.1, 0.9, 0.2, 0.8]
        weights = build_topk_salience_weights(scores, top_k_ratio=1.0, temperature=1.0, rule="uniform")
        for w in weights:
            self.assertAlmostEqual(w, 0.25, places=6)

    def test_credit_assignment_improves_over_uniform(self) -> None:
        roi_mask = [0, 1, 1, 0, 0, 0]
        scores = [0.05, 0.95, 0.88, 0.08, 0.02, 0.04]
        uniform_w = build_topk_salience_weights(scores, top_k_ratio=1.0, rule="uniform")
        salient_w = build_topk_salience_weights(scores, top_k_ratio=0.35, temperature=0.5)
        m_uni = compute_credit_assignment_metrics(uniform_w, roi_mask)
        m_sal = compute_credit_assignment_metrics(salient_w, roi_mask)
        self.assertGreater(m_sal["roi_attention_mass"], m_uni["roi_attention_mass"])
        self.assertLess(m_sal["background_leakage"], m_uni["background_leakage"])

    def test_salient_kd_loss_and_projection_alignment(self) -> None:
        t_logits = [[3.0, 1.0, 0.1], [0.2, 2.8, 0.5]]
        s_logits = [[1.0, 1.0, 1.0], [0.2, 2.7, 0.5]]
        loss_high_on_err = salient_token_kd_loss(s_logits, t_logits, [0.9, 0.1])
        loss_low_on_err = salient_token_kd_loss(s_logits, t_logits, [0.1, 0.9])
        self.assertGreater(loss_high_on_err, loss_low_on_err)

        vis_loss = visual_projection_alignment_loss(
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 0.0], [1.0, 0.0]],
            [0.9, 0.1],
        )
        self.assertAlmostEqual(vis_loss, 0.1, places=5)

    def test_option_parser_and_error_taxonomy(self) -> None:
        self.assertEqual(extract_option_letter("By Ohm's law, Rx = 10kOhm. Answer: G"), "G")
        self.assertIsNone(extract_option_letter("Insufficient spacing to finish sentence"))
        recs = [
            FailureRecord("1", "MMMU_Pro", True, None, "C", 0.6, 0.2, True),
            FailureRecord("2", "MMMU_Pro", True, "A", "D", 0.2, 0.85, True),
            FailureRecord("3", "MMMU_Pro", True, "B", "E", 0.3, 0.30, True),
            FailureRecord("4", "MMMU_Pro", False, "F", "B", 0.8, 0.20, False),
        ]
        self.assertEqual(classify_failure(recs[0]), "option_parsing_error")
        self.assertEqual(classify_failure(recs[1]), "modality_shortcut_prior")
        self.assertEqual(classify_failure(recs[2]), "visual_perception_ocr_miss")
        self.assertEqual(classify_failure(recs[3]), "reasoning_step_error")
        summary = summarize_failures(recs)
        self.assertEqual(summary["modality_shortcut_prior"]["count"], 1.0)

    def test_configs_and_ablations_load(self) -> None:
        cfg = load_config(ROOT / "configs" / "salient_kd.yaml")
        self.assertEqual(cfg.seed, 42)
        self.assertEqual(cfg.distillation["salience_rule"], "hybrid")
        sweeps = build_single_variable_ablations(cfg)
        self.assertEqual(len(sweeps["ablation_a_salience_rule"]), 4)
        self.assertEqual(len(sweeps["ablation_b_topk_temperature"]), 18)
        self.assertEqual(len(sweeps["ablation_c_training_budget"]), 10)


if __name__ == "__main__":
    unittest.main()
