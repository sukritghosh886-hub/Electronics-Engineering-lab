# Salient-Token Distillation for Vision-Language Models (`salient_kd`)

Modular, reproducible PyTorch + HuggingFace implementation of **Salient-Token Knowledge Distillation** for mitigating credit-assignment dilution and text-prior modality shortcuts in Vision-Language Models (VLMs).

## Structure

- `configs/base_config.yaml` — Shared deterministic seed (`42`), teacher/student checkpoints, training step budget (`2000`), and public benchmark splits (`MMMU/MMMU_Pro`, `lmms-lab/AI2D`, `ahmed-masry/ChartQA`).
- `configs/uniform_kd.yaml` — Standard Uniform KD baseline (`top_k_ratio=1.0`, `salience_rule="uniform"`).
- `configs/salient_kd.yaml` — Proposed Salient-Token KD (`salience_rule="hybrid"`, `top_k_ratio=0.35`, `temperature=0.7`).
- `salient_kd/salience.py` — Cross-modal attention-mass scoring, occlusion perturbation-drop scoring, hybrid fusion, and Top-K temperature-scaled weight construction.
- `salient_kd/losses.py` — Salience-weighted KL divergence + cross-entropy distillation loss, visual projector cosine alignment loss, and ROI credit-assignment metrics.
- `salient_kd/data.py` — HuggingFace `datasets` loaders and MMMU-Pro Standard vs. Vision-Only prompt formatters.
- `salient_kd/train.py` — Training CLI supporting `zero_shot`, `uniform_kd`, and `salient_kd`.
- `salient_kd/eval_mmmu_pro.py` — Deterministic evaluation harness tracking accuracy, option-parse success, and visual/reasoning token budgets.
- `salient_kd/error_analysis.py` — Failure-mode taxonomy classifier (`visual_perception_ocr_miss`, `reasoning_step_error`, `modality_shortcut_prior`, `option_parsing_error`).
- `salient_kd/ablations.py` — Single-variable ablation manifest generator.
- `tests/test_salience_and_losses.py` — Unit tests for core math, loss weighting, option parsing, and config inheritance.

## Quick Start

```bash
# 1. Run pure-Python unit tests (zero external GPU dependencies required)
python3 -m unittest discover -s research/tests -v

# 2. Install full GPU training dependencies
pip install -r research/requirements.txt

# 3. Generate single-variable ablation sweep manifest
python3 -m salient_kd.ablations --config configs/salient_kd.yaml

# 4. Train Uniform KD baseline vs Salient-Token KD under fixed 2000-step budget
python3 -m salient_kd.train --config configs/uniform_kd.yaml --mode uniform_kd
python3 -m salient_kd.train --config configs/salient_kd.yaml --mode salient_kd

# 5. Evaluate on MMMU-Pro Standard & Vision-Only splits
python3 -m salient_kd.eval_mmmu_pro --config configs/salient_kd.yaml
```
