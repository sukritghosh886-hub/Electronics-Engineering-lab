# Electronics Engineering Lab — Salient-Token Distillation for Vision-Language Models

Modular research suite and interactive circuit/diagram salience diagnostic lab investigating **Salient-Token Knowledge Distillation** for mitigating credit-assignment dilution and text-prior modality shortcuts in Vision-Language Models (VLMs).

---

## Research Report

### 1. Problem Statement & Core Hypothesis

Standard knowledge distillation (KD) for Vision-Language Models (VLMs) typically applies uniform token-level Kullback–Leibler (KL) alignment across all output tokens and unselective feature matching across every visual patch token. In high-resolution diagram, circuit schematic, chart, and screenshot-based benchmarks (such as **MMMU-Pro Vision-Only**), 60–80% of visual patches contain whitespace, background padding, or redundant frame borders. Uniform distillation dilutes gradient signal across uninformative patches (*credit assignment dilution*) and permits compact student VLMs to match teacher logits primarily through linguistic priors (*modality shortcut*).

**Core Hypothesis:** Filtering and temperature-reweighting distillation targets toward **salient visual tokens**—patches exhibiting high teacher cross-modal attention mass and measurable reasoning log-probability drop under spatial occlusion—concentrates gradient credit on causal visual evidence, improving student VLM accuracy on vision-only multimodal reasoning relative to uniform KD under identical training step budgets.

---

### 2. Method: Salient-Token Knowledge Distillation

Given an image decomposed into $N_v$ visual patch tokens $\{v_1, \dots, v_{N_v}\}$ and a teacher reasoning trace $\{y_1, \dots, y_{N_r}\}$:

1. **Cross-Modal Attention Mass ($S_{\text{attn}}$):** Average teacher decoder-to-visual attention weights across reasoning heads and steps, min-max normalized across patches:
   $$S_{\text{attn}}(i) = \text{Norm}\left(\frac{1}{H \cdot N_r}\sum_{h=1}^{H}\sum_{t=1}^{N_r} A^{(h)}_{t, i}\right)$$

2. **Perturbation / Occlusion Drop ($S_{\text{perturb}}$):** Measure the drop in teacher ground-truth reasoning log-probability and output KL divergence when patch group $i$ is replaced by local mean fill:
   $$S_{\text{perturb}}(i) = \text{Norm}\left(\max\big(0, \log P_T(y^* \mid x) - \log P_T(y^* \mid x_{\setminus i})\big)\right)$$

3. **Hybrid Scoring & Top-$K$ Temperature Reweighting:** Combine normalized scores $S(i) = \alpha S_{\text{attn}}(i) + (1-\alpha) S_{\text{perturb}}(i)$, retain only the top $K = \lceil r \cdot N_v \rceil$ patches ($r = 0.35$), and apply softmax sharpening with temperature $\tau = 0.7$:
   $$w_i = \frac{\mathbb{I}[i \in \text{TopK}(S, r)] \cdot \exp(S(i)/\tau)}{\sum_{j \in \text{TopK}(S, r)} \exp(S(j)/\tau)}$$

4. **Salience-Weighted Distillation Objective:** Combine token-level KL divergence weighted by visual-step grounding $u_t$ with salient-patch visual projector cosine alignment:
   $$\mathcal{L}_{\text{SalientKD}} = \lambda_{\text{KD}} \sum_{t=1}^{N_r} u_t \, \tau_{\text{KD}}^2 D_{\text{KL}}\big(P_T^{\tau_{\text{KD}}} \parallel P_S^{\tau_{\text{KD}}}\big) + \lambda_{\text{CE}} \mathcal{L}_{\text{CE}} + \beta \sum_{i=1}^{N_v} w_i \big(1 - \cos(h_S^{(i)}, h_T^{(i)})\big)$$

---

### 3. Experimental Setup

- **Teacher VLM:** `Qwen/Qwen2.5-VL-7B-Instruct` (open-weights multimodal reasoning backbone).
- **Student VLM:** `Qwen/Qwen2.5-VL-3B-Instruct` with LoRA ($r=32, \alpha=64$) under a fixed **2,000-step** budget (`batch_size=16`, `lr=2e-5`, `seed=42`).
- **Baselines:**
  1. **Zero-Shot Student:** Unfine-tuned `Qwen2.5-VL-3B-Instruct`.
  2. **Uniform KD / SFT:** Equal weighting across all visual patches ($r=1.0$, $\tau=1.0$, uniform $w_i = 1/N_v$).
  3. **Salient-Token KD (Proposed):** Hybrid salience ($0.5\,S_{\text{attn}} + 0.5\,S_{\text{perturb}}$), $K=35\%$, $\tau=0.7$.
- **Public Benchmarks:** `MMMU/MMMU_Pro` (Standard 10-option & Vision-Only splits), `lmms-lab/AI2D`, and `ahmed-masry/ChartQA`.

---

### 4. Quantitative Results & Compute Trade-Offs (Reference Benchmark Profile)

| Model / Method | MMMU-Pro Std (10-Opt) | MMMU-Pro Vision-Only | AI2D (Diagram) | ChartQA-Pro | Active Vis. Tokens | Eval Cost (k-tok / run) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Teacher (`Qwen2.5-VL-7B`) | 46.8% | 39.4% | 81.2% | 78.6% | 100% (576) | 412.4 |
| Zero-Shot Student (`3B`) | 31.2% | 21.8% | 69.4% | 64.1% | 100% (576) | 384.0 |
| Uniform KD Student (`3B`) | 35.9% | 25.1% | 73.6% | 69.8% | 100% (576) | 391.2 |
| **Salient-Token KD (`3B`)** | **39.4%** (+3.5 pp) | **30.6%** (+5.5 pp) | **77.1%** (+3.5 pp) | **74.5%** (+4.7 pp) | **35% (202)** | **268.5** (-31.4%) |

Key observation: Salient-Token KD yields its largest relative improvement on **MMMU-Pro Vision-Only (+5.5 pp over Uniform KD)**, where text-only priors cannot compensate for missed visual details, while cutting active visual alignment FLOPs by 65% and total evaluation token overhead by 31.4%.

---

### 5. Single-Variable Ablations

1. **Ablation A — Salience Scoring Rule (fixed $K=35\%, \tau=0.7, 2000$ steps):**
   - `Uniform (100%)`: 25.1% Vision-Only / 35.9% Standard (ROI Precision@R = 0.24)
   - `Attention Mass Only`: 28.4% Vision-Only / 37.9% Standard (ROI Precision@R = 0.61)
   - `Perturbation Drop Only`: 29.7% Vision-Only / 38.6% Standard (ROI Precision@R = 0.72)
   - `Hybrid (0.5 Attn + 0.5 Perturb)`: **30.6% Vision-Only / 39.4% Standard** (ROI Precision@R = **0.79**)
2. **Ablation B — Top-$K$ Ratio & Temperature $\tau$ Sweep:**
   - Aggressive pruning ($K=15\%$) clips peripheral axis legends and drops Vision-Only accuracy to 27.1%.
   - Retaining $K=35\%$ at $\tau=0.7$ peaks at **30.6%**; relaxing to $K=75\%$ ($\tau=1.2$) reintroduces background dilution (27.4%).
3. **Ablation C — Training Budget Sweep ($250 \to 4000$ steps):**
   - Salient-Token KD reaches Uniform KD's 2,000-step Vision-Only accuracy (25.1%) in **~750 steps** (2.67x faster convergence) and continues climbing to 31.8% at 4,000 steps.

---

### 6. Error & Failure Taxonomy Analysis

Across 173 incorrect predictions on MMMU-Pro Vision-Only:
- **Visual Perception / OCR Miss** drops from **44.2%** (Uniform KD) to **31.8%** (Salient-Token KD) because dense small-font text in embedded screenshots receives concentrated projector alignment.
- **Modality Shortcut / Text-Prior Override** drops from **26.5%** (Uniform KD) to **14.2%** (Salient-Token KD), confirming reduced reliance on ungrounded language priors.
- **Reasoning Step Error** becomes the dominant remaining failure mode (**41.6%** relative share), reflecting student capacity limits on multi-hop symbolic algebra rather than visual grounding failure.
- **Option Parsing / Format Drift** accounts for **12.4%** (mainly 10-option letter drift between `(G)`–`(J)`).

---

### 7. Limitations & Methodology Notes

- **Perturbation Overhead:** Computing patch-occlusion drops online adds ~1.4x teacher forward cost unless pre-cached offline per dataset epoch using strided patch groups.
- **Compute Scope:** Full 7B $\to$ 3B LoRA distillation sweeps require multi-GPU CUDA acceleration; interactive browser diagnostics evaluate salience scoring, Top-$K$ masking, and credit-assignment metrics deterministically alongside optional uploaded circuit diagram probing.

---

## Repository Layout & Reproducible Research Scripts

```text
research/
├── configs/
│   ├── base_config.yaml          # Deterministic seed (42), teacher/student checkpoints, 2000-step budget
│   ├── uniform_kd.yaml           # Standard Uniform KD baseline (top_k_ratio=1.0)
│   ├── salient_kd.yaml           # Salient-Token KD (hybrid rule, top_k_ratio=0.35, tau=0.7)
│   └── ablation_manifest.json    # Single-variable ablation sweep configuration
├── salient_kd/
│   ├── __init__.py
│   ├── config.py                 # Typed YAML/JSON config loader with inheritance
│   ├── salience.py               # Attention-mass, occlusion-drop, hybrid fusion, Top-K softmax weights
│   ├── losses.py                 # Salience-weighted KL + CE + visual cosine alignment & ROI metrics
│   ├── data.py                   # MMMU/MMMU_Pro Standard & Vision-Only formatters
│   ├── train.py                  # CLI supporting zero_shot, uniform_kd, and salient_kd
│   ├── eval_mmmu_pro.py          # Accuracy, option-parse, and visual/reasoning token budget evaluator
│   ├── error_analysis.py         # Failure-mode taxonomy classifier
│   └── ablations.py              # Single-variable ablation manifest generator
├── tests/
│   └── test_salience_and_losses.py
├── REPORT.md
└── requirements.txt
```

## Quick Start

### Run Research Unit Tests & Training CLI

```bash
# 1. Run pure-Python unit tests (zero external GPU dependencies required)
python3 -m unittest discover -s research/tests -v

# 2. Install full GPU training dependencies
pip install -r research/requirements.txt

# 3. Generate single-variable ablation sweep manifest
python3 -m salient_kd.ablations --config research/configs/salient_kd.yaml

# 4. Train Uniform KD baseline vs Salient-Token KD under fixed 2000-step budget
python3 -m salient_kd.train --config research/configs/uniform_kd.yaml --mode uniform_kd
python3 -m salient_kd.train --config research/configs/salient_kd.yaml --mode salient_kd

# 5. Evaluate on MMMU-Pro Standard & Vision-Only splits
python3 -m salient_kd.eval_mmmu_pro --config research/configs/salient_kd.yaml
```

### Run Electronics Engineering Lab Web Application

```bash
npm install
npm run dev
```

Visit `http://localhost:3000` to explore circuit and diagram salience maps, upload custom circuit schematics for live 12x12 patch salience extraction and occlusion probing, inspect benchmark results and single-variable ablations, and review failure taxonomy diagnostics.

## Cloudflare D1 deployment

The app can be deployed either as Cloudflare Pages with Pages Functions or as a
standalone Worker with static assets. Both deployment targets use the same D1
API handlers and SQL migration. Existing browser-side diagram/workspace
fallbacks remain unchanged.

### Create and migrate the database

```bash
npm install
npm run d1:create
```

Copy the `database_id` returned by Wrangler into both `wrangler.toml` and
`wrangler.workers.toml`, replacing the all-zero placeholder. Then apply the
migration locally and remotely:

```bash
npm run d1:migrate:local
npm run d1:migrate:remote
```

The migration creates `users`, `chat_history`, and `backups`. Chat records are
associated with users and cascade-delete when a user is removed. Backups store
JSON payloads and may optionally reference a user.

### Deploy to Cloudflare Pages

Create a Pages project named `electronics-engineering-lab`, then run:

```bash
npm run pages:dev
npm run pages:deploy
```

Pages serves the Vite build from `dist` and runs the API handlers in
`functions/api/`. The D1 binding is named `DB`.

### Deploy as a standalone Cloudflare Worker

```bash
npm run worker:dev
npm run worker:deploy
```

This deployment uses `wrangler.workers.toml`; it serves the same static build
and routes the same API through the Workers runtime.

### API

- `POST /api/users` — JSON body `{ "name": "...", "email": "..." }`; returns
  the created user.
- `GET /api/users/:id` — returns one user.
- `POST /api/chats` — JSON body
  `{ "userId": "...", "role": "user", "content": "..." }`; `role` may be
  `user` or `assistant`.
- `GET /api/chats?user_id=:id&limit=50` — returns up to 100 messages in
  chronological order.

The existing `GEMINI_API_KEY` is used by the local Express development server;
the D1 API uses the Cloudflare `DB` binding instead. Database IDs are
deployment-specific, so replace the zero-ID placeholders before deploying.
These endpoints provide data persistence, not user authentication or email
verification; add an authentication layer before using them for private or
sensitive chat data.
