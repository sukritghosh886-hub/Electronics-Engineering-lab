"""Single-variable ablation sweep generator for Salient-Token KD."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List

from .config import ExperimentConfig, load_config


def build_single_variable_ablations(base_cfg: ExperimentConfig) -> Dict[str, List[Dict[str, Any]]]:
    """Generate isolated single-variable experiment configs for required ablations:

    (a) Salience scoring rule: uniform vs attention vs perturbation vs hybrid
    (b) Top-K ratio & softmax temperature threshold sweep
    (c) Training compute / step budget sweep
    """
    sweeps: Dict[str, List[Dict[str, Any]]] = {
        "ablation_a_salience_rule": [],
        "ablation_b_topk_temperature": [],
        "ablation_c_training_budget": [],
    }

    for rule in ("uniform", "attention", "perturbation", "hybrid"):
        sweeps["ablation_a_salience_rule"].append(
            {
                "name": f"rule_{rule}",
                "seed": base_cfg.seed,
                "salience_rule": rule,
                "top_k_ratio": 1.0 if rule == "uniform" else 0.35,
                "temperature": 1.0 if rule == "uniform" else 0.7,
                "max_steps": int(base_cfg.training.get("max_steps", 2000)),
            }
        )

    for top_k in (0.15, 0.25, 0.35, 0.50, 0.75, 1.00):
        for temp in (0.3, 0.7, 1.2):
            sweeps["ablation_b_topk_temperature"].append(
                {
                    "name": f"topk_{int(top_k*100)}_tau_{temp}",
                    "seed": base_cfg.seed,
                    "salience_rule": "hybrid",
                    "top_k_ratio": top_k,
                    "temperature": temp,
                    "max_steps": int(base_cfg.training.get("max_steps", 2000)),
                }
            )

    for steps in (250, 500, 1000, 2000, 4000):
        for mode in ("uniform_kd", "salient_kd"):
            sweeps["ablation_c_training_budget"].append(
                {
                    "name": f"{mode}_steps_{steps}",
                    "seed": base_cfg.seed,
                    "mode": mode,
                    "salience_rule": "uniform" if mode == "uniform_kd" else "hybrid",
                    "top_k_ratio": 1.0 if mode == "uniform_kd" else 0.35,
                    "temperature": 1.0 if mode == "uniform_kd" else 0.7,
                    "max_steps": steps,
                }
            )

    return sweeps


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit single-variable ablation manifest.")
    parser.add_argument("--config", type=str, default="configs/salient_kd.yaml")
    parser.add_argument("--out", type=str, default="configs/ablation_manifest.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = build_single_variable_ablations(cfg)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {sum(len(v) for v in manifest.values())} ablation runs to {out_path}")


if __name__ == "__main__":
    main()
