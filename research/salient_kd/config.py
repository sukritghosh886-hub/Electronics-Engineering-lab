"""Reproducible configuration loader and deterministic seed management."""

from __future__ import annotations

import copy
import json
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

try:
    import yaml  # type: ignore
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

try:
    import numpy as np  # type: ignore
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch  # type: ignore
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class ExperimentConfig:
    experiment_name: str = "salient_kd_base"
    seed: int = 42
    models: Dict[str, Any] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    distillation: Dict[str, Any] = field(default_factory=dict)
    evaluation: Dict[str, Any] = field(default_factory=dict)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _parse_simple_yaml(text: str) -> Dict[str, Any]:
    """Minimal indentation-based YAML fallback when PyYAML is absent."""
    if HAS_YAML:
        return yaml.safe_load(text) or {}
    # Fallback supports JSON-formatted configs or flat key: value blocks
    stripped = text.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    root: Dict[str, Any] = {}
    stack: List[tuple[int, Dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        content = line.strip()
        if content.startswith("- "):
            continue
        if ":" not in content:
            continue
        key, raw_val = content.split(":", 1)
        key = key.strip()
        val_str = raw_val.strip()
        while stack and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if not val_str:
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            if val_str.lower() in {"true", "false"}:
                parsed: Any = val_str.lower() == "true"
            elif val_str.startswith('"') and val_str.endswith('"'):
                parsed = val_str[1:-1]
            else:
                try:
                    parsed = int(val_str) if "." not in val_str and "e" not in val_str.lower() else float(val_str)
                except ValueError:
                    parsed = val_str
            parent[key] = parsed
    return root


def load_config(config_path: str | Path) -> ExperimentConfig:
    path = Path(config_path)
    raw = _parse_simple_yaml(path.read_text(encoding="utf-8"))
    if "inherit" in raw:
        parent_path = path.parent / raw["inherit"]
        parent_raw = _parse_simple_yaml(parent_path.read_text(encoding="utf-8"))
        raw.pop("inherit")
        raw = _deep_merge(parent_raw, raw)

    return ExperimentConfig(
        experiment_name=str(raw.get("experiment_name", "salient_kd")),
        seed=int(raw.get("seed", 42)),
        models=dict(raw.get("models", {})),
        training=dict(raw.get("training", {})),
        distillation=dict(raw.get("distillation", {})),
        evaluation=dict(raw.get("evaluation", {})),
    )


def set_global_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    if HAS_NUMPY:
        np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
