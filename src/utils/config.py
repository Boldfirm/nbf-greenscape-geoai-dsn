"""YAML configuration loader for the GreenScape GeoAI pipeline."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and normalize class id2label keys to ints."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    classes_cfg = cfg.get("classes")
    if isinstance(classes_cfg, dict) and isinstance(classes_cfg.get("id2label"), dict):
        classes_cfg["id2label"] = {
            int(k): str(v) for k, v in classes_cfg["id2label"].items()
        }

    return cfg
