from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Gộp đệ quy hai từ điển cấu hình mà không làm mất các khóa lồng nhau."""
    result = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(
    model_cfg_path: str | Path,
    exp_cfg_path: Optional[str | Path] = None,
    base_cfg_path: str | Path = "configs/base.yaml",
) -> Dict[str, Any]:
    """Nạp tuần tự: base.yaml -> model.yaml -> experiment.yaml."""
    cfg = load_yaml(base_cfg_path)
    cfg = deep_merge(cfg, load_yaml(model_cfg_path))
    if exp_cfg_path is not None:
        cfg = deep_merge(cfg, load_yaml(exp_cfg_path))

    base_name = cfg.get("experiment_name", cfg["model"]["type"])
    suffix = cfg.get("experiment_suffix", f"data{cfg['data']['subset_pct']}pct")
    cfg["run_id"] = f"{base_name}_{suffix}_seed{cfg['seed']}"
    return cfg
