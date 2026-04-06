from pathlib import Path
from typing import Optional, Union

import torch

from src.estimator import LitMarkerEstimator, MarkerEstimatorConfig


def _normalize_state_dict_keys(
    state_dict: dict, is_lightning_checkpoint: bool = False
) -> dict:
    if is_lightning_checkpoint:
        return {k.replace("._orig_mod", ""): v for k, v in state_dict.items()}
    else:
        return {"clf." + k: v for k, v in state_dict.items()}


def load_estimator_from_saved_model(
    model_config: MarkerEstimatorConfig, model_path: Union[str, Path]
) -> LitMarkerEstimator:
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    try:
        state_dict = torch.load(model_path, weights_only=True)
        estimator = LitMarkerEstimator(model_config)
        state_dict = _normalize_state_dict_keys(state_dict, is_lightning_checkpoint=False)
        estimator.load_state_dict(state_dict)
        return estimator
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {model_path}: {e}")


def load_estimator_from_checkpoint(
    model_config: MarkerEstimatorConfig,
    ckpt_path: Union[str, Path],
    map_location: Optional[str] = None,
) -> LitMarkerEstimator:
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    try:
        if map_location:
            lightning_ckpt = torch.load(ckpt_path, weights_only=False, map_location=map_location)
        else:
            lightning_ckpt = torch.load(ckpt_path, weights_only=False)
        print(f"Loaded checkpoint from {ckpt_path}")
        if "state_dict" not in lightning_ckpt:
            raise KeyError("No 'state_dict' found in checkpoint file")
        state_dict = lightning_ckpt["state_dict"]
        estimator = LitMarkerEstimator(model_config)
        state_dict = _normalize_state_dict_keys(state_dict, is_lightning_checkpoint=True)
        estimator.load_state_dict(state_dict)
        return estimator
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint from {ckpt_path}: {e}")


def load_estimator(
    model_config: MarkerEstimatorConfig, path: Union[str, Path]
) -> LitMarkerEstimator:
    path = Path(path)
    if path.suffix == ".pt":
        return load_estimator_from_saved_model(model_config, path)
    elif path.suffix == ".ckpt":
        return load_estimator_from_checkpoint(model_config, path)
    else:
        raise ValueError(f"Unsupported file extension: {path.suffix}. Use .pt or .ckpt")
