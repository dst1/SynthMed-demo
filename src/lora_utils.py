from dataclasses import dataclass, field
from functools import partial
from typing import List, Optional

import numpy as np
import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from omegaconf import MISSING
from peft import LoraConfig
from safetensors.torch import load_file, save_file


def get_weight_dtype(dtype_str: str):
    """Determine the appropriate weight dtype based on mixed precision setting."""
    if dtype_str == "fp16":
        return torch.float16
    elif dtype_str == "bf16":
        return torch.bfloat16
    else:
        return torch.float32


@dataclass
class ModelConfig:
    pretrained_model_name: str = "CompVis/stable-diffusion-v1-4"
    resolution: int = 512
    rank: int = 64


@dataclass
class DataConfig:
    data_csv: str = MISSING
    image_type: str = "CXR"
    labels: List[str] = field(default_factory=lambda: [])
    image_column: str = "image"
    caption_column: str = "text"
    dataloader_num_workers: int = 4


@dataclass
class TrainerConfig:
    # Training parameters
    train_batch_size: int = 2
    max_train_steps: int = 1000
    gradient_accumulation_steps: int = 4

    # Learning parameters
    learning_rate: float = 1e-4
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 500
    max_grad_norm: float = 1.0
    mixed_precision: str = "bf16"

    # Logging and checkpointing
    logging_dir: str = "logs"
    report_to: str = "tensorboard"
    checkpointing_steps: int = 500
    resume_from_checkpoint: Optional[str] = "latest"

    # Validation settings
    validation_prompt: str = "chest xray view=pa"
    num_validation_images: int = 4
    validation_steps: int = 250


@dataclass
class LoraTrainingConfig:
    name: str
    output_path: str
    seed: int = 42
    test_mode: bool = False

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)


def get_lora_config(model_config):
    unet_lora_config = LoraConfig(
        r=model_config.rank,
        lora_alpha=model_config.rank // 2,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    return unet_lora_config


def save_unet(unwrapped_unet, output_path):
    unet_state_dict = unwrapped_unet.state_dict()
    lora_weights = {k: v for k, v in unet_state_dict.items() if "lora" in k}
    save_file(lora_weights, output_path)


def load_unet(cfg, lora_weights_path):
    unet = UNet2DConditionModel.from_pretrained(
        cfg.model.pretrained_model_name, subfolder="unet"
    )
    return load_lora_weights(unet, cfg, lora_weights_path)


def load_lora_weights(unet, cfg, lora_weights_path):
    unet_lora_config = get_lora_config(cfg.model)
    unet.to(dtype=get_weight_dtype(cfg.trainer.mixed_precision))
    unet.add_adapter(unet_lora_config)
    unet.load_state_dict(load_file(lora_weights_path), strict=False)
    return unet


def load_t2i_pipe(cfg, lora_weights_path, device="cuda"):
    weight_dtype = get_weight_dtype(cfg.trainer.mixed_precision)

    t2i_pipe = StableDiffusionPipeline.from_pretrained(
        cfg.model.pretrained_model_name,
        torch_dtype=weight_dtype,
        safety_checker=None,
    )
    t2i_pipe.unet = load_lora_weights(t2i_pipe.unet, cfg, lora_weights_path)
    t2i_pipe.scheduler = DDIMScheduler.from_pretrained(
        cfg.model.pretrained_model_name, subfolder="scheduler"
    )
    t2i_pipe = t2i_pipe.to(device)
    return t2i_pipe


_LABEL_TRANSFORMS = {
    "age": lambda x: f"age={int(x)}",
    "gender": lambda x: f"gender={x}",
    "finding_labels": lambda x: f"demonstrating {x.replace('|', ', ').lower()}",
}


def is_value_nan_friendly(value) -> bool:
    """Checks if a value is NaN-like."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.lower() == "nan"
    try:
        return np.isnan(value)
    except (TypeError, ValueError):
        return False


def get_caption_fn(
    image_type: str = "CXR",
    labels=None,
):
    """Build caption function for CXR images."""

    def caption_fn(example, labels):
        caption = ["chest xray view=pa"]

        if labels is not None:
            assert all([k in example for k in labels])
        else:
            labels = example.keys()

        for k in labels:
            if k in _LABEL_TRANSFORMS and not is_value_nan_friendly(example[k]):
                caption.append(_LABEL_TRANSFORMS[k](example[k]))

        return " ".join(caption)

    return partial(caption_fn, labels=labels)
