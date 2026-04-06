"""
Step 2: Train a multi-head biomarker estimator on CXR images.

Usage:
    python train_estimator.py \\
        --output_path outputs/estimator \\
        --trainer_config configs/estimator.yaml \\
        --trainer_config configs/estimator_heads.yaml \\
        --name my_cxr_estimator
"""

import argparse
import datetime
import os
import pathlib
from dataclasses import dataclass
from functools import partial
from typing import Dict, Optional

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from src.dataset import AugmentationConfig, DatasetFactory, collate_fn
from src.estimator import (
    HeadConfig,
    LitMarkerEstimator,
    MarkerEstimatorConfig,
)
from src.estimator_utils import load_estimator_from_checkpoint


@dataclass
class DataConfig:
    train_csv: str
    val_csv: Optional[str] = None
    image_type: str = "CXR"
    batch_size: int = 32
    num_workers: int = 4
    prefetch_factor: int = 4
    img_size: int = 512
    augmentations: Optional[AugmentationConfig] = None


@dataclass
class TrainerConfig:
    max_steps: int = 10000
    precision: str = "16"
    accelerator: str = "gpu"
    devices: int = 1
    val_check_interval: float = 1.0
    with_early_stopping: bool = True
    monitor_metric: str = "loss/val"
    monitor_mode: str = "min"
    patience: int = 5
    min_steps: int = 2000


@dataclass
class TrainConfig:
    name: str
    output_path: str
    data: DataConfig
    estimator: MarkerEstimatorConfig
    trainer: TrainerConfig
    seed: int = 42


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train multi-head biomarker estimator. Supports multiple config files merged in order."
    )
    parser.add_argument(
        "--output_path", type=str, required=True, help="Path to save model and logs"
    )
    parser.add_argument(
        "--trainer_config",
        type=str,
        action="append",
        required=True,
        help="Path to config file(s). Can be specified multiple times to merge configs.",
    )
    parser.add_argument("--name", type=str, help="Name for run")
    parser.add_argument(
        "--ckpt_path", type=str, help="Path to checkpoint to resume from"
    )
    return parser


def setup_config() -> tuple:
    parser = parse_args()
    args, unknown_args = parser.parse_known_args()

    cli_params = OmegaConf.from_dotlist(unknown_args)

    cfg = OmegaConf.structured(TrainConfig)

    for config_path in args.trainer_config:
        config_file = OmegaConf.load(config_path)
        cfg = OmegaConf.merge(cfg, config_file)

    cfg = OmegaConf.merge(cfg, cli_params)

    cfg.output_path = args.output_path
    cfg.name = (
        args.name
        if args.name
        else f"clf_train_{datetime.datetime.now().strftime('%Y%m%d%-H%M%S')}"
    )

    return cfg, args.ckpt_path


def get_data(
    data_cfg: DataConfig,
    heads_config: Dict[str, HeadConfig],
    output_path: str,
) -> tuple:
    def _get_dataloader(csv_path: str, fold: str, **kwargs) -> DataLoader:
        dataset = DatasetFactory(
            augmentation_config=(data_cfg.augmentations if fold == "train" else None),
        ).get_dataset(
            labels_csv=csv_path,
            labels=list(heads_config.keys()),
            size=data_cfg.img_size,
        )
        dataset.to_csv(os.path.join(output_path, f"{fold}.csv"))
        filtered_labels = [k for k in heads_config.keys() if k in dataset.column_names]

        prefetch = data_cfg.prefetch_factor if data_cfg.num_workers > 0 else None
        return DataLoader(
            dataset,
            batch_size=data_cfg.batch_size,
            num_workers=data_cfg.num_workers,
            prefetch_factor=prefetch,
            shuffle=(fold == "train"),
            drop_last=False,
            collate_fn=partial(collate_fn, labels=filtered_labels),
            **kwargs,
        )

    train_dataloader = _get_dataloader(data_cfg.train_csv, "train")
    val_dataloader = None
    if data_cfg.val_csv:
        val_dataloader = _get_dataloader(data_cfg.val_csv, "val")

    return train_dataloader, val_dataloader


def setup_callbacks(
    ckpt_path: str,
    early_stopping: bool,
    monitor_metric: str = "loss/val",
    monitor_mode: str = "min",
    patience: int = 5,
) -> tuple:
    callbacks = []

    callbacks.append(
        ModelCheckpoint(
            dirpath=ckpt_path,
            save_top_k=1,
        )
    )

    best_model_ckpt = ModelCheckpoint(
        dirpath=ckpt_path,
        monitor=monitor_metric,
        save_top_k=1,
        mode=monitor_mode,
        filename="best-{epoch:02d}-step={step:04d}",
        save_weights_only=False,
    )
    callbacks.append(best_model_ckpt)

    if early_stopping:
        callbacks.append(
            EarlyStopping(
                monitor=monitor_metric,
                patience=patience,
                mode=monitor_mode,
                verbose=True,
            )
        )

    return callbacks, best_model_ckpt


def main(cfg: TrainConfig, ckpt_path: Optional[str] = None) -> None:
    pl.seed_everything(cfg.seed)

    output_path = pathlib.Path(cfg.output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    OmegaConf.save(cfg, output_path / "config.yaml")

    loggers = [
        TensorBoardLogger(save_dir=os.path.join(cfg.output_path, "tensorboard")),
    ]

    print(OmegaConf.to_yaml(cfg))

    train_dataloader, val_dataloader = get_data(
        cfg.data, cfg.estimator.heads_config, str(output_path)
    )

    model = LitMarkerEstimator(cfg.estimator)
    model.clf = torch.compile(model.clf)

    pl_trainer_cfg = OmegaConf.to_container(cfg.trainer, resolve=True)
    pl_trainer_cfg.pop("with_early_stopping")
    pl_trainer_cfg.pop("monitor_metric")
    pl_trainer_cfg.pop("monitor_mode")
    pl_trainer_cfg.pop("patience")

    checkpoint_dir = pathlib.Path(cfg.output_path) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt = None
    if ckpt_path:
        last_ckpt = ckpt_path
        print("Resuming from provided checkpoint: ", last_ckpt)
    else:
        if list(checkpoint_dir.glob("best*.ckpt")):
            last_ckpt = max(checkpoint_dir.glob("best*.ckpt"), key=os.path.getctime)
        elif (checkpoint_dir / "last.ckpt").exists():
            last_ckpt = checkpoint_dir / "last.ckpt"

    if "val_check_interval" in pl_trainer_cfg:
        if pl_trainer_cfg["val_check_interval"] <= 1:
            pl_trainer_cfg["val_check_interval"] = float(
                pl_trainer_cfg["val_check_interval"]
            )
            pl_trainer_cfg["check_val_every_n_epoch"] = 1
        else:
            pl_trainer_cfg["val_check_interval"] = int(
                pl_trainer_cfg["val_check_interval"]
            )
            pl_trainer_cfg["check_val_every_n_epoch"] = None

    callbacks, best_model_ckpt = setup_callbacks(
        ckpt_path=str(checkpoint_dir),
        early_stopping=cfg.trainer.with_early_stopping,
        monitor_metric=cfg.trainer.monitor_metric,
        monitor_mode=cfg.trainer.monitor_mode,
        patience=cfg.trainer.patience,
    )
    trainer = pl.Trainer(
        callbacks=callbacks,
        logger=loggers,
        **pl_trainer_cfg,
    )

    if loggers:
        trainer.logger.log_hyperparams(OmegaConf.to_container(cfg, resolve=True))

    trainer.fit(
        model,
        train_dataloader,
        val_dataloaders=val_dataloader,
        ckpt_path=last_ckpt,
    )

    best_ckpt_path = best_model_ckpt.best_model_path if best_model_ckpt else None
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        best_model = load_estimator_from_checkpoint(cfg.estimator, best_ckpt_path)
        torch.save(best_model.clf.state_dict(), output_path / "final_model.pt")
        print(f"Saved best model from {best_ckpt_path} as final_model.pt")
    else:
        torch.save(model.clf.state_dict(), output_path / "final_model.pt")
        print("Saved current model as final_model.pt (no best checkpoint found)")


if __name__ == "__main__":
    cfg, ckpt_path = setup_config()
    main(cfg, ckpt_path)
