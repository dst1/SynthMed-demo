import enum
from dataclasses import dataclass, field
from functools import partial
from typing import Dict, List, Optional, Union

import lightning.pytorch as pl
import timm
import torch
import torchmetrics
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Head configuration
# ---------------------------------------------------------------------------

class HeadType(enum.Enum):
    CLS = 1
    REG = 2


@dataclass
class HeadConfig:
    name: str
    head_type: HeadType
    orig_column_name: str
    class_names: Optional[List[str]] = None
    target_min: Optional[float] = None
    target_max: Optional[float] = None
    nan_value: Optional[float] = None

    @classmethod
    def from_dict(cls, config_dict: Dict) -> "HeadConfig":
        config_dict = dict(config_dict)
        head_type_str = config_dict.pop("head_type")
        try:
            head_type = HeadType[head_type_str.upper()]
        except KeyError:
            raise ValueError(f"Invalid head type: {head_type_str}")
        return cls(head_type=head_type, **config_dict)


# ---------------------------------------------------------------------------
# Metric utilities
# ---------------------------------------------------------------------------

def minmax_denorm(tensor, min_value, max_value):
    return tensor * (max_value - min_value) + min_value


class DenormalizedMetricWrapper(torchmetrics.Metric):
    def __init__(
        self, base_metric: torchmetrics.Metric, min_value: float, max_value: float
    ):
        super().__init__()
        self.base_metric = base_metric
        self.min_value = min_value
        self.max_value = max_value
        self.denorm_fn = partial(minmax_denorm, min_value=min_value, max_value=max_value)

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        self.base_metric.update(self.denorm_fn(preds), self.denorm_fn(targets))

    def compute(self) -> torch.Tensor:
        return self.base_metric.compute()

    def reset(self) -> None:
        self.base_metric.reset()


class MaskedMetric(torchmetrics.Metric):
    def __init__(self, base_metric: torchmetrics.Metric, nan_value: float):
        super().__init__()
        self.base_metric = base_metric
        self.nan_value = nan_value

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        mask = targets != self.nan_value
        if ~mask.any():
            return
        if mask.shape != preds.shape:
            if mask.shape[0] == preds.shape[0]:
                masked_preds = preds[mask, :]
            else:
                raise ValueError(
                    "targets should be same size as predictions or have same batch dim, "
                    f"got preds.shape={preds.shape} targets.shape={targets.shape}"
                )
        else:
            masked_preds = preds[mask]
        masked_targets = targets[mask]
        self.base_metric.update(masked_preds, masked_targets)

    def compute(self) -> torch.Tensor:
        return self.base_metric.compute()

    def reset(self) -> None:
        self.base_metric.reset()


def metric_builder(config: HeadConfig) -> Dict[str, torchmetrics.Metric]:
    kwargs = dict(compute_with_cache=False, compute_on_cpu=True)
    nan_value = config.nan_value

    if config.head_type == HeadType.CLS:
        kwargs.update(task="multiclass", num_classes=len(config.class_names))
        metrics_dict = {
            "AUROC": torchmetrics.AUROC(**kwargs),
        }
    elif config.head_type == HeadType.REG:
        metrics_dict = {
            "mae": torchmetrics.MeanAbsoluteError(**kwargs),
            "pearson": torchmetrics.PearsonCorrCoef(**kwargs),
            "mae_denorm": DenormalizedMetricWrapper(
                torchmetrics.MeanAbsoluteError(**kwargs),
                config.target_min,
                config.target_max,
            ),
        }
    else:
        raise ValueError(f"Unknown head type: {config.head_type}")

    if nan_value:
        metrics_dict = {k: MaskedMetric(v, nan_value) for k, v in metrics_dict.items()}

    return metrics_dict


# ---------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------

class BaseHead(nn.Module):
    def __init__(self, hidden_size, config: HeadConfig):
        super().__init__()
        self.config = config

    def get_metrics(self) -> Dict[str, torchmetrics.Metric]:
        return metric_builder(self.config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ClassificationHead(BaseHead):
    def __init__(self, hidden_size, config: HeadConfig):
        super().__init__(hidden_size, config)
        self.config = config
        self.num_classes = len(config.class_names)
        self.fc = nn.Linear(hidden_size, self.num_classes)

    def loss_fn(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        mask = targets != self.config.nan_value
        if ~mask.any():
            return 0
        masked_predictions = predictions[mask]
        masked_targets = targets[mask]
        return F.cross_entropy(masked_predictions, masked_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


class RegressionHead(BaseHead):
    def __init__(self, hidden_size, config: HeadConfig):
        super().__init__(hidden_size, config)
        self.config = config
        self.fc = nn.Linear(hidden_size, 1)
        self.target_min = config.target_min or 0.0
        self.target_max = config.target_max or 1.0
        self.denorm_fn = partial(
            minmax_denorm, min_value=self.target_min, max_value=self.target_max
        )

    def loss_fn(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        mask = targets != self.config.nan_value
        if ~mask.any():
            return 0
        masked_predictions = predictions[mask]
        masked_targets = targets[mask]
        return F.mse_loss(masked_predictions, masked_targets).to(predictions.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x).squeeze(-1)


def head_builder(
    hidden_size, head_cfg: HeadConfig
) -> Union[ClassificationHead, RegressionHead]:
    if isinstance(head_cfg.head_type, str):
        head_cfg.head_type = HeadType[head_cfg.head_type.upper()]
    if head_cfg.head_type == HeadType.CLS:
        return ClassificationHead(hidden_size, head_cfg)
    elif head_cfg.head_type == HeadType.REG:
        return RegressionHead(hidden_size, head_cfg)
    else:
        raise ValueError(f"Unsupported head type: {head_cfg.head_type}")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass
class MarkerEstimatorConfig:
    timm_model: str = "resnetv2_101x1_bit.goog_in21k"
    lr_base: float = 0.0
    lr_heads: float = 1e-3
    heads_config: Dict[str, HeadConfig] = field(default_factory=dict)


class MarkerEstimator(nn.Module):
    """Base multi-head biomarker estimation model."""

    def __init__(self, config: MarkerEstimatorConfig):
        super().__init__()
        self.base_model = timm.create_model(
            config.timm_model,
            pretrained=True,
            num_classes=0,
        )
        self.base_data_config = timm.data.resolve_model_data_config(self.base_model)
        self.base_transforms = timm.data.create_transform(
            **self.base_data_config, is_training=False
        )

        self.n_feat = self.base_model.head_hidden_size

        self.heads = nn.ModuleDict(
            {
                name: head_builder(
                    self.n_feat,
                    HeadConfig.from_dict(head_config)
                    if isinstance(head_config, dict)
                    else head_config,
                )
                for name, head_config in config.heads_config.items()
            }
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.base_model(x)
        return {name: head(features) for name, head in self.heads.items()}


class LitMarkerEstimator(pl.LightningModule):
    """Lightning wrapper for multi-head biomarker estimator."""

    def __init__(self, model_config: MarkerEstimatorConfig):
        super().__init__()
        self.save_hyperparameters()
        self.config = model_config
        self.clf = MarkerEstimator(model_config)

        self.train_metrics = {}
        self.val_metrics = {}

        for split, metrics_col in [
            ("train", self.train_metrics),
            ("val", self.val_metrics),
        ]:
            for head_name, head in self.clf.heads.items():
                metrics_col[head_name] = torchmetrics.MetricCollection(
                    head.get_metrics(),
                    prefix=f"{head_name}/",
                    postfix=f"/{split}",
                )

        self.train_metrics = nn.ModuleDict(self.train_metrics)
        self.val_metrics = nn.ModuleDict(self.val_metrics)

        self.loss_weights = {}
        for head_name, head in self.clf.heads.items():
            if isinstance(head, ClassificationHead):
                self.loss_weights[head_name] = 0.01
            else:
                self.loss_weights[head_name] = 1.0

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx, "val")

    def __call__(self, inputs):
        inputs = self.clf.base_transforms(inputs)
        return self.clf(inputs)

    def _shared_step(self, batch, batch_idx, stage):
        inputs = batch.pop("pixel_values")
        targets = batch

        outputs = self(inputs)

        total_loss = 0.0
        metrics = self.train_metrics if stage == "train" else self.val_metrics

        for name, head in self.clf.heads.items():
            target = targets[name].squeeze(-1)
            output = outputs[name]

            loss = head.loss_fn(output, target)
            weighted_loss = loss * self.loss_weights[name]
            total_loss += weighted_loss

            self.log(f"{name}/loss/{stage}", loss)
            self.log(f"{name}/weighted_loss/{stage}", weighted_loss)

            metrics[name].update(output, target)

        self.log(f"loss/{stage}", total_loss, prog_bar=True)
        return total_loss

    def on_train_epoch_end(self):
        self._shared_epoch_end("train")

    def on_validation_epoch_end(self):
        self._shared_epoch_end("val")

    def _shared_epoch_end(self, stage):
        metrics = self.train_metrics if stage == "train" else self.val_metrics
        for _, metric_collection in metrics.items():
            self.log_dict(metric_collection.compute())
            metric_collection.reset()

    def configure_optimizers(self):
        params = [
            {"params": self.clf.base_model.parameters(), "lr": self.config.lr_base},
            {"params": self.clf.heads.parameters(), "lr": self.config.lr_heads},
        ]
        return torch.optim.AdamW(params)
