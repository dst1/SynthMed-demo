from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import datasets
import pandas as pd
import torch
import torchvision.transforms.v2 as transformsV2


@dataclass
class AugmentationConfig:
    """Configuration for data augmentations."""

    enabled: bool = False
    rotation_degrees: float = 15.0
    rotation_p: float = 0.0
    horizontal_flip_p: float = 0.0
    vertical_flip_p: float = 0.0
    crop_size_factor: float = 0.8
    center_crop_p: float = 0.0
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.1
    color_jitter_p: float = 0.0


def collate_fn(examples, labels):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    labels = {
        k: torch.stack([torch.tensor([ex[k]]) for ex in examples]) for k in labels
    }
    return {"pixel_values": pixel_values, **labels}


def compose_transforms(
    img_size: int, augmentation_config: AugmentationConfig | None = None
) -> transformsV2.Compose:
    augmentation_transforms_list = []

    if augmentation_config and augmentation_config.enabled:
        if augmentation_config.center_crop_p > 0:
            crop_h = int(img_size * augmentation_config.crop_size_factor)
            crop_w = int(img_size * augmentation_config.crop_size_factor)
            crop_h = min(crop_h, img_size)
            crop_w = min(crop_w, img_size)
            crop_transform = transformsV2.Compose(
                [
                    transformsV2.CenterCrop((crop_h, crop_w)),
                    transformsV2.Resize((img_size, img_size)),
                ]
            )
            augmentation_transforms_list.append(
                transformsV2.RandomApply(
                    [crop_transform], p=augmentation_config.center_crop_p
                )
            )

        if augmentation_config.rotation_p > 0:
            rot_transform = transformsV2.RandomRotation(
                degrees=augmentation_config.rotation_degrees
            )
            augmentation_transforms_list.append(
                transformsV2.RandomApply(
                    [rot_transform], p=augmentation_config.rotation_p
                )
            )

        if augmentation_config.horizontal_flip_p > 0:
            augmentation_transforms_list.append(
                transformsV2.RandomHorizontalFlip(
                    p=augmentation_config.horizontal_flip_p
                )
            )

        if augmentation_config.vertical_flip_p > 0:
            augmentation_transforms_list.append(
                transformsV2.RandomVerticalFlip(p=augmentation_config.vertical_flip_p)
            )

        if augmentation_config.color_jitter_p > 0:
            cj_transform = transformsV2.ColorJitter(
                brightness=augmentation_config.brightness,
                contrast=augmentation_config.contrast,
                saturation=augmentation_config.saturation,
                hue=augmentation_config.hue,
            )
            augmentation_transforms_list.append(
                transformsV2.RandomApply(
                    [cj_transform], p=augmentation_config.color_jitter_p
                )
            )

    final_transform_list = []

    if not (
        augmentation_config
        and augmentation_config.enabled
        and augmentation_config.center_crop_p > 0
    ):
        final_transform_list.append(transformsV2.Resize((img_size, img_size)))

    final_transform_list.extend(augmentation_transforms_list)

    final_transform_list.extend(
        [
            transformsV2.ToImage(),
            transformsV2.ToDtype(torch.float32, scale=True),
            transformsV2.Normalize([0.5], [0.5]),
        ]
    )

    return transformsV2.Compose(final_transform_list)


def get_transforms(
    img_size: int, augmentation_config: Optional[AugmentationConfig] = None
) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Builds a composed transform function for image processing and augmentation."""
    composed_final_transforms = compose_transforms(img_size, augmentation_config)

    def img_transforms_fn(examples: Dict[str, Any]) -> Dict[str, Any]:
        examples["pixel_values"] = [
            composed_final_transforms(image.convert("RGB"))
            for image in examples["image"]
        ]
        return examples

    return img_transforms_fn


class DatasetFactory:
    """Factory class for creating CXR datasets."""

    def __init__(
        self,
        augmentation_config: Optional[AugmentationConfig] = None,
    ):
        self.augmentation_config = augmentation_config

    def _create_dataset_from_dataframe(self, df, size):
        """Creates a datasets.Dataset from a dataframe."""
        data_dict = df.to_dict("list")
        ds = datasets.Dataset.from_dict(data_dict)
        ds = ds.cast_column("image", datasets.Image())

        img_transform_fn = get_transforms(size, self.augmentation_config)
        ds.set_transform(img_transform_fn)
        return ds

    def get_dataset(self, labels_csv, labels, size=512, **kwargs):
        """
        Create CXR dataset from a CSV with transformed_path column.

        Args:
            labels_csv: Path to labels CSV file
            labels: List of label columns
            size: Image size (default: 512)
        """
        if isinstance(labels, str):
            labels = [labels]

        df = pd.read_csv(labels_csv)

        base_columns = ["transformed_path"]
        df = df[base_columns + [label for label in labels if label in df.columns]]
        df["image"] = df["transformed_path"]

        return self._create_dataset_from_dataframe(df, size)
