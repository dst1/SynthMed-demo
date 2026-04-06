"""
Utilities for extracting predictions from images using trained estimators.
"""

import json
import logging
import os
import pathlib
from pathlib import Path
from typing import Dict, List, Literal, Tuple, Union

import datasets
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers.models.auto.modeling_auto import AutoModel
from transformers.models.auto.processing_auto import AutoProcessor

from src.dataset import get_transforms
from src import estimator_utils
from src.estimator import LitMarkerEstimator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}


def add_metadata_to_predictions(
    df: pd.DataFrame, image_folder: pathlib.Path
) -> pd.DataFrame:
    """Add metadata (original_image) to predictions DataFrame for generated images."""
    try:
        metadata_file = image_folder / "../metadata.jsonl"
        if not metadata_file.exists():
            logging.warning(f"Metadata file {metadata_file} not found, skipping metadata enrichment")
            return df

        image_metadata = open(metadata_file).readlines()
        image_metadata = [json.loads(line) for line in image_metadata]
        image_metadata = {metadata["name"]: metadata for metadata in image_metadata}

        def _get_name(path):
            return os.path.splitext(os.path.basename(path))[0]

        df["original_image"] = [
            image_metadata.get(_get_name(path), {}).get("image", "")
            for path in df["transformed_path"]
        ]

        first_cols = ["original_image", "transformed_path"]
        df = df[first_cols + [col for col in df.columns if col not in first_cols]]

        logging.info(f"Added metadata for {len(df)} predictions")

    except Exception as e:
        logging.warning(f"Failed to add metadata: {e}")

    return df


def load_estimator_and_config(
    estimator_path: Union[str, Path], device: Literal["cpu", "cuda"] = "cuda"
) -> Tuple[LitMarkerEstimator, OmegaConf]:
    """Loads a estimator and its configuration from a specified path."""
    from src.estimator import MarkerEstimatorConfig

    estimator_path = Path(estimator_path)

    cfg = OmegaConf.load(estimator_path / "config.yaml")

    ckpt_path = estimator_path / "final_model.pt"
    model_config = MarkerEstimatorConfig(**OmegaConf.to_container(cfg.estimator, resolve=True))
    estimator = estimator_utils.load_estimator(model_config, ckpt_path)
    estimator.to(device)
    estimator.eval()
    return estimator, cfg


def prediction_collate_fn(examples):
    """Collate function for prediction that preserves image paths."""
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    paths = [example["path"] for example in examples]
    return {"pixel_values": pixel_values, "transformed_path": paths}


def generate_predictions_from_dataloader(
    estimator,
    dataloader,
    device: str = "cuda",
    desc: str = "Generating predictions",
) -> Dict:
    """Generate predictions from a dataloader using a estimator."""
    estimator.to(device)
    estimator.eval()

    all_predictions = {}
    all_metadata = {}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc):
            pixel_values = batch.pop("pixel_values")
            outputs = estimator(pixel_values.to(device))

            for head_name, preds in outputs.items():
                if head_name not in all_predictions:
                    all_predictions[head_name] = []
                all_predictions[head_name].extend(preds.cpu().numpy())

            for key, value in batch.items():
                if key not in all_metadata:
                    all_metadata[key] = []
                if isinstance(value, torch.Tensor):
                    all_metadata[key].extend(value.cpu().numpy().flatten())
                else:
                    all_metadata[key].extend(value)

    for head_name in all_predictions:
        all_predictions[head_name] = np.array(all_predictions[head_name])

    for key in all_metadata:
        if isinstance(all_metadata[key][0], (int, float)):
            all_metadata[key] = np.array(all_metadata[key])

    return {"predictions": all_predictions, "metadata": all_metadata}


def _generate_predictions(
    estimator: LitMarkerEstimator, dataloader: DataLoader, device: str = "cuda"
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    results = generate_predictions_from_dataloader(
        estimator, dataloader, device, desc="Generating predictions"
    )
    predictions = results["predictions"]
    image_paths = results["metadata"]["transformed_path"]
    return predictions, image_paths


def _predictions_to_dataframe(
    predictions: Dict[str, torch.Tensor], image_paths: List[str]
) -> pd.DataFrame:
    df_data = {}
    for k, v in predictions.items():
        if v.ndim == 2:
            df_data[k] = torch.nn.functional.softmax(torch.tensor(v), dim=1)[:, 1].numpy()
        else:
            df_data[k] = v

    df = pd.DataFrame(df_data)
    df["transformed_path"] = image_paths
    return df


def _save_csv(df: pd.DataFrame, output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    logging.info(f"Saved predictions to {output_csv}")


def create_image_dataloader(
    image_paths: List[str], img_size: int = 512, limit: int = -1, batch_size: int = 100
) -> DataLoader:
    if limit > 0:
        image_paths = image_paths[:limit]
        logging.info(f"Limiting to {limit} images")

    logging.info(f"Creating dataloader for {len(image_paths)} images")

    ds = datasets.Dataset.from_dict(
        {"image": image_paths, "path": image_paths}
    ).cast_column("image", datasets.Image())
    ds.set_transform(get_transforms(img_size))

    dataloader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=4,
        shuffle=False,
        drop_last=False,
        collate_fn=prediction_collate_fn,
    )
    return dataloader


def get_image_paths(image_folder: pathlib.Path):
    return sorted(
        [
            str(img.absolute())
            for img in image_folder.iterdir()
            if img.suffix.lower() in IMAGE_EXTENSIONS
        ]
    )


def create_image_folder_dataloader(
    image_folder: pathlib.Path,
    img_size: int = 512,
    limit: int = -1,
    batch_size: int = 100,
) -> DataLoader:
    return create_image_dataloader(
        get_image_paths(image_folder), img_size, limit, batch_size
    )


def _generate_predictions_dataframe(
    image_paths: List[str],
    estimator_path: Union[str, Path],
    device: str = "cuda",
    batch_size: int = 100,
    limit: int = -1,
) -> pd.DataFrame:
    logging.info(f"Loading estimator from {estimator_path}")
    estimator, cfg = load_estimator_and_config(estimator_path, device)

    img_size = cfg.data.get("img_size", 512)
    logging.info(f"Creating dataloader for {len(image_paths)} images")
    dataloader = create_image_dataloader(image_paths, img_size, limit, batch_size)

    logging.info("Generating predictions...")
    predictions, image_paths_processed = _generate_predictions(estimator, dataloader, device)

    df = _predictions_to_dataframe(predictions, image_paths_processed)
    return df


def get_predictions_for_image_paths(
    image_paths: List[str],
    estimator_path: Union[str, Path],
    output_csv: Union[str, Path],
    device: str = "cuda",
    batch_size: int = 100,
    limit: int = -1,
) -> pd.DataFrame:
    output_csv = Path(output_csv)
    df = _generate_predictions_dataframe(image_paths, estimator_path, device, batch_size, limit)
    _save_csv(df, output_csv)
    return df


def get_predictions_for_image_folder(
    image_folder: Union[str, Path],
    estimator_path: Union[str, Path],
    output_csv: Union[str, Path],
    device: str = "cuda",
    batch_size: int = 100,
    limit: int = -1,
) -> pd.DataFrame:
    image_folder = Path(image_folder)
    image_paths = get_image_paths(image_folder)
    logging.info(f"Found {len(image_paths)} images in {image_folder}")
    return get_predictions_for_image_paths(
        image_paths, estimator_path, output_csv, device, batch_size, limit
    )


def get_predictions_for_generated_images(
    output_path: Union[str, Path],
    estimator_path: Union[str, Path],
    image_types: List[str] = ["t2i", "i2i"],
    device: str = "cuda",
    batch_size: int = 100,
) -> Dict[str, pd.DataFrame]:
    output_path = Path(output_path)
    results = {}

    for image_type in image_types:
        image_folder = output_path / image_type
        if not image_folder.exists():
            logging.warning(f"Image folder {image_folder} does not exist, skipping {image_type}")
            continue

        output_csv = output_path / f"{image_type}_predictions.csv"
        df = get_predictions_for_image_folder(image_folder, estimator_path, output_csv, device, batch_size)
        df = add_metadata_to_predictions(df, image_folder)
        _save_csv(df, output_csv)
        results[image_type] = df

    return results


def get_predictions_for_strength_variations(
    base_output_path: Union[str, Path],
    estimator_path: Union[str, Path],
    strengths: List[float],
    device: str = "cuda",
    batch_size: int = 100,
) -> Dict[float, pd.DataFrame]:
    base_output_path = Path(base_output_path)
    results = {}

    for strength in strengths:
        image_folder = base_output_path / f"strength_{strength:.2f}" / "i2i"
        if not image_folder.exists():
            logging.warning(f"Image folder {image_folder} does not exist, skipping strength={strength}")
            continue

        output_csv = base_output_path / f"strength_{strength:.2f}" / f"strength_{strength:.2f}_predictions.csv"
        df = get_predictions_for_image_folder(image_folder, estimator_path, output_csv, device, batch_size)
        df["strength"] = strength
        df = add_metadata_to_predictions(df, image_folder)
        _save_csv(df, output_csv)
        results[strength] = df

    return results


def get_embedding_for_images(
    images_path,
    processor,
    emb_model,
    batch_size: int = 100,
    device: str = "cuda",
) -> List[Dict]:
    if isinstance(images_path, list):
        images = images_path
    else:
        images = get_image_paths(images_path)

    ds = datasets.Dataset.from_dict({"image": images, "path": images}).cast_column(
        "image", datasets.Image(mode="RGB")
    )

    def collate_fn(examples):
        inputs = processor(images=[x["image"] for x in examples], return_tensors="pt")
        inputs["path"] = [x["path"] for x in examples]
        return inputs

    dataloader = DataLoader(
        ds,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=4,
        shuffle=False,
        prefetch_factor=4,
    )

    embeddings = []
    for batch in tqdm(dataloader, desc="Extracting embeddings"):
        with torch.no_grad():
            batch["pixel_values"] = batch["pixel_values"].to(device)
            emb = (
                emb_model(batch["pixel_values"])
                .last_hidden_state.mean(dim=1)
                .cpu()
                .numpy()
            )
            embeddings.extend(
                [
                    {"transformed_path": img, "embedding": emb[i]}
                    for i, img in enumerate(batch["path"])
                ]
            )

    return embeddings


def load_embeddings_from_parquet(
    parquet_path: Union[Path, str], device: str = "cpu"
) -> Tuple:
    parquet_path = Path(parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet file not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)

    if "embedding" not in df.columns:
        raise ValueError(f"Parquet file must contain 'embedding' column. Found: {df.columns.tolist()}")

    return df["transformed_path"], torch.tensor(
        np.stack(df["embedding"].to_numpy(), axis=0), device=device
    )


def generate_embeddings(
    output_path,
    images_path,
    gen_type: str,
    processor,
    model,
    device: str = "cpu",
) -> None:
    embeddings = get_embedding_for_images(images_path, processor, model, device=device)
    embeddings = pd.DataFrame(embeddings)
    embeddings["gen_type"] = gen_type

    embeddings.to_parquet(
        output_path,
        index=False,
        engine="pyarrow",
    )


def load_embedding_model(device: str):
    """Load DINOv2 embedding model and processor."""
    print("Loading embedding model...")
    model_name = "facebook/dinov2-base"
    processor = AutoProcessor.from_pretrained(model_name)
    emb_model = AutoModel.from_pretrained(model_name).to(device)
    emb_model.eval()
    return processor, emb_model
