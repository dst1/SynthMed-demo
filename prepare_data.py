"""
Step 0: Prepare NIH CXR8 dataset.

Expects the following files to already be present in data_dir:
    - Data_Entry_2017_v2020.csv  (metadata — download manually from
      https://nihcc.app.box.com/v/ChestXray-NIHCC)
    - images/                    (PNG files extracted from images_001.tar.gz)

See run_example.ipynb for download instructions.

Usage:
    python prepare_data.py [--data_dir data/raw/cxr8] [--output_dir data/processed/nihcc_cxr8]
"""

import argparse
import logging
from multiprocessing import Pool, cpu_count
from functools import partial
from pathlib import Path
from typing import List, Tuple

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s|%(name)s: %(message)s")

# ---------------------------------------------------------------------------
# Image processing helpers (inlined from prepare_10k_dataset.py)
# ---------------------------------------------------------------------------


def _resize(im: Image.Image, size: int) -> Image.Image:
    """Resize image preserving aspect ratio so shorter side == size."""
    w, h = im.size
    if w < h:
        new_w, new_h = size, int(h * size / w)
    else:
        new_w, new_h = int(w * size / h), size
    return im.resize((new_w, new_h), Image.LANCZOS)


def _center_crop(im: Image.Image, size: int) -> Image.Image:
    """Center-crop image to size x size."""
    w, h = im.size
    left = (w - size) // 2
    top = (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def _process_single_image(image_path: str, image_outpath: str, image_size: int = 512):
    try:
        im = Image.open(image_path)
        im = _resize(im, image_size)
        im = _center_crop(im, image_size)
        im.save(image_outpath)
    except Exception as e:
        logging.warning(f"Failed to process {image_path}: {e}")


def process_images(
    df: pd.DataFrame, image_size: int = 512, num_workers: int = None
) -> pd.DataFrame:
    """Resize and center-crop all images to image_size x image_size."""
    if num_workers is None:
        num_workers = min(cpu_count(), 8)

    image_paths = df["original_path"].map(str).tolist()
    image_transformed_paths = df["transformed_path"].map(str).tolist()

    process_func = partial(_process_single_image, image_size=image_size)
    logging.info(f"Processing {len(image_paths)} images using {num_workers} workers...")
    with Pool(num_workers) as pool:
        pool.starmap(process_func, zip(image_paths, image_transformed_paths))

    logging.info("Processed images saved successfully.")
    return df


# ---------------------------------------------------------------------------
# Label processing (inlined from prepare_nihcc_cxr8_dataset.py)
# ---------------------------------------------------------------------------


def min_max_scale(col: pd.Series, target_min=None, target_max=None, nan_value=-1):
    """Min-max scale a series, returning scaled values and (min, max)."""
    if target_min is None:
        target_min = col.min()
    if target_max is None:
        target_max = col.max()
    col_ = (col - target_min) / (target_max - target_min)
    col_ = col_.fillna(nan_value)
    return col_, float(target_min), float(target_max)


def process_nihcc_cxr8_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to PA view, follow-up==0 and rename columns."""
    df_processed = df[(df["View Position"] == "PA") & (df["Follow-up #"] == 0)].copy()

    df_processed = df_processed.rename(
        columns={
            "Image Index": "image_path",
            "Finding Labels": "finding_labels",
            "Follow-up #": "follow_up_num",
            "Patient ID": "patient_id",
            "Patient Age": "age",
            "Patient Sex": "gender",
            "View Position": "view_position",
        }
    )

    df_processed["image_id"] = df_processed["image_path"].str.replace(
        ".png", "", regex=False
    )
    df_processed["gender"] = df_processed["gender"].replace(
        {"F": "female", "M": "male"}
    )
    df_processed["age"] = pd.to_numeric(df_processed["age"], errors="coerce").astype(
        "Int32"
    )

    return df_processed


def prepare_finding_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Prepare binary columns for each of the 13 finding labels (excludes No Finding)."""
    temp_df = df.copy()
    temp_df["finding_labels_list"] = temp_df["finding_labels"].str.split("|")

    dummy_df = temp_df.explode("finding_labels_list")
    dummy_df = pd.crosstab(dummy_df["image_id"], dummy_df["finding_labels_list"])
    dummy_df = dummy_df.astype("Int8").fillna(0)

    if "No Finding" in dummy_df.columns:
        dummy_df = dummy_df.drop(columns=["No Finding"])

    renamed_cols = {}
    label_columns = []
    for col in dummy_df.columns:
        new_col_name = f"label_{col.lower().replace(' ', '_')}"
        renamed_cols[col] = new_col_name
        label_columns.append(new_col_name)

    dummy_df = dummy_df.rename(columns=renamed_cols)
    df = df.set_index("image_id").join(dummy_df, how="left").reset_index()

    return df, label_columns


def filter_nihcc_cxr8_data(df: pd.DataFrame) -> pd.DataFrame:
    """Subsample normal images to 30% of total to balance dataset."""
    df_normal = df[df["finding_labels"] == "No Finding"]
    df_normal = df_normal.sample(n=int(df.shape[0] * 0.3), random_state=42)
    df_abnormal = df[df["finding_labels"] != "No Finding"]
    df = pd.concat([df_normal, df_abnormal]).sample(
        frac=1.0, replace=False, random_state=42
    )

    logging.info(
        "Labels (total): %s",
        df.loc[:, df.columns.str.startswith("label")]
        .sum(0)
        .sort_values(ascending=False)
        .to_dict(),
    )
    return df


def prep_demog_nihcc(df: pd.DataFrame) -> pd.DataFrame:
    """Add age_norm (REG) and gender_cat (CLS) columns."""
    # Age: min-max normalization
    df["age_norm"], age_min, age_max = min_max_scale(df["age"])
    logging.info(f"Age range: [{age_min}, {age_max}], normalized to [0, 1]")

    # Gender: categorical codes (0=female, 1=male, -1=NaN)
    df["gender_cat"] = (
        df["gender"].astype("category").cat.set_categories(["female", "male"]).cat.codes
    )
    df["gender_cat"] = df["gender_cat"].replace({-1: -1})  # -1 already means NaN

    return df


def get_nihcc_cxr8_image_paths(
    images_path: Path, output_images_path: Path
) -> pd.DataFrame:
    """Build DataFrame of original and transformed image paths."""
    images = list(images_path.glob("*.png"))
    records = [
        {
            "original_path": str(image),
            "image_id": image.stem,
            "transformed_path": str(output_images_path / image.name),
        }
        for image in images
    ]
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(
    data_dir: str = "data/raw/cxr8",
    output_dir: str = "data/processed/nihcc_cxr8",
    image_size: int = 512,
):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images_outpath = output_dir / "images"
    images_outpath.mkdir(parents=True, exist_ok=True)

    metadata_path = data_dir / "Data_Entry_2017_v2020.csv"
    images_path = data_dir / "images"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}\n"
            "Please download Data_Entry_2017_v2020.csv from https://nihcc.app.box.com/v/ChestXray-NIHCC"
        )
    if not images_path.exists() or not any(images_path.glob("*.png")):
        raise FileNotFoundError(
            f"Images directory not found or empty: {images_path}\n"
            "Please download CXR8 images from https://nihcc.app.box.com/v/ChestXray-NIHCC"
        )

    logging.info("Loading NIHCC CXR8 metadata...")
    df_metadata = pd.read_csv(metadata_path)
    logging.info("Metadata shape: %s", df_metadata.shape)

    df_metadata = process_nihcc_cxr8_data(df_metadata)
    logging.info("After PA/follow-up filter: %s", df_metadata.shape)

    df_metadata, label_columns = prepare_finding_labels(df_metadata)
    logging.info("Finding labels prepared: %s label columns", len(label_columns))

    df_metadata = filter_nihcc_cxr8_data(df_metadata)
    logging.info("After normal subsampling: %s", df_metadata.shape)

    df_metadata = prep_demog_nihcc(df_metadata)
    logging.info("Demographics prepared.")

    df_images = get_nihcc_cxr8_image_paths(images_path, images_outpath)
    logging.info("Image paths found: %s", len(df_images))

    df_combined = (
        df_metadata.set_index("image_id")
        .join(df_images.set_index("image_id"), how="inner")
        .reset_index()
    )
    logging.info("Combined dataset: %s", df_combined.shape)

    # Process images (resize + center crop to 512x512)
    df_combined = process_images(df_combined, image_size=image_size)

    df_combined.to_csv(output_dir / "nihcc_cxr8_data.csv", index=False)
    logging.info("Full dataset saved.")

    # Train/val/test split (80/20 train+val / test, then 80/20 train / val)
    train_val_df, test_df = train_test_split(
        df_combined, test_size=0.2, random_state=42
    )
    train_df, val_df = train_test_split(train_val_df, test_size=0.2, random_state=42)

    train_df.to_csv(output_dir / "nihcc_cxr8_train.csv", index=False)
    val_df.to_csv(output_dir / "nihcc_cxr8_val.csv", index=False)
    test_df.to_csv(output_dir / "nihcc_cxr8_test.csv", index=False)

    logging.info(
        "Splits: train=%d, val=%d, test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    logging.info("Data preparation complete. Output: %s", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare NIH CXR8 dataset")
    parser.add_argument(
        "--data_dir", default="data/raw/cxr8", help="Path to raw CXR8 data"
    )
    parser.add_argument(
        "--output_dir", default="data/processed/nihcc_cxr8", help="Output directory"
    )
    parser.add_argument("--image_size", type=int, default=512, help="Target image size")
    args = parser.parse_args()
    main(args.data_dir, args.output_dir, args.image_size)
