"""
Step 4: Evaluate generated images and produce paper figures.

Produces:
  - fig2a_examples.png       — 4x4 image grid (real | I2I | T2I)
  - fig2b_image_fidelity.png — PSNR/SSIM/LPIPS box plots
  - fig2c_biomarker_preservation.png — correlation bars per head
  - fig6b_reid_attack.png    — re-ID accuracy vs I2I strength
  - fig6c_prediction_correlation.png — Pearson correlation vs strength
"""

import logging
import os
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from tqdm import tqdm

from torchvision.transforms.functional import to_tensor
from src.evaluation import (
    ImageMetricsCalculator,
    calculate_ssim_batched,
    convert_tensor_to_ychannel,
)
from src.image_utils import read_metadata
from src.prediction_utils import (
    generate_embeddings,
    get_predictions_for_generated_images,
    get_predictions_for_image_paths,
    get_predictions_for_strength_variations,
    load_embedding_model,
    load_embeddings_from_parquet,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# Color palette matching paper
PALETTE = {"i2i": "#1f78b4", "t2i": "#33a02c", "real": "#e31a1c"}

# Human-readable head labels
CXR_CORE_LABELS = {
    "age_norm": "Age",
    "gender_cat": "Gender",
    "label_atelectasis": "Atelectasis",
    "label_cardiomegaly": "Cardiomegaly",
    "label_consolidation": "Consolidation",
    "label_edema": "Edema",
    "label_effusion": "Effusion",
    "label_emphysema": "Emphysema",
    "label_fibrosis": "Fibrosis",
    "label_hernia": "Hernia",
    "label_infiltration": "Infiltration",
    "label_mass": "Mass",
    "label_nodule": "Nodule",
    "label_pleural_thickening": "Pleural Thick.",
    "label_pneumonia": "Pneumonia",
    "label_pneumothorax": "Pneumothorax",
}

I2I_STRENGTHS = [0.3, 0.5, 0.7, 0.9]

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _save_figure(output_path: Path, name: str) -> None:
    """Save the current matplotlib figure as PNG and PDF, then close it."""
    plt.tight_layout()
    for fmt in ["png", "pdf"]:
        plt.savefig(
            (output_path / name).with_suffix(f".{fmt}"), dpi=150, bbox_inches="tight"
        )
    plt.close()
    logging.info(f"Saved {name} to {output_path}")


# ---------------------------------------------------------------------------
# Fig 2b — Image fidelity
# ---------------------------------------------------------------------------


def compute_image_fidelity_metrics(
    generated_path: Path,
    device: str = "cuda",
) -> pd.DataFrame:
    """Compute PSNR, SSIM, LPIPS for T2I and I2I vs real images."""
    metadata_path = generated_path / "metadata.jsonl"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.jsonl not found: {metadata_path}")

    metadata = read_metadata(str(metadata_path))
    logging.info(f"Loaded {len(metadata)} metadata entries")

    image_metrics = ImageMetricsCalculator(device=device)

    rows = []
    for entry in tqdm(metadata, desc="Computing image metrics"):
        real_path = entry.get("image")
        gen_path = entry.get("gen_image")
        gen_type = entry.get("type")

        if not real_path or not gen_path:
            continue

        try:
            real_img = Image.open(real_path).convert("RGB")
            gen_img = Image.open(gen_path).convert("RGB")
            metrics = image_metrics(real_img, gen_img)
            rows.append({"type": gen_type, **metrics})
        except Exception as e:
            logging.warning(f"Failed to compute metrics for {gen_path}: {e}")

    df = pd.DataFrame(rows)
    logging.info(
        f"Image fidelity metrics:\n{df.groupby('type')[['psnr', 'ssim', 'lpips']].mean()}"
    )
    return df


def plot_image_fidelity(df: pd.DataFrame, output_path: Path):
    """Fig 2b: Box plots for PSNR/SSIM/LPIPS by generation type."""
    output_path.mkdir(parents=True, exist_ok=True)
    metrics = ["psnr", "ssim", "lpips"]
    gen_types = [t for t in ["i2i", "t2i"] if t in df["type"].values]

    _, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        data_by_type = [df[df["type"] == t][metric].dropna().values for t in gen_types]
        bp = ax.boxplot(data_by_type, patch_artist=True, tick_labels=gen_types)
        for patch, gen_type in zip(bp["boxes"], gen_types):
            patch.set_facecolor(PALETTE.get(gen_type, "#aaaaaa"))
        ax.set_title(metric.upper())
        ax.set_ylabel(metric.upper())

    plt.suptitle("Image Fidelity Metrics")
    _save_figure(output_path, "fig2b_image_fidelity")


# ---------------------------------------------------------------------------
# Fig 2a — Image examples
# ---------------------------------------------------------------------------


def plot_image_examples(generated_path: Path, output_path: Path, n: int = 4):
    """Fig 2a: n×3 grid showing real | I2I | T2I triplets."""
    output_path.mkdir(parents=True, exist_ok=True)
    metadata_path = generated_path / "metadata.jsonl"
    metadata = read_metadata(str(metadata_path))

    # Get pairs by original image path
    by_original: Dict[str, Dict] = {}
    for entry in metadata:
        orig = entry.get("image")
        gen_type = entry.get("type")
        if orig and gen_type in ("i2i", "t2i"):
            if orig not in by_original:
                by_original[orig] = {}
            by_original[orig][gen_type] = entry.get("gen_image")

    # Pick examples that have both i2i and t2i
    examples = [
        (orig, paths)
        for orig, paths in by_original.items()
        if "i2i" in paths and "t2i" in paths
    ][:n]

    if not examples:
        logging.warning("No matched i2i/t2i pairs found for image examples plot")
        return

    _, axes = plt.subplots(len(examples), 3, figsize=(9, 3 * len(examples)))
    if len(examples) == 1:
        axes = [axes]

    col_titles = ["Real", "I2I", "T2I"]
    for row, (orig_path, paths) in enumerate(examples):
        imgs = [
            Image.open(orig_path).convert("RGB"),
            Image.open(paths["i2i"]).convert("RGB"),
            Image.open(paths["t2i"]).convert("RGB"),
        ]
        for col, (img, title) in enumerate(zip(imgs, col_titles)):
            ax = axes[row][col]
            ax.imshow(img, cmap="gray")
            ax.axis("off")
            if row == 0:
                ax.set_title(title, fontsize=12)

    plt.suptitle("Example Images: Real vs Generated")
    _save_figure(output_path, "fig2a_examples")


# ---------------------------------------------------------------------------
# Fig 2c — Biomarker preservation
# ---------------------------------------------------------------------------


def compute_biomarker_preservation(
    generated_path: Path,
    estimator_path: Path,
    device: str = "cuda",
    n_bootstrap: int = 1000,
) -> pd.DataFrame:
    """
    Fig 2c: Compare estimator predictions on real vs generated images.
    Returns per-head Pearson correlation (REG) or agreement rate (CLS).
    """
    # Get predictions for real and generated images
    real_preds_csv = generated_path / "real_predictions.csv"
    real_image_paths = []
    metadata = read_metadata(str(generated_path / "metadata.jsonl"))
    seen = set()
    for entry in metadata:
        p = entry.get("image")
        if p and p not in seen:
            real_image_paths.append(p)
            seen.add(p)

    if not real_image_paths:
        raise ValueError("No real image paths found in metadata")

    # Get predictions
    preds_dict = get_predictions_for_generated_images(
        output_path=generated_path,
        estimator_path=estimator_path,
        image_types=["t2i", "i2i"],
        device=device,
    )

    real_df = get_predictions_for_image_paths(
        image_paths=real_image_paths,
        estimator_path=estimator_path,
        output_csv=real_preds_csv,
        device=device,
    )

    rng = np.random.default_rng(42)
    rows = []
    for gen_type, gen_df in preds_dict.items():
        if "original_image" not in gen_df.columns:
            logging.warning(
                f"No original_image column in {gen_type} predictions, skipping biomarker eval"
            )
            continue

        merged = gen_df.merge(
            real_df.rename(columns={"transformed_path": "original_image"}),
            on="original_image",
            suffixes=("_gen", "_real"),
        )

        head_cols = [c for c in real_df.columns if c != "transformed_path"]
        for head in head_cols:
            gen_col = f"{head}_gen" if f"{head}_gen" in merged.columns else head
            real_col = f"{head}_real" if f"{head}_real" in merged.columns else head

            if gen_col not in merged.columns or real_col not in merged.columns:
                continue

            x = merged[real_col].dropna().values
            y = merged[gen_col].dropna().values
            min_len = min(len(x), len(y))
            if min_len < 10:
                continue
            x, y = x[:min_len], y[:min_len]

            try:
                r, _ = stats.pearsonr(x, y)
                ci = stats.bootstrap(
                    (x, y),
                    lambda a, b: stats.pearsonr(a, b)[0],
                    n_resamples=n_bootstrap,
                    paired=True,
                    random_state=rng,
                    method="percentile",
                ).confidence_interval
                rows.append(
                    {
                        "head": head,
                        "head_label": CXR_CORE_LABELS.get(head, head),
                        "gen_type": gen_type,
                        "pearson": r,
                        "ci_low": ci.low,
                        "ci_high": ci.high,
                    }
                )
            except Exception as e:
                logging.warning(
                    f"Failed to compute correlation for {head}/{gen_type}: {e}"
                )

    return pd.DataFrame(rows)


def plot_biomarker_preservation(df: pd.DataFrame, output_path: Path):
    """Fig 2c: Bar chart with bootstrapped CIs per head."""
    output_path.mkdir(parents=True, exist_ok=True)
    if df.empty:
        logging.warning("No biomarker data to plot")
        return

    heads = df["head_label"].unique()
    gen_types = df["gen_type"].unique()
    n_heads = len(heads)
    n_types = len(gen_types)

    x = np.arange(n_heads)
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(8, n_heads * 0.8), 5))

    for i, gen_type in enumerate(gen_types):
        subset = df[df["gen_type"] == gen_type].set_index("head_label")
        vals = [
            subset.loc[h, "pearson"] if h in subset.index else np.nan for h in heads
        ]
        errs_low = [
            subset.loc[h, "pearson"] - subset.loc[h, "ci_low"]
            if h in subset.index
            else 0
            for h in heads
        ]
        errs_high = [
            subset.loc[h, "ci_high"] - subset.loc[h, "pearson"]
            if h in subset.index
            else 0
            for h in heads
        ]
        offset = (i - (n_types - 1) / 2) * width
        ax.bar(
            x + offset,
            vals,
            width,
            label=gen_type,
            color=PALETTE.get(gen_type, "#aaaaaa"),
            yerr=[errs_low, errs_high],
            capsize=3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(list(heads), rotation=45, ha="right")
    ax.set_ylabel("Pearson r (real vs generated)")
    ax.set_title("Biomarker Preservation")
    ax.legend()
    ax.set_ylim(0, 1.1)
    _save_figure(output_path, "fig2c_biomarker_preservation")


# ---------------------------------------------------------------------------
# Fig 6 — Privacy (re-ID)
# ---------------------------------------------------------------------------


def compute_embeddings(
    test_csv: Path,
    generated_path: Path,
    strength_path: Path,
    output_path: Path,
    device: str = "cuda",
):
    """Extract DINOv2 embeddings for real, T2I, and I2I images at each strength."""
    output_path.mkdir(parents=True, exist_ok=True)

    processor, emb_model = load_embedding_model(device)

    # Real images
    real_embs_file = output_path / "real_embeddings.parquet"
    if not real_embs_file.exists():
        real_paths = pd.read_csv(test_csv)["transformed_path"].tolist()
        logging.info(f"Extracting embeddings for {len(real_paths)} real images...")
        generate_embeddings(
            real_embs_file, real_paths, "real", processor, emb_model, device
        )

    # T2I images
    t2i_file = output_path / "t2i_embeddings.parquet"
    if not t2i_file.exists():
        t2i_dir = generated_path / "t2i"
        if t2i_dir.exists():
            logging.info("Extracting T2I embeddings...")
            generate_embeddings(t2i_file, t2i_dir, "t2i", processor, emb_model, device)

    # I2I at each strength
    for strength in I2I_STRENGTHS:
        i2i_file = output_path / f"i2i_strength_{strength:.2f}_embeddings.parquet"
        if not i2i_file.exists():
            i2i_dir = strength_path / f"strength_{strength:.2f}" / "i2i"
            if i2i_dir.exists():
                logging.info(f"Extracting I2I embeddings at strength={strength}...")
                generate_embeddings(
                    i2i_file,
                    i2i_dir,
                    f"i2i_{strength:.2f}",
                    processor,
                    emb_model,
                    device,
                )

    logging.info(f"Embeddings saved to {output_path}")


def load_image_tensor(image_path: Path) -> torch.Tensor:
    return to_tensor(Image.open(image_path).convert("RGB"))


def compute_reid_metrics(
    strength_path: Path,
    embeddings_path: Path,
    n_bootstrap: int = 1000,
    device: str = "cuda",
    with_ssim: bool = False,
) -> pd.DataFrame | None:
    """
    Fig 6b: Cosine embedding re-ID accuracy for each I2I strength.

    SSIM re-ID is disabled (ENABLE_SSIM_REID=False) — very compute-heavy.
    To enable: set ENABLE_SSIM_REID = True at top of file.
    """
    rows = []

    real_emb_file = embeddings_path / "real_embeddings.parquet"
    if not real_emb_file.exists():
        logging.warning(
            f"Real embeddings not found: {real_emb_file}. Run compute_embeddings first."
        )
        return None

    real_paths, real_embs = load_embeddings_from_parquet(real_emb_file)
    real_embs = real_embs.float()

    for strength in I2I_STRENGTHS:
        i2i_emb_file = (
            embeddings_path / f"i2i_strength_{strength:.2f}_embeddings.parquet"
        )
        if not i2i_emb_file.exists():
            logging.warning(f"Embeddings not found for strength={strength}, skipping")
            continue

        gen_paths, gen_embs = load_embeddings_from_parquet(i2i_emb_file)
        gen_embs = gen_embs.float()

        # Build mapping: generated basename -> original real image path
        metadata = read_metadata(
            str(strength_path / f"strength_{strength:.2f}" / "metadata.jsonl")
        )
        gen_to_real = {
            os.path.basename(entry["gen_image"]): entry["image"] for entry in metadata
        }
        gen_basenames = [os.path.basename(p) for p in gen_paths]

        # For each generated image, find the index of its source real image
        real_path_to_idx = {p: i for i, p in enumerate(real_paths)}
        valid_gen_indices, gt_real_indices = [], []
        for gen_idx, gen_name in enumerate(gen_basenames):
            real_path = gen_to_real.get(gen_name)
            if real_path in real_path_to_idx:
                valid_gen_indices.append(gen_idx)
                gt_real_indices.append(real_path_to_idx[real_path])

        if not valid_gen_indices:
            logging.warning(f"No matched pairs found for strength={strength}")
            continue

        # Compute ranks for each metric in a single pass (mirrors calculate_cross_distances)
        metric_names = ["embedding_cosine"] + (["ssim"] if with_ssim else [])
        ranks = {m: [] for m in metric_names}
        i2i_dir = strength_path / f"strength_{strength:.2f}" / "i2i"

        for gen_idx, real_idx in tqdm(
            zip(valid_gen_indices, gt_real_indices),
            desc=f"Cosine Dist | re-ID strength={strength}",
            total=len(valid_gen_indices),
        ):
            cosine_scores = (
                F.cosine_similarity(gen_embs[gen_idx].unsqueeze(0), real_embs)
                .cpu()
                .numpy()
            )
            ranks["embedding_cosine"].append(
                (np.argsort(-cosine_scores) == real_idx).argmax()
            )

        if with_ssim:
            logging.info(
                f"Pre-loading real Y-channels to CPU for strength={strength}..."
            )
            real_y_channels = torch.stack(
                [
                    convert_tensor_to_ychannel(
                        to_tensor(Image.open(p).convert("RGB")).unsqueeze(0)
                    ).squeeze(0)
                    for p in real_paths
                ]
            )
            for gen_idx, real_idx in tqdm(
                zip(valid_gen_indices, gt_real_indices),
                desc=f"SSIM Dist | re-ID strength={strength}",
                total=len(valid_gen_indices),
            ):
                gen_img = load_image_tensor(i2i_dir / gen_basenames[gen_idx])
                ssim_scores = calculate_ssim_batched(real_y_channels, gen_img, device)
                ranks["ssim"].append((np.argsort(-ssim_scores) == real_idx).argmax())

        # Top-1 accuracy + bootstrap CI, shared logic for all metrics
        rng = np.random.default_rng(42)
        for metric_type, metric_ranks in ranks.items():
            correct = (np.array(metric_ranks) == 0).astype(float)
            ci = stats.bootstrap(
                correct[None],
                np.mean,
                n_resamples=n_bootstrap,
                random_state=rng,
                method="percentile",
            ).confidence_interval
            rows.append(
                {
                    "strength": strength,
                    "metric_type": metric_type,
                    "top1_accuracy": correct.mean(),
                    "lower_ci": ci.low,
                    "upper_ci": ci.high,
                }
            )
            logging.info(
                f"Strength={strength}: {metric_type} re-ID top-1 = {correct.mean():.3f} "
                f"[{ci.low:.3f}, {ci.high:.3f}]"
            )

    return pd.DataFrame(rows)


def plot_reid_curves(df: pd.DataFrame, output_path: Path):
    """Fig 6b: Line chart, x=strength, y=top-1 re-ID accuracy."""
    output_path.mkdir(parents=True, exist_ok=True)
    if df.empty:
        logging.warning("No re-ID data to plot")
        return

    _, ax = plt.subplots(figsize=(6, 4))
    for metric_type, group in df.groupby("metric_type"):
        group = group.sort_values("strength")
        ax.plot(
            group["strength"],
            group["top1_accuracy"],
            "-",
            label=metric_type,
        )
        ax.fill_between(
            group["strength"],
            group["lower_ci"],
            group["upper_ci"],
            alpha=0.2,
            label=metric_type,
        )

    ax.set_xlabel("I2I Strength")
    ax.set_ylabel("Top-1 Re-ID Accuracy")
    ax.set_title("Privacy: Re-Identification Attack vs I2I Strength")
    ax.legend()
    _save_figure(output_path, "fig6b_reid_attack")


# ---------------------------------------------------------------------------
# Fig 6c — Prediction correlation vs strength
# ---------------------------------------------------------------------------


def compute_prediction_correlation_by_strength(
    generated_path: Path,
    strength_path: Path,
    estimator_path: Path,
    device: str = "cuda",
) -> pd.DataFrame:
    """Fig 6c: Pearson correlation between real and I2I predictions vs strength."""
    metadata = read_metadata(str(generated_path / "metadata.jsonl"))
    real_image_paths = list(
        {entry["image"] for entry in metadata if entry.get("image")}
    )
    real_preds_csv = generated_path / "real_predictions_for_strength.csv"

    real_df = get_predictions_for_image_paths(
        image_paths=real_image_paths,
        estimator_path=estimator_path,
        output_csv=real_preds_csv,
        device=device,
    )

    # Get strength variation predictions
    strength_preds = get_predictions_for_strength_variations(
        base_output_path=strength_path,
        estimator_path=estimator_path,
        strengths=I2I_STRENGTHS,
        device=device,
    )

    rows = []
    head_cols = [c for c in real_df.columns if c != "transformed_path"]

    for strength, gen_df in strength_preds.items():
        merged = gen_df.merge(
            real_df,
            left_on="original_image",
            right_on="transformed_path",
            suffixes=("_gen", "_real"),
        )

        for head in head_cols:
            gen_col = f"{head}_gen" if f"{head}_gen" in merged.columns else head
            real_col = f"{head}_real" if f"{head}_real" in merged.columns else head
            if gen_col not in merged.columns or real_col not in merged.columns:
                continue
            x = merged[real_col].dropna().values
            y = merged[gen_col].dropna().values
            min_len = min(len(x), len(y))
            if min_len < 5:
                continue
            x, y = x[:min_len], y[:min_len]
            try:
                r, _ = stats.pearsonr(x, y)
                rows.append(
                    {
                        "strength": strength,
                        "head": head,
                        "head_label": CXR_CORE_LABELS.get(head, head),
                        "pearson": r,
                    }
                )
            except Exception:
                pass

    return pd.DataFrame(rows)


def plot_prediction_correlation(df: pd.DataFrame, output_path: Path):
    """Fig 6c: Line chart, x=strength, y=mean Pearson correlation."""
    output_path.mkdir(parents=True, exist_ok=True)
    if df.empty:
        logging.warning("No prediction correlation data to plot")
        return

    _, ax = plt.subplots(figsize=(8, 6))
    for head_label, group in df.groupby("head_label"):
        ax.plot(
            group["strength"],
            group["pearson"],
            "o-",
            label=head_label,
        )
    ax.set_xlabel("I2I Strength")
    ax.set_ylabel("Mean Pearson r (real vs I2I predictions)")
    ax.set_title("Biomarker Correlation vs I2I Strength")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1, 1))
    _save_figure(output_path, "fig6c_prediction_correlation")


if __name__ == "__main__":
    GENERATED_PATH = Path("outputs/generated/test")
    ESTIMATOR_PATH = Path("outputs/estimator")
    STRENGTH_PATH = Path("outputs/generated/strength_variations")
    OUTPUT_PATH = Path("outputs/figures")

    corr_df = compute_prediction_correlation_by_strength(
        GENERATED_PATH, STRENGTH_PATH, ESTIMATOR_PATH, device="cuda"
    )
    plot_prediction_correlation(corr_df, OUTPUT_PATH)
