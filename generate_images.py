"""
Step 3: Generate synthetic CXR images using trained LoRA model.

Generates:
  - T2I images (text-to-image) for test set
  - I2I images (image-to-image) at multiple strengths for privacy evaluation

Usage:
    python generate_images.py \\
        --lora_path outputs/lora \\
        --test_csv data/processed/nihcc_cxr8/nihcc_cxr8_test.csv \\
        --output_path outputs/generated \\
        --num_images 200
"""

import argparse
import logging
from pathlib import Path

from omegaconf import OmegaConf

from src.dataset import DatasetFactory
from src.evaluation import ImageGenerator
from src.lora_utils import DataConfig, LoraTrainingConfig, load_t2i_pipe

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

I2I_STRENGTHS = [0.3, 0.5, 0.7, 0.9]


def main(
    lora_path: str,
    test_csv: str,
    output_path: str,
    num_images: int = 200,
    device: str = "cuda",
    batch_size: int = 5,
):
    lora_path = Path(lora_path)
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load LoRA config
    cfg_path = lora_path / "config.yml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"LoRA config not found: {cfg_path}")

    cfg = OmegaConf.structured(LoraTrainingConfig)
    cfg = OmegaConf.merge(cfg, OmegaConf.load(cfg_path))

    lora_weights_path = lora_path / "lora_weights.st"
    if not lora_weights_path.exists():
        raise FileNotFoundError(f"LoRA weights not found: {lora_weights_path}")

    logging.info("Loading LoRA pipeline...")
    t2i_pipe = load_t2i_pipe(cfg, lora_weights_path, device=device)

    generator = ImageGenerator(t2i_pipe, device=device)

    # Load test dataset
    logging.info(f"Loading test dataset from {test_csv}")
    test_dataset = DatasetFactory().get_dataset(
        labels_csv=test_csv,
        labels=list(cfg.data.labels),
    )

    data_cfg = DataConfig(
        data_csv=test_csv,
        image_type=cfg.data.image_type,
        labels=cfg.data.labels,
    )

    test_output = output_path / "test"

    # Step 1: Generate T2I images
    logging.info(f"Generating {num_images} T2I images...")
    generator.generate_dataset_images(
        dataset=test_dataset,
        output_path=str(test_output),
        data_cfg=data_cfg,
        gen_type="t2i",
        num_images=num_images,
        batch_size=batch_size,
    )
    logging.info(f"T2I images saved to {test_output / 't2i'}")

    # Step 2: Generate I2I images at default strength (0.5)
    logging.info(f"Generating {num_images} I2I images at strength=0.5...")
    generator.generate_dataset_images(
        dataset=test_dataset,
        output_path=str(test_output),
        data_cfg=data_cfg,
        gen_type="i2i",
        num_images=num_images,
        batch_size=batch_size,
        strength=0.5,
    )
    logging.info(f"I2I images saved to {test_output / 'i2i'}")

    # Step 3: Generate I2I images at multiple strengths for privacy evaluation
    strength_output = output_path / "strength_variations"
    for strength in I2I_STRENGTHS:
        strength_dir = strength_output / f"strength_{strength:.2f}"
        logging.info(f"Generating I2I images at strength={strength}...")
        generator.generate_dataset_images(
            dataset=test_dataset,
            output_path=str(strength_dir),
            data_cfg=data_cfg,
            gen_type="i2i",
            num_images=num_images,
            batch_size=batch_size,
            strength=strength,
        )
        logging.info(f"Saved strength={strength} images to {strength_dir / 'i2i'}")

    logging.info("Image generation complete.")
    logging.info(f"  Test images: {test_output}")
    logging.info(f"  Strength variations: {strength_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic CXR images with trained LoRA")
    parser.add_argument("--lora_path", required=True, help="Path to trained LoRA output directory")
    parser.add_argument("--test_csv", default="data/processed/nihcc_cxr8/nihcc_cxr8_test.csv")
    parser.add_argument("--output_path", default="outputs/generated")
    parser.add_argument("--num_images", type=int, default=200, help="Number of test images to generate for")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch_size", type=int, default=5)
    args = parser.parse_args()

    main(
        lora_path=args.lora_path,
        test_csv=args.test_csv,
        output_path=args.output_path,
        num_images=args.num_images,
        device=args.device,
        batch_size=args.batch_size,
    )
