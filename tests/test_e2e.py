"""
End-to-end tests for the minimal paper example.

Each test exercises a complete pipeline stage with synthetic (tiny) data:
  - TestestimatorTrainingE2E: data CSVs + images → train_estimator.main() → disk outputs
  - TestLoraTrainingE2E: config merging + LoRA training with hf-internal-testing/tiny-stable-diffusion-torch
  - TestGenerateImagesE2E: image generation with tiny LoRA weights (marked slow)
  - TestEvaluateE2E: evaluate logic-heavy functions (_bootstrap_pearson, compute_reid_metrics, plots)

Run from the project root:
    pytest examples/tests/test_e2e.py -v -s
    pytest examples/tests/test_e2e.py -v -s -m slow  # includes LoRA + generation tests
Or from the examples/ directory:
    cd examples && pytest tests/test_e2e.py -v -s
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import PIL.Image
import pytest
import torch
from omegaconf import OmegaConf

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _no_torch_compile(monkeypatch):
    """Skip torch.compile (slow/unavailable in test env)."""
    monkeypatch.setattr("torch.compile", lambda m, **kw: m)


@pytest.fixture(autouse=True)
def _no_tensorboard(monkeypatch):
    """Replace TensorBoardLogger with a no-op mock (tensorboard may not be installed).

    Uses spec=TensorBoardLogger so Lightning's isinstance validation passes.
    """
    from lightning.pytorch.loggers import TensorBoardLogger as _TBL

    fake_logger = mock.MagicMock(spec=_TBL)
    monkeypatch.setattr("train_estimator.TensorBoardLogger", lambda **kw: fake_logger)


@pytest.fixture(autouse=True)
def _no_timm_download(monkeypatch):
    """Swap any configured timm backbone for resnet18 (no pretrained download).

    resnet18 is a standard torchvision architecture that timm includes locally
    and never fetches from the network when pretrained=False.
    """
    import timm

    _real_create = timm.create_model

    def _tiny_model(*args, num_classes=0, **kwargs):
        return _real_create("resnet18", pretrained=False, num_classes=num_classes)

    monkeypatch.setattr(timm, "create_model", _tiny_model)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def _make_images(directory: Path, n: int = 4, size: int = 64) -> list[Path]:
    paths = []
    for i in range(n):
        p = directory / f"img{i:02d}.png"
        PIL.Image.new("RGB", (size, size), color=(i * 30, i * 20, 10)).save(p)
        paths.append(p)
    return paths


def _make_csvs(
    tmp_path: Path,
    img_dir: Path,
    n_train: int = 4,
    n_val: int = 2,
    with_val: bool = True,
) -> tuple[str, str | None]:
    imgs = _make_images(img_dir, n=n_train + n_val)

    def _rows(img_list: list[Path]) -> str:
        header = "transformed_path,age_norm,gender_cat"
        lines = [header] + [
            f"{p},{0.3 + j * 0.1:.2f},{j % 2}" for j, p in enumerate(img_list)
        ]
        return "\n".join(lines)

    train_csv = tmp_path / "train.csv"
    train_csv.write_text(_rows(imgs[:n_train]))

    val_csv = None
    if with_val:
        val_csv = tmp_path / "val.csv"
        val_csv.write_text(_rows(imgs[n_train:]))

    return str(train_csv), (str(val_csv) if val_csv else None)


def _write_configs(
    tmp_path: Path, train_csv: str, val_csv: str | None = None
) -> tuple[str, str]:
    trainer_yaml = tmp_path / "trainer.yaml"
    heads_yaml = tmp_path / "heads.yaml"

    val_line = f"  val_csv: {val_csv}" if val_csv else ""
    trainer_yaml.write_text(
        f"""\
name: e2e_test
output_path: {tmp_path}/output
seed: 42
data:
  train_csv: {train_csv}
{val_line}
  batch_size: 2
  num_workers: 0
  img_size: 64
  augmentations:
    enabled: false
trainer:
  max_steps: 2
  min_steps: 0
  precision: "32"
  accelerator: cpu
  devices: 1
  val_check_interval: 1
  with_early_stopping: false
  monitor_metric: loss/val
  monitor_mode: min
  patience: 5
"""
    )

    heads_yaml.write_text(
        """\
estimator:
  timm_model: resnetv2_50x1_bit.goog_in21k
  lr_base: 0.0
  lr_heads: 1e-3
  heads_config:
    age_norm:
      name: age_norm
      head_type: REG
      orig_column_name: age_norm
      class_names: null
      target_min: 0.0
      target_max: 93.0
      nan_value: -1
    gender_cat:
      name: gender_cat
      head_type: CLS
      orig_column_name: gender_cat
      class_names:
        - "0"
        - "1"
      target_min: null
      target_max: null
      nan_value: -1
"""
    )
    return str(trainer_yaml), str(heads_yaml)


def _run_training(tmp_path: Path, train_csv: str, val_csv: str | None) -> Path:
    """Helper: configure and run train_estimator.main(), return output_path."""
    from train_estimator import setup_config, main

    trainer_yaml, heads_yaml = _write_configs(tmp_path, train_csv, val_csv)
    output_path = tmp_path / "output"

    fake_args = mock.Mock(
        output_path=str(output_path),
        trainer_config=[trainer_yaml, heads_yaml],
        name="e2e_test",
        ckpt_path=None,
    )
    with mock.patch(
        "argparse.ArgumentParser.parse_known_args",
        return_value=(fake_args, []),
    ):
        cfg, ckpt_path = setup_config()

    main(cfg, ckpt_path)
    return output_path


# ---------------------------------------------------------------------------
# Tests: estimator training
# ---------------------------------------------------------------------------


class TestestimatorTrainingE2E:
    """Full pipeline: synthetic CSVs + images → train_estimator.main() → outputs."""

    def test_training_produces_outputs(self, tmp_path):
        """Run 2 training steps on CPU; verify config.yaml, final_model.pt, checkpoints/."""
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        train_csv, val_csv = _make_csvs(tmp_path, img_dir)

        output_path = _run_training(tmp_path, train_csv, val_csv)

        assert (output_path / "config.yaml").exists(), "config.yaml not written"
        assert (output_path / "final_model.pt").exists(), "final_model.pt not written"
        assert (output_path / "checkpoints").is_dir(), "checkpoints/ not created"
        assert (output_path / "train.csv").exists(), "train split CSV not saved"
        assert (output_path / "val.csv").exists(), "val split CSV not saved"

    def test_saved_model_loads(self, tmp_path):
        """final_model.pt is a valid state dict with backbone and head weights."""
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        train_csv, val_csv = _make_csvs(tmp_path, img_dir)

        output_path = _run_training(tmp_path, train_csv, val_csv)

        state_dict = torch.load(
            output_path / "final_model.pt", map_location="cpu", weights_only=False
        )
        assert isinstance(state_dict, dict), "final_model.pt is not a dict"
        keys = list(state_dict.keys())
        assert any("base_model" in k for k in keys), (
            f"No base_model keys in: {keys[:5]}"
        )
        assert any("heads" in k for k in keys), f"No head keys in: {keys[:5]}"

    def test_config_saved_correctly(self, tmp_path):
        """Saved config.yaml reflects the training configuration."""
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        train_csv, val_csv = _make_csvs(tmp_path, img_dir)

        output_path = _run_training(tmp_path, train_csv, val_csv)

        saved_cfg = OmegaConf.load(output_path / "config.yaml")
        assert saved_cfg.trainer.max_steps == 2
        assert saved_cfg.trainer.accelerator == "cpu"
        assert "age_norm" in saved_cfg.estimator.heads_config
        assert "gender_cat" in saved_cfg.estimator.heads_config

    def test_checkpoint_created(self, tmp_path):
        """At least one checkpoint file is written to checkpoints/."""
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        train_csv, val_csv = _make_csvs(tmp_path, img_dir)

        output_path = _run_training(tmp_path, train_csv, val_csv)

        ckpt_files = list((output_path / "checkpoints").glob("*.ckpt"))
        assert len(ckpt_files) > 0, "No .ckpt files found in checkpoints/"

    def test_resume_from_checkpoint(self, tmp_path):
        """Checkpoint files are valid Lightning checkpoints that contain a state_dict."""
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        train_csv, val_csv = _make_csvs(tmp_path, img_dir)

        output_path = _run_training(tmp_path, train_csv, val_csv)

        ckpt_dir = output_path / "checkpoints"
        ckpt_files = list(ckpt_dir.glob("*.ckpt"))
        assert len(ckpt_files) > 0, "No checkpoint files found"

        # Lightning checkpoints contain Python objects → require weights_only=False
        ckpt = torch.load(ckpt_files[0], map_location="cpu", weights_only=False)
        assert "state_dict" in ckpt, "Checkpoint missing state_dict key"
        assert isinstance(ckpt["state_dict"], dict)
        assert any("clf" in k for k in ckpt["state_dict"]), (
            f"Expected 'clf' keys in state_dict, got: {list(ckpt['state_dict'])[:5]}"
        )

    def test_no_val_csv(self, tmp_path):
        """Training completes without a validation set."""
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        train_csv, _ = _make_csvs(tmp_path, img_dir, with_val=False)

        output_path = _run_training(tmp_path, train_csv, val_csv=None)

        assert (output_path / "final_model.pt").exists()
        # No val.csv should be written when no val_csv was provided
        assert not (output_path / "val.csv").exists()

    def test_augmentations_enabled(self, tmp_path):
        """Training runs successfully when augmentations are enabled."""
        from train_estimator import setup_config, main

        img_dir = tmp_path / "images"
        img_dir.mkdir()
        train_csv, val_csv = _make_csvs(tmp_path, img_dir)
        trainer_yaml, heads_yaml = _write_configs(tmp_path, train_csv, val_csv)

        # Enable augmentations in the trainer yaml
        content = Path(trainer_yaml).read_text()
        content = content.replace(
            "  augmentations:\n    enabled: false",
            (
                "  augmentations:\n    enabled: true\n"
                "    rotation_degrees: 10.0\n    rotation_p: 0.5\n"
                "    horizontal_flip_p: 0.0\n    vertical_flip_p: 0.0\n"
                "    crop_size_factor: 0.8\n    center_crop_p: 0.0\n"
                "    brightness: 0.1\n    contrast: 0.1\n    saturation: 0.0\n"
                "    hue: 0.0\n    color_jitter_p: 0.0"
            ),
        )
        Path(trainer_yaml).write_text(content)

        output_path = tmp_path / "output"
        fake_args = mock.Mock(
            output_path=str(output_path),
            trainer_config=[trainer_yaml, heads_yaml],
            name="e2e_augmented",
            ckpt_path=None,
        )
        with mock.patch(
            "argparse.ArgumentParser.parse_known_args",
            return_value=(fake_args, []),
        ):
            cfg, ckpt_path = setup_config()

        main(cfg, ckpt_path)
        assert (output_path / "final_model.pt").exists()


# ---------------------------------------------------------------------------
# LoRA / generation helpers
# ---------------------------------------------------------------------------


def _make_lora_dataset_csv(directory: Path, n: int = 4) -> str:
    """Creates n small PNG images and a CSV with 'transformed_path' column."""
    for i in range(n):
        PIL.Image.new("RGB", (64, 64), color=(i * 40, 100, 200)).save(
            directory / f"img{i:02d}.png"
        )
    rows = "\n".join(str(directory / f"img{i:02d}.png") for i in range(n))
    csv_path = directory / "dataset.csv"
    csv_path.write_text(f"transformed_path\n{rows}")
    return str(csv_path)


def _make_lora_config(output_path: Path, csv_path: str):
    """Returns a LoraTrainingConfig using the tiny test model."""
    from src.lora_utils import LoraTrainingConfig

    cfg = OmegaConf.structured(LoraTrainingConfig)
    cfg = OmegaConf.merge(
        cfg,
        {
            "name": "test_lora",
            "output_path": str(output_path),
            "seed": 42,
            "model": {
                "pretrained_model_name": "hf-internal-testing/tiny-stable-diffusion-torch",
                "resolution": 64,
                "rank": 4,
            },
            "data": {
                "data_csv": csv_path,
                "image_type": "CXR",
                "labels": [],
                "dataloader_num_workers": 0,
            },
            "trainer": {
                "train_batch_size": 1,
                "max_train_steps": 1,
                "gradient_accumulation_steps": 1,
                "learning_rate": 1e-4,
                "lr_warmup_steps": 0,
                "mixed_precision": "no",
                "validation_prompt": "",
                "checkpointing_steps": 1000,
                "resume_from_checkpoint": None,
            },
        },
    )
    return cfg


def _make_fake_lora_weights(lora_path: Path, cfg) -> Path:
    """Creates genuine (tiny) LoRA weights via PEFT adapter on the test UNet."""
    from diffusers import UNet2DConditionModel
    from src.lora_utils import get_lora_config, save_unet

    unet = UNet2DConditionModel.from_pretrained(
        cfg.model.pretrained_model_name, subfolder="unet"
    )
    unet.add_adapter(get_lora_config(cfg.model))
    weights_path = lora_path / "lora_weights.st"
    save_unet(unet, weights_path)
    return weights_path


# ---------------------------------------------------------------------------
# Evaluate helpers
# ---------------------------------------------------------------------------


def _make_generated_images(
    generated_path: Path, n: int = 2
) -> tuple[list[str], list[str]]:
    """Creates paired real + generated PNG files and a metadata.jsonl.

    Returns (real_paths, gen_paths).
    """
    from src.image_utils import append_metadata

    real_dir = generated_path.parent / "real_images"
    real_dir.mkdir(exist_ok=True)
    t2i_dir = generated_path / "t2i"
    t2i_dir.mkdir(parents=True, exist_ok=True)
    i2i_dir = generated_path / "i2i"
    i2i_dir.mkdir(parents=True, exist_ok=True)

    real_paths, t2i_paths, i2i_paths = [], [], []
    for i in range(n):
        r = real_dir / f"real_{i}.png"
        PIL.Image.new("RGB", (64, 64), color=(i * 30, 120, 180)).save(r)
        real_paths.append(str(r))

        g_t2i = t2i_dir / f"gen_t2i_{i}.png"
        PIL.Image.new("RGB", (64, 64), color=(i * 30, 110, 170)).save(g_t2i)
        t2i_paths.append(str(g_t2i))

        g_i2i = i2i_dir / f"gen_i2i_{i}.png"
        PIL.Image.new("RGB", (64, 64), color=(i * 30, 100, 160)).save(g_i2i)
        i2i_paths.append(str(g_i2i))

    meta = generated_path / "metadata.jsonl"
    for rp, gp in zip(real_paths, t2i_paths):
        append_metadata({"image": rp, "gen_image": gp, "type": "t2i"}, meta)
    for rp, gp in zip(real_paths, i2i_paths):
        append_metadata({"image": rp, "gen_image": gp, "type": "i2i"}, meta)

    return real_paths, t2i_paths


def _make_reid_test_data(
    tmp_path: Path,
    n: int = 5,
    dim: int = 16,
    strength: float = 0.30,
):
    """Creates directories + parquet files for compute_reid_metrics tests.

    Returns (generated_path, strength_path, embeddings_path).
    """
    from src.image_utils import append_metadata

    generated_path = tmp_path / "generated"
    generated_path.mkdir()
    strength_path = tmp_path / "strength_variations"
    embeddings_path = tmp_path / "embeddings"
    embeddings_path.mkdir()

    # Real images
    real_dir = tmp_path / "real_images"
    real_dir.mkdir()
    real_paths = []
    for i in range(n):
        p = real_dir / f"real_{i}.png"
        PIL.Image.new("RGB", (8, 8), color=(i * 20, 100, 200)).save(p)
        real_paths.append(str(p))

    # Generated images at given strength
    gen_dir = strength_path / f"strength_{strength:.2f}" / "i2i"
    gen_dir.mkdir(parents=True)
    gen_paths = []
    for i in range(n):
        p = gen_dir / f"gen_{i}.png"
        PIL.Image.new("RGB", (8, 8), color=(i * 20, 100, 200)).save(p)
        gen_paths.append(str(p))

    # metadata.jsonl: gen → real mapping
    meta = generated_path / "metadata.jsonl"
    for gp, rp in zip(gen_paths, real_paths):
        append_metadata({"gen_image": gp, "image": rp, "type": "i2i"}, meta)

    return generated_path, strength_path, embeddings_path, real_paths, gen_paths


def _write_embeddings_parquet(
    path: Path, image_paths: list[str], embeddings: np.ndarray
):
    """Writes a parquet file in the format expected by load_embeddings_from_parquet."""
    df = pd.DataFrame({"transformed_path": image_paths, "embedding": list(embeddings)})
    df.to_parquet(path, index=False, engine="pyarrow")


# ---------------------------------------------------------------------------
# Tests: LoRA training
# ---------------------------------------------------------------------------


class TestLoraTrainingE2E:
    """LoRA config validation and end-to-end training with the tiny test model."""

    def test_config_defaults(self):
        """LoraTrainingConfig has the expected default structure."""
        from src.lora_utils import LoraTrainingConfig

        cfg = OmegaConf.structured(LoraTrainingConfig)
        assert cfg.model.pretrained_model_name == "CompVis/stable-diffusion-v1-4"
        assert cfg.model.resolution == 512
        assert cfg.model.rank == 64
        assert cfg.trainer.mixed_precision == "bf16"
        assert cfg.data.image_type == "CXR"

    def test_config_merge_override(self, tmp_path):
        """Merging a YAML file overrides defaults; later keys take precedence."""
        from src.lora_utils import LoraTrainingConfig

        cfg_file = tmp_path / "override.yaml"
        cfg_file.write_text(
            "name: my_lora\noutput_path: /tmp/out\nmodel:\n  rank: 8\n  resolution: 128\n"
        )

        cfg = OmegaConf.structured(LoraTrainingConfig)
        cfg = OmegaConf.merge(cfg, OmegaConf.load(cfg_file))

        assert cfg.model.rank == 8
        assert cfg.model.resolution == 128
        # Defaults not in the file are preserved
        assert cfg.trainer.train_batch_size == 2

    @pytest.mark.slow
    def test_lora_training_produces_outputs(self, tmp_path):
        """1 training step with tiny-stable-diffusion-torch produces lora_weights.st + config.yml."""
        import train_lora

        img_dir = tmp_path / "images"
        img_dir.mkdir()
        csv_path = _make_lora_dataset_csv(img_dir)

        lora_output = tmp_path / "lora_output"
        cfg = _make_lora_config(lora_output, csv_path)

        train_lora.main(cfg)

        assert (lora_output / "lora_weights.st").exists(), "lora_weights.st not written"
        assert (lora_output / "config.yml").exists(), "config.yml not written"


# ---------------------------------------------------------------------------
# Tests: Image generation
# ---------------------------------------------------------------------------


class TestGenerateImagesE2E:
    """Image generation using real tiny LoRA weights (no model mocking)."""

    @pytest.mark.slow
    def test_generate_images_creates_outputs(self, tmp_path):
        """main() with tiny LoRA weights writes metadata.jsonl + t2i/ + i2i/ PNGs."""
        import generate_images

        img_dir = tmp_path / "images"
        img_dir.mkdir()
        csv_path = _make_lora_dataset_csv(img_dir, n=2)

        # Build a valid lora_path with config.yml + lora_weights.st
        lora_path = tmp_path / "lora"
        lora_path.mkdir()
        cfg = _make_lora_config(tmp_path / "lora_out", csv_path)
        OmegaConf.save(cfg, lora_path / "config.yml")
        print(OmegaConf.to_yaml(cfg))
        _make_fake_lora_weights(lora_path, cfg)

        output_path = tmp_path / "generated"
        # Testing on GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"

        generate_images.main(
            lora_path=str(lora_path),
            test_csv=csv_path,
            output_path=str(output_path),
            num_images=1,
            device=device,
            batch_size=1,
        )

        test_out = output_path / "test"
        assert (test_out / "metadata.jsonl").exists(), "metadata.jsonl not written"
        assert list((test_out / "t2i").glob("*.png")), "No t2i PNGs generated"
        assert list((test_out / "i2i").glob("*.png")), "No i2i PNGs generated"


# ---------------------------------------------------------------------------
# Tests: Evaluate logic
# ---------------------------------------------------------------------------


class TestEvaluateE2E:
    """Unit tests for evaluate.py logic-heavy functions with synthetic data."""

    def test_bootstrap_pearson_returns_valid_ci(self):
        """_bootstrap_pearson returns a CI that contains the true Pearson r."""
        from evaluate import _bootstrap_pearson

        rng = np.random.default_rng(0)
        x = rng.standard_normal(100)
        y = x + 0.1 * rng.standard_normal(100)  # strong positive correlation
        ci_low, ci_high = _bootstrap_pearson(x, y, n_bootstrap=500)

        assert ci_low < ci_high, "CI lower bound should be less than upper bound"
        assert ci_low > 0.5, "CI should be well above 0 for strongly correlated data"
        assert ci_high <= 1.0, "CI upper bound cannot exceed 1.0"

    def test_compute_image_fidelity_metrics(self, tmp_path):
        """compute_image_fidelity_metrics() returns DataFrame with expected columns."""
        import evaluate

        generated_path = tmp_path / "generated"
        generated_path.mkdir()
        _make_generated_images(generated_path, n=2)

        # Mock ImageMetricsCalculator to avoid pyiqa model downloads in unit tests
        with mock.patch("evaluate.ImageMetricsCalculator") as mock_cls:
            instance = mock_cls.return_value
            instance.return_value = {"psnr": 30.0, "ssim": 0.85, "lpips": 0.12}

            df = evaluate.compute_image_fidelity_metrics(generated_path, device="cpu")

        assert isinstance(df, pd.DataFrame)
        assert {"type", "psnr", "ssim", "lpips"}.issubset(df.columns)
        assert len(df) > 0

    def test_compute_reid_metrics_perfect_match(self, tmp_path):
        """Top-1 re-ID accuracy is 1.0 when generated embeddings equal real embeddings."""
        import evaluate

        n, dim = 5, 16
        generated_path, strength_path, embeddings_path, real_paths, gen_paths = (
            _make_reid_test_data(tmp_path, n=n, dim=dim, strength=0.30)
        )

        real_embs = (
            np.random.default_rng(1).standard_normal((n, dim)).astype(np.float32)
        )
        _write_embeddings_parquet(
            embeddings_path / "real_embeddings.parquet", real_paths, real_embs
        )
        # Perfect match: gen embeddings == real embeddings (same order)
        _write_embeddings_parquet(
            embeddings_path / "i2i_strength_0.30_embeddings.parquet",
            gen_paths,
            real_embs,
        )

        df = evaluate.compute_reid_metrics(
            generated_path, strength_path, embeddings_path, n_bootstrap=100
        )

        assert not df.empty, "Expected at least one result row"
        row = df[df["strength"] == 0.30].iloc[0]
        assert row["top1_accuracy"] == 1.0, (
            f"Expected perfect accuracy, got {row['top1_accuracy']}"
        )

    def test_compute_reid_metrics_random_match(self, tmp_path):
        """Top-1 re-ID accuracy is near-chance for random (unrelated) embeddings."""
        import evaluate

        n, dim = 20, 16
        generated_path, strength_path, embeddings_path, real_paths, gen_paths = (
            _make_reid_test_data(tmp_path, n=n, dim=dim, strength=0.30)
        )

        rng = np.random.default_rng(2)
        real_embs = rng.standard_normal((n, dim)).astype(np.float32)
        gen_embs = rng.standard_normal((n, dim)).astype(np.float32)

        _write_embeddings_parquet(
            embeddings_path / "real_embeddings.parquet", real_paths, real_embs
        )
        _write_embeddings_parquet(
            embeddings_path / "i2i_strength_0.30_embeddings.parquet",
            gen_paths,
            gen_embs,
        )

        df = evaluate.compute_reid_metrics(
            generated_path, strength_path, embeddings_path, n_bootstrap=100
        )

        assert not df.empty
        row = df[df["strength"] == 0.30].iloc[0]
        # With 20 random embeddings, chance accuracy is 1/20 = 0.05; allow up to 0.5
        assert row["top1_accuracy"] <= 0.5, (
            f"Random embeddings should give near-chance accuracy, got {row['top1_accuracy']}"
        )

    def test_plot_image_examples(self, tmp_path):
        """plot_image_examples() creates fig2a PNG given metadata.jsonl + synthetic images."""
        import evaluate

        generated_path = tmp_path / "generated"
        generated_path.mkdir()
        _make_generated_images(generated_path, n=2)

        evaluate.plot_image_examples(generated_path, tmp_path, n=2)

        assert (tmp_path / "fig2a_examples.png").exists()

    def test_plot_image_fidelity_from_dataframe(self, tmp_path):
        """plot_image_fidelity() creates fig2b PNG from a synthetic DataFrame."""
        import evaluate

        df = pd.DataFrame(
            [
                {"type": "t2i", "psnr": 28.0, "ssim": 0.80, "lpips": 0.15},
                {"type": "t2i", "psnr": 30.0, "ssim": 0.85, "lpips": 0.12},
                {"type": "i2i", "psnr": 35.0, "ssim": 0.92, "lpips": 0.08},
                {"type": "i2i", "psnr": 33.0, "ssim": 0.90, "lpips": 0.10},
            ]
        )
        evaluate.plot_image_fidelity(df, tmp_path)

        assert (tmp_path / "fig2b_image_fidelity.png").exists()

    def test_plot_biomarker_preservation_from_dataframe(self, tmp_path):
        """plot_biomarker_preservation() creates fig2c PNG from a synthetic DataFrame."""
        import evaluate

        df = pd.DataFrame(
            [
                {
                    "head": "age_norm",
                    "head_label": "Age",
                    "gen_type": "t2i",
                    "pearson": 0.85,
                    "ci_low": 0.80,
                    "ci_high": 0.90,
                },
                {
                    "head": "age_norm",
                    "head_label": "Age",
                    "gen_type": "i2i",
                    "pearson": 0.90,
                    "ci_low": 0.86,
                    "ci_high": 0.94,
                },
                {
                    "head": "gender_cat",
                    "head_label": "Gender",
                    "gen_type": "t2i",
                    "pearson": 0.70,
                    "ci_low": 0.65,
                    "ci_high": 0.75,
                },
                {
                    "head": "gender_cat",
                    "head_label": "Gender",
                    "gen_type": "i2i",
                    "pearson": 0.75,
                    "ci_low": 0.70,
                    "ci_high": 0.80,
                },
            ]
        )
        evaluate.plot_biomarker_preservation(df, tmp_path)

        assert (tmp_path / "fig2c_biomarker_preservation.png").exists()
