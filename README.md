# SynthMed — Minimal Reproducible Example (NIH CXR8)

This standalone example reproduces the core results from the SynthMed paper using the publicly available NIH CXR8 chest X-ray dataset:

- **Fig 2a–c**: Image fidelity (PSNR, SSIM, LPIPS) and biomarker preservation
- **Fig 5b–c**: Privacy evaluation via cosine embedding re-identification across I2I strengths

---

## Quick Start

### 1. Install dependencies

```bash
# GPU (CUDA 11.8) — required for LoRA training and image generation
uv sync --extra cu118

# Or CPU-only (for testing / development)
uv sync --extra cpu

# Activate environment
source .venv/bin/activate
```

### 2. Download & prepare CXR8 data

**Step 1 — Download metadata CSV manually** (no static link available):

1. Go to [NIH Box](https://nihcc.app.box.com/v/ChestXray-NIHCC)
2. Download `Data_Entry_2017_v2020.csv`
3. Place it at `data/raw/cxr8/Data_Entry_2017_v2020.csv`

**Step 2 — Download & extract the first image archive** (5,000 images):

```bash
mkdir -p data/raw/cxr8/images
wget -O data/raw/cxr8/images_001.tar.gz \
    https://nihcc.box.com/shared/static/vfk49d74nhbxq3nqjg0900w5nvkorp5c.gz
tar -xzf data/raw/cxr8/images_001.tar.gz --strip-components=1 -C data/raw/cxr8/images
```

**Step 3 — Prepare the dataset**:

```bash
python prepare_data.py
```

Outputs: `data/processed/nihcc_cxr8/` with train/val/test CSVs and resized 512×512 images.

### 4. Train LoRA

```bash
accelerate launch train_lora.py \
    --output_path outputs/lora \
    --config_files configs/lora.yaml \
    --name cxr_lora
```

Trains SD v1.4 LoRA on CXR images (~5000 steps, ~4–6h on A100).
Output: `outputs/lora/lora_weights.st`

### 5. Train estimator

```bash
python train_estimator.py \
    --output_path outputs/estimator \
    --trainer_config configs/estimator.yaml \
    --trainer_config configs/estimator_heads.yaml \
    --name cxr_estimator
```

Trains a ResNetV2-101 multi-head estimator (~5000 steps).
Output: `outputs/estimator/final_model.pt`

### 6. Generate images

```bash
python generate_images.py \
    --lora_path outputs/lora \
    --test_csv data/processed/nihcc_cxr8/nihcc_cxr8_test.csv \
    --output_path outputs/generated \
    --num_images 200
```

Generates T2I and I2I images at strengths [0.3, 0.5, 0.7, 0.9].

### 7. Evaluate & generate figures

Open `run_example.ipynb` for an interactive Colab-compatible walkthrough.

Saves figures to `outputs/figures/`:
- `fig2a_examples.png`
- `fig2b_image_fidelity.png`
- `fig2c_biomarker_preservation.png`
- `fig6b_reid_attack.png`
- `fig6c_prediction_correlation.png`

---

## File Structure

```
examples/
├── README.md
├── pyproject.toml              # Standalone dependencies
├── prepare_data.py             # Step 0: Prepare CXR8 data
├── train_lora.py               # Step 1: Train LoRA
├── train_estimator.py          # Step 2: Train estimator
├── generate_images.py          # Step 3: Generate T2I + I2I
├── evaluate.py                 # Step 4: Metrics + figures
├── run_example.ipynb           # Notebook to run everything
├── configs/
│   ├── lora.yaml
│   ├── estimator.yaml
│   └── estimator_heads.yaml
└── src/
    ├── dataset.py
    ├── estimator.py
    ├── estimator_utils.py
    ├── lora_utils.py
    ├── image_utils.py
    ├── evaluation.py
    └── prediction_utils.py
```

---

## Notes

- **GPU required** for LoRA training and image generation (CUDA 11.8+)

