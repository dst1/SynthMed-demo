import datetime
import gc
import logging
import os
import pathlib
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, List, Literal, Mapping, Sequence, Union

import numpy as np
import PIL
import pyiqa
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from pyiqa.archs import ssim_arch
from pyiqa.utils.color_util import to_y_channel
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F
from tqdm import tqdm

from src.image_utils import append_metadata, generate_short_filename
from src.lora_utils import DataConfig, get_caption_fn


@lru_cache(maxsize=200)
def _compute_prompt_embedding(prompt: str, pipeline, device):
    with torch.no_grad():
        prompt_embeds, _ = pipeline.encode_prompt(
            prompt=prompt,
            device=device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
        )
        return prompt_embeds


@dataclass
class ImageMetadata:
    name: str
    prompt: str
    type: str  # 't2i' or 'i2i'
    timestamp: str = field(default_factory=lambda: datetime.datetime.now().isoformat())
    image: str = None
    gen_image: str = None
    labels: Sequence[str] = field(default_factory=tuple)
    kwargs: Mapping[str, Any] = field(default_factory=dict)


class ImageGenerator:
    def __init__(self, t2i_pipe, device, height=512, width=512):
        self.t2i_pipe = t2i_pipe
        self.device = device
        self.i2i_pipe = StableDiffusionImg2ImgPipeline(
            vae=t2i_pipe.vae,
            text_encoder=t2i_pipe.text_encoder,
            tokenizer=t2i_pipe.tokenizer,
            unet=t2i_pipe.unet,
            scheduler=t2i_pipe.scheduler,
            safety_checker=t2i_pipe.safety_checker,
            feature_extractor=t2i_pipe.feature_extractor,
            requires_safety_checker=t2i_pipe.config.requires_safety_checker,
        ).to(device)
        self.generator = torch.Generator(device=device).manual_seed(42)
        self.height = height
        self.width = width

        if hasattr(self.t2i_pipe, "enable_vae_slicing"):
            self.t2i_pipe.enable_vae_slicing()
        if hasattr(self.i2i_pipe, "enable_vae_slicing"):
            self.i2i_pipe.enable_vae_slicing()
        if hasattr(self.t2i_pipe, "enable_vae_tiling"):
            self.t2i_pipe.enable_vae_tiling()
        if hasattr(self.i2i_pipe, "enable_vae_tiling"):
            self.i2i_pipe.enable_vae_tiling()

    def _get_cached_embeddings(self, prompts):
        batch_embeddings = [
            _compute_prompt_embedding(prompt, self.t2i_pipe, self.device)
            for prompt in prompts
        ]
        return torch.cat(batch_embeddings, dim=0)

    def generate_t2i(
        self, prompts: Union[str, List[str]], **kwargs
    ) -> List[PIL.Image.Image]:
        if isinstance(prompts, str):
            prompts = [prompts]
        with torch.no_grad():
            prompt_embeds = self._get_cached_embeddings(prompts)
            return self.t2i_pipe(
                prompt_embeds=prompt_embeds,
                generator=self.generator,
                height=self.height,
                width=self.width,
                guidance_scale=2,
                num_inference_steps=50,
                **kwargs,
            ).images

    def generate_i2i(
        self,
        prompts: Union[str, List[str]],
        images: Union[PIL.Image.Image, List[PIL.Image.Image]],
        **kwargs,
    ) -> List[PIL.Image.Image]:
        if isinstance(prompts, str):
            prompts = [prompts]
        if isinstance(images, PIL.Image.Image):
            images = [images]
        if len(prompts) != len(images):
            raise ValueError(
                f"Number of prompts ({len(prompts)}) must match number of images ({len(images)})"
            )
        with torch.no_grad():
            prompt_embeds = self._get_cached_embeddings(prompts)
            return self.i2i_pipe(
                prompt_embeds=prompt_embeds,
                image=images,
                generator=self.generator,
                height=self.height,
                width=self.width,
                guidance_scale=2,
                num_inference_steps=50,
                **kwargs,
            ).images

    def generate_dataset_images(
        self,
        dataset,
        output_path,
        data_cfg: DataConfig,
        gen_type: Literal["t2i", "i2i"],
        num_images=None,
        num_variations=1,
        seed=42,
        batch_size=5,
        **kwargs,
    ):
        if gen_type not in ("t2i", "i2i"):
            raise ValueError(f"Invalid gen_type: {gen_type}")

        if os.path.exists(output_path) and os.listdir(output_path):
            logging.warning(
                f"Output path {output_path} is not empty. Appending metadata..."
            )

        output_path = pathlib.Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        metadata_jsonl_path = output_path / "metadata.jsonl"

        subdir = output_path / gen_type
        subdir.mkdir(parents=True, exist_ok=True)

        self.generator.manual_seed(seed)
        ds = dataset
        if num_images is not None:
            ds = dataset.take(num_images)
            logging.info(f"Limiting to {num_images} images")
        else:
            logging.info(f"Generating for all {len(ds)} images")

        ds = ds.repeat(num_variations).sort("transformed_path")

        get_caption = get_caption_fn(data_cfg.image_type, data_cfg.labels)

        dataloader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda x: x,
            num_workers=0,
        )

        for batch in tqdm(dataloader, desc=f"Generating {gen_type} batches"):
            prompts_batch = [get_caption(example) for example in batch]

            if gen_type == "i2i":
                images_batch = [example["image"].convert("RGB") for example in batch]
                generated_images = self.generate_i2i(
                    prompts_batch, images_batch, **kwargs
                )
            else:
                generated_images = self.generate_t2i(prompts_batch, **kwargs)

            del prompts_batch
            if gen_type == "i2i":
                del images_batch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for gen_img, example in zip(generated_images, batch):
                short_id = generate_short_filename()
                filename = f"{short_id}.png"

                gen_img.save(subdir / filename)
                metadata = ImageMetadata(
                    name=short_id,
                    prompt=get_caption(example),
                    type=gen_type,
                    image=example["transformed_path"],
                    gen_image=str(subdir / filename),
                    labels=list(data_cfg.labels),
                    kwargs=kwargs,
                )
                append_metadata(asdict(metadata), metadata_jsonl_path)


def calculate_psnr(target, pred, max_val: float = 1.0):
    pred = pred.float()
    target = target.float()
    mse = torch.mean((pred - target) ** 2, dim=(-3, -2, -1))
    return torch.where(
        mse == 0,
        100,
        20 * torch.log10(torch.tensor(max_val, device=mse.device))
        - 10 * torch.log10(mse),
    )


def calculate_ssim(target, pred):
    target = convert_tensor_to_ychannel(target)
    pred = convert_tensor_to_ychannel(pred)
    return ssim_arch.ssim(target, pred)


def convert_tensor_to_ychannel(imgs: torch.Tensor) -> torch.Tensor:
    return to_y_channel(imgs.to(torch.float32), out_data_range=1.0, color_space="yiq")


def calculate_ssim_batched(
    real_y_channels: torch.Tensor,
    gen_img: torch.Tensor,
    device: str,
    batch_size: int = 1000,
) -> np.ndarray:
    """SSIM between a generated image and all real images.

    Args:
        real_y_channels: Pre-loaded real image Y-channels [N, 1, H, W] on CPU
        gen_img: Generated RGB image tensor [1, 3, H, W] on any device
        device: Device for SSIM computation
        batch_size: Number of real images per batch

    Returns:
        np.ndarray: SSIM values [N], higher = more similar
    """
    gen_y = convert_tensor_to_ychannel(gen_img.unsqueeze(0)).to(device)

    dists_list = []
    for i in range(0, len(real_y_channels), batch_size):
        real_y_batch = real_y_channels[i : i + batch_size].to(device)
        batch_dists = ssim_arch.ssim(real_y_batch, gen_y).cpu().numpy()
        dists_list.append(batch_dists)

    return np.concatenate(dists_list)


class ImageMetricsCalculator:
    def __init__(self, device):
        self.device = device
        self._lpips = pyiqa.create_metric("lpips", net="vgg", device=device)
        self._fid_scorer = pyiqa.create_metric("fid", device=device)

    def __call__(self, real_image, gen_image):
        results = {
            "ssim": self._ssim_metric(real_image, gen_image).detach().cpu().numpy(),
            "lpips": self._lpips_metric(real_image, gen_image).detach().cpu().numpy(),
            "psnr": self._psnr_metric(real_image, gen_image).detach().cpu().numpy(),
        }
        if results["ssim"].size == 1:
            results["ssim"] = results["ssim"].item()
            results["lpips"] = results["lpips"].item()
            results["psnr"] = results["psnr"].item()
        return results

    def _to_tensor(self, x: PIL.Image.Image) -> torch.Tensor:
        return F.to_tensor(x).unsqueeze(0).to(self.device)

    def _psnr_metric(self, x: PIL.Image.Image, y: PIL.Image.Image) -> torch.Tensor:
        return calculate_psnr(self._to_tensor(x), self._to_tensor(y))

    def _ssim_metric(self, x: PIL.Image.Image, y: PIL.Image.Image) -> torch.Tensor:
        return calculate_ssim(self._to_tensor(x), self._to_tensor(y))

    def _lpips_metric(self, x: PIL.Image.Image, y: PIL.Image.Image) -> torch.Tensor:
        return self._lpips(self._to_tensor(x), self._to_tensor(y))
