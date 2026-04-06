"""
Step 1: Fine-tune Stable Diffusion v1.4 with LoRA on CXR images.

Usage:
    accelerate launch train_lora.py \\
        --output_path outputs/lora \\
        --config_files configs/lora.yaml \\
        --name my_cxr_lora
"""

import argparse
import datetime
import logging
import math
import os
from functools import partial
from pathlib import Path

import datasets
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import (
    AutoencoderKL,
    DDIMScheduler,
    DDPMScheduler,
    DiffusionPipeline,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params
from diffusers.utils.torch_utils import is_compiled_module
from omegaconf import OmegaConf
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

from src.dataset import DatasetFactory, get_transforms
from src.lora_utils import (
    LoraTrainingConfig,
    get_caption_fn,
    get_lora_config,
    get_weight_dtype,
    load_unet,
    save_unet,
)

logger = get_logger(__name__, log_level="INFO")


def parse_args():
    parser = argparse.ArgumentParser(description="Train SD LoRA model on CXR images")
    parser.add_argument(
        "--output_path", type=str, required=True, help="Path to save model and logs"
    )
    parser.add_argument(
        "--config_files",
        type=str,
        action="append",
        required=True,
        help="Path to config file(s) (can be specified multiple times)",
    )
    parser.add_argument("--name", type=str, help="Name for run")
    return parser


def setup_config() -> LoraTrainingConfig:
    parser = parse_args()
    args, unknown_args = parser.parse_known_args()

    cli_params = OmegaConf.from_dotlist(unknown_args)

    merged_config = OmegaConf.create({})
    for config_path in args.config_files:
        config = OmegaConf.load(config_path)
        merged_config = OmegaConf.merge(merged_config, config)

    cfg = OmegaConf.structured(LoraTrainingConfig)
    print(f"Loaded config: {OmegaConf.to_yaml(merged_config)}")
    cfg = OmegaConf.merge(cfg, merged_config, cli_params)

    cfg.output_path = args.output_path
    cfg.name = (
        args.name
        if args.name
        else f"lora_train_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    return cfg


def log_validation(
    pipeline, cfg, accelerator, step, images_path, is_final_validation=False
):
    logger.info(
        f"Running validation... Generating {cfg.trainer.num_validation_images} images with prompt: "
        f"{cfg.trainer.validation_prompt}."
    )
    ddim = DDIMScheduler.from_pretrained(
        cfg.model.pretrained_model_name, subfolder="scheduler"
    )
    pipeline.scheduler = ddim
    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)
    generator = torch.Generator(device=accelerator.device)
    if cfg.seed is not None:
        generator = generator.manual_seed(cfg.seed)
    images = []
    autocast_ctx = torch.autocast(accelerator.device.type)

    with autocast_ctx:
        for _ in tqdm(
            range(cfg.trainer.num_validation_images),
            desc="Generating validation images",
        ):
            images.append(
                pipeline(
                    cfg.trainer.validation_prompt,
                    num_inference_steps=50,
                    guidance_scale=2,
                    width=cfg.model.resolution,
                    height=cfg.model.resolution,
                    generator=generator,
                ).images[0]
            )

    for tracker in accelerator.trackers:
        phase_name = "test" if is_final_validation else "validation"
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(phase_name, np_images, step, dataformats="NHWC")

    images_path.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images):
        img_path = images_path / f"step-{step:06d}_val_img-{i + 1}.png"
        img.save(img_path)
    return images


def get_accelerator(cfg):
    logging_dir = Path(cfg.output_path, cfg.trainer.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=cfg.output_path, logging_dir=logging_dir, total_limit=10
    )
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.trainer.gradient_accumulation_steps,
        mixed_precision=cfg.trainer.mixed_precision,
        log_with="tensorboard",
        project_config=accelerator_project_config,
    )

    def unwrap_model_fn(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    return accelerator, unwrap_model_fn


def setup_logging(accelerator):
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    datasets.utils.logging.set_verbosity_warning()
    transformers.utils.logging.set_verbosity_warning()
    diffusers.utils.logging.set_verbosity_info()


def log_trainable_parameters(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"trainable params: {trainable_params:,d} || all params: {all_params:,d} "
        f"|| trainable%: {100 * trainable_params / all_params:.4f}"
    )


def setup_models(model_config, accelerator):
    pretrained_model_name = model_config.pretrained_model_name
    weight_dtype = get_weight_dtype(accelerator.mixed_precision)

    noise_scheduler = DDPMScheduler.from_pretrained(
        pretrained_model_name, subfolder="scheduler"
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        pretrained_model_name, subfolder="tokenizer"
    )
    text_encoder = CLIPTextModel.from_pretrained(
        pretrained_model_name, subfolder="text_encoder"
    )
    vae = AutoencoderKL.from_pretrained(pretrained_model_name, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(pretrained_model_name, subfolder="unet")

    for model in (unet, vae, text_encoder):
        model.requires_grad_(False)
        model.to(accelerator.device, dtype=weight_dtype)

    unet_lora_config = get_lora_config(model_config)
    unet.add_adapter(unet_lora_config)
    cast_training_params(unet, dtype=torch.float32)
    log_trainable_parameters(unet)

    lora_layers = filter(lambda p: p.requires_grad, unet.parameters())
    return (
        noise_scheduler,
        tokenizer,
        text_encoder,
        unet,
        vae,
        lora_layers,
        weight_dtype,
    )


def tokenize_captions_fn(examples, tokenizer, caption_fn):
    captions = []
    for i in range(len(examples["image"])):
        captions.append(caption_fn({k: examples[k][i] for k in examples}))

    inputs = tokenizer(
        captions,
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    examples["captions"] = captions
    examples["input_ids"] = inputs.input_ids
    return examples


def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    input_ids = torch.stack([example["input_ids"] for example in examples])
    return {"pixel_values": pixel_values, "input_ids": input_ids}


def _train_step(
    step,
    batch,
    vae,
    noise_scheduler,
    text_encoder,
    unet,
    accelerator,
    lora_layers,
    optimizer,
    lr_scheduler,
    cfg,
    weight_dtype,
):
    latents = vae.encode(
        batch["pixel_values"].to(dtype=weight_dtype)
    ).latent_dist.sample()
    latents = latents * vae.config.scaling_factor

    noise = torch.randn_like(latents)
    bsz = latents.shape[0]
    timesteps = torch.randint(
        0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
    ).long()

    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
    encoder_hidden_states = text_encoder(batch["input_ids"], return_dict=False)[0]

    if noise_scheduler.config.prediction_type == "epsilon":
        target = noise
    elif noise_scheduler.config.prediction_type == "v_prediction":
        target = noise_scheduler.get_velocity(latents, noise, timesteps)
    else:
        raise ValueError(
            f"Unknown prediction type {noise_scheduler.config.prediction_type}"
        )

    model_pred = unet(
        noisy_latents, timesteps, encoder_hidden_states, return_dict=False
    )[0]
    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

    accelerator.backward(loss)
    if accelerator.sync_gradients:
        accelerator.clip_grad_norm_(lora_layers, cfg.trainer.max_grad_norm)
    optimizer.step()
    lr_scheduler.step()
    optimizer.zero_grad()

    return loss


def _maybe_checkpoint(global_step, accelerator, cfg, output_path, unwrap_model, unet):
    if accelerator.sync_gradients and accelerator.is_main_process:
        if global_step % cfg.trainer.checkpointing_steps == 0 and global_step != 0:
            save_path = output_path / f"checkpoint-{global_step}"
            accelerator.save_state(save_path)
            save_unet(unwrap_model(unet), save_path / "lora_weights.st")
            logger.info(f"Saved state to {save_path}")


def _run_validation(
    cfg, unwrap_model, unet, weight_dtype, accelerator, global_step, images_path
):
    pipeline = DiffusionPipeline.from_pretrained(
        cfg.model.pretrained_model_name,
        unet=unwrap_model(unet),
        torch_dtype=weight_dtype,
        safety_checker=None,
    )
    _ = log_validation(pipeline, cfg, accelerator, global_step, images_path)
    del pipeline
    torch.cuda.empty_cache()


def _handle_resume_from_checkpoint(
    cfg, output_path, accelerator, num_update_steps_per_epoch
):
    global_step = 0
    first_epoch = 0
    initial_global_step = 0

    if cfg.trainer.resume_from_checkpoint:
        if cfg.trainer.resume_from_checkpoint != "latest":
            path = os.path.basename(cfg.trainer.resume_from_checkpoint)
        else:
            dirs = [d for d in os.listdir(output_path) if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print("No checkpoint found. Starting fresh training run.")
            cfg.trainer.resume_from_checkpoint = None
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(output_path, path))
            global_step = int(path.split("-")[1])
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    return global_step, first_epoch, initial_global_step


def main(cfg):
    output_path = Path(cfg.output_path)

    accelerator, unwrap_model = get_accelerator(cfg)
    setup_logging(accelerator)
    images_path = output_path / cfg.trainer.logging_dir / "validation_images"

    os.makedirs(output_path, exist_ok=True)
    os.makedirs(images_path, exist_ok=True)

    logger.info(OmegaConf.to_container(cfg))
    OmegaConf.save(cfg, output_path / "config.yml")

    set_seed(cfg.seed)

    if accelerator.is_main_process:
        accelerator.init_trackers("synthretina-lora", config={}, init_kwargs={})

    (noise_scheduler, tokenizer, text_encoder, unet, vae, lora_layers, weight_dtype) = (
        setup_models(cfg.model, accelerator)
    )

    optimizer = torch.optim.AdamW(lora_layers, lr=cfg.trainer.learning_rate)

    train_dataset = DatasetFactory().get_dataset(
        cfg.data.data_csv, labels=cfg.data.labels
    )

    tokenize_captions = partial(
        tokenize_captions_fn,
        tokenizer=tokenizer,
        caption_fn=get_caption_fn(cfg.data.image_type, labels=None),
    )
    img_transforms = get_transforms(cfg.model.resolution)

    def transforms(examples):
        examples = tokenize_captions(examples)
        examples = img_transforms(examples)
        return examples

    with accelerator.main_process_first():
        train_dataset.set_transform(transforms)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=cfg.trainer.train_batch_size,
        num_workers=cfg.data.dataloader_num_workers,
    )

    num_warmup_steps_for_scheduler = (
        cfg.trainer.lr_warmup_steps * accelerator.num_processes
    )
    num_training_steps_for_scheduler = (
        cfg.trainer.max_train_steps * accelerator.num_processes
    )

    lr_scheduler = get_scheduler(
        cfg.trainer.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps_for_scheduler,
        num_training_steps=num_training_steps_for_scheduler,
    )

    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler
    )
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / cfg.trainer.gradient_accumulation_steps
    )
    num_train_epochs = math.ceil(
        cfg.trainer.max_train_steps / num_update_steps_per_epoch
    )

    total_batch_size = (
        cfg.trainer.train_batch_size
        * accelerator.num_processes
        * cfg.trainer.gradient_accumulation_steps
    )
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {num_train_epochs}")
    logger.info(f"  Batch size per device = {cfg.trainer.train_batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(
        f"  Gradient Accumulation steps = {cfg.trainer.gradient_accumulation_steps}"
    )
    logger.info(f"  Total optimization steps = {cfg.trainer.max_train_steps}")

    global_step, first_epoch, initial_global_step = _handle_resume_from_checkpoint(
        cfg, output_path, accelerator, num_update_steps_per_epoch
    )

    progress_bar = tqdm(
        range(0, cfg.trainer.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        disable=not accelerator.is_local_main_process,
    )

    for epoch in range(first_epoch, num_train_epochs):
        unet.train()
        train_loss = 0.0
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(unet):
                loss = _train_step(
                    step,
                    batch,
                    vae,
                    noise_scheduler,
                    text_encoder,
                    unet,
                    accelerator,
                    lora_layers,
                    optimizer,
                    lr_scheduler,
                    cfg,
                    weight_dtype,
                )
                avg_loss = accelerator.gather(
                    loss.repeat(cfg.trainer.train_batch_size)
                ).mean()
                train_loss += avg_loss.item() / cfg.trainer.gradient_accumulation_steps

            _maybe_checkpoint(
                global_step, accelerator, cfg, output_path, unwrap_model, unet
            )

            if accelerator.is_main_process:
                if (
                    cfg.trainer.validation_prompt is not None
                    and global_step % cfg.trainer.validation_steps == 0
                ):
                    _run_validation(
                        cfg,
                        unwrap_model,
                        unet,
                        weight_dtype,
                        accelerator,
                        global_step,
                        images_path,
                    )

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                train_loss = 0.0

                logs = {
                    "step_loss": loss.detach().item(),
                    "lr": lr_scheduler.get_last_lr()[0],
                }
                accelerator.log(logs, step=global_step)
                progress_bar.set_postfix(**logs)

            if global_step > cfg.trainer.max_train_steps:
                break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unet = unet.to(torch.float32)
        save_unet(unwrap_model(unet), output_path / "lora_weights.st")

        del unet, vae, text_encoder, lora_layers
        torch.cuda.empty_cache()

        if cfg.trainer.validation_prompt is not None:
            unet = load_unet(cfg, output_path / "lora_weights.st")
            pipeline = StableDiffusionPipeline.from_pretrained(
                cfg.model.pretrained_model_name,
                unet=unet,
                torch_dtype=weight_dtype,
                safety_checker=None,
            ).to(accelerator.device)
            _ = log_validation(
                pipeline,
                cfg,
                accelerator,
                global_step,
                images_path,
                is_final_validation=True,
            )

    accelerator.end_training()


if __name__ == "__main__":
    cfg = setup_config()
    main(cfg)
