# SPDX-License-Identifier: OpenMDW-1.1
"""Portable single-device HAVANA navigation checkpoint and prompt interface.

Uses the same DCP loader and generation model as official Cosmos inference.
The runtime imports are lazy; importing this module does not initialize CUDA.
"""

from __future__ import annotations

import contextlib
import logging
import os
import pathlib
import sys
from pathlib import Path
from typing import Any

import torch


def load_navigation_model(
    *,
    checkpoint_path: str | Path,
    cosmos_repo: str | Path,
    device: str | torch.device,
    config_path: str | Path | None = None,
    processor_repository: str | None = None,
    generate_video: bool = False,
    vae_path: str | Path | None = None,
) -> Any:
    """Restore the trained navigation DCP, including every trajectory parameter.

    The saved training architecture and all navigation parameters are restored.
    A video tokenizer is loaded only for the separate imagination workflow.
    """
    repo = Path(cosmos_repo).expanduser().resolve()
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    model_dir = checkpoint if checkpoint.name == "model" else checkpoint / "model"
    run_dir = model_dir.parent.parent.parent
    saved_config = Path(config_path).expanduser() if config_path else run_dir / "config.yaml"
    if not (model_dir / ".metadata").is_file():
        raise FileNotFoundError(f"Missing navigation DCP metadata: {model_dir}")
    if not saved_config.is_file():
        raise FileNotFoundError(f"Missing saved Cosmos run config: {saved_config}")
    logging.getLogger(__name__).info("Restoring Cosmos navigation checkpoint: %s", model_dir)
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The real Cosmos navigation provider requires a CUDA device.")
    torch.cuda.set_device(device)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    os.environ.setdefault("COSMOS_TRAINING", "false")
    import torch.distributed.checkpoint as dcp
    from hydra.utils import instantiate
    from omegaconf import OmegaConf, open_dict

    from cosmos_framework.checkpoint.dcp import CustomLoadPlanner, ModelWrapper

    model_cfg = OmegaConf.load(saved_config).model
    with open_dict(model_cfg.config):
        config = model_cfg.config
        if not config.navigation.enabled or config.exclude_reasoner_weights_from_checkpoint:
            raise ValueError("Expected a navigation checkpoint containing its trained reasoner.")
        config.load_vision_tokenizer = generate_video
        config.vision_gen = generate_video
        if generate_video:
            if vae_path is None or not Path(vae_path).expanduser().is_file():
                raise FileNotFoundError("Video imagination requires the local Wan2.2 VAE checkpoint.")
            config.tokenizer.vae_path = str(Path(vae_path).expanduser().resolve())
        config.sound_gen = False
        config.action_gen = False
        config.ema.enabled = False
        config.activation_checkpointing.mode = "none"
        config.compile.enabled = False
        config.parallelism.data_parallel_shard_degree = 1
        config.parallelism.context_parallel_shard_degree = 1
        config.parallelism.cfg_parallel_shard_degree = 1
        config.parallelism.enable_inference_mode = True
        config.vlm_config.pretrained_weights.enabled = False
        if processor_repository:
            if Path(processor_repository).expanduser().is_dir():
                config.vlm_config.tokenizer = {
                    "_target_": "cosmos_framework.data.generator.processors.build_processor",
                    "tokenizer_type": str(Path(processor_repository).expanduser().resolve()),
                }
            else:
                config.vlm_config.tokenizer.repository = processor_repository
    # This matches the official inference builder's relative model-config paths.
    with contextlib.chdir(repo):
        model = instantiate(model_cfg).to(device).eval().requires_grad_(False)
    sys.modules.setdefault("pathlib._local", pathlib)
    reader = dcp.FileSystemReader(str(model_dir))
    state = ModelWrapper(model).state_dict()
    trajectory_keys = [key for key in state if "trajectory_" in key]
    saved_keys = reader.read_metadata().state_dict_metadata
    if not trajectory_keys or any(key not in saved_keys for key in trajectory_keys):
        raise ValueError("The DCP must contain all trained trajectory query/time/head parameters.")
    # Never inherit checkpoint.keys_to_skip_loading=['trajectory_', ...] from
    # the original base-model warm start. Missing target weights remain errors.
    dcp.load(state, storage_reader=reader, planner=CustomLoadPlanner(keys_to_skip_loading=[]), no_dist=True)
    # Edge's SigLIP2 tower is an external frozen bundle, not part of this DCP.
    # Initialize it here so the first online plan cannot trigger a hub download
    # or silently introduce newly trainable parameters after requires_grad_().
    language_model = model.net.language_model
    ensure_vision = getattr(language_model, "_ensure_vision_tower", None)
    if callable(ensure_vision) and getattr(language_model, "visual", None) is None:
        candidates = [model_dir.parent, model_dir]
        if processor_repository:
            candidates.insert(0, Path(processor_repository).expanduser().resolve())
        bundle = next((path for path in candidates if (path / "vision_encoder/model.safetensors").is_file()), None)
        if bundle is None:
            raise FileNotFoundError(
                "Edge navigation requires a local vision_encoder/model.safetensors bundle; "
                "set slow_plan.processor_repository to its local Cosmos3-Edge directory."
            )
        language_model._local_checkpoint_dir = str(bundle)
        ensure_vision()
    return model.eval().requires_grad_(False)


def build_navigation_batch(processor, frames, instruction: str, device="cuda"):
    """Five RGB history images at [-2,-1.5,-1,-.5,0] seconds, oldest first.

    This matches InternNavVLNDataset and FastNav Stage A: one video prompt,
    no assistant generation prefix, and four valid trailing query slots.
    """
    if len(frames) != 5 or not instruction.strip():
        raise ValueError("Provide five history images and a nonempty instruction.")
    inputs = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": frames, "fps": 2.0},
                    {"type": "text", "text": f"Navigation instruction: {instruction}"},
                ],
            }
        ],
        add_generation_prompt=False,
        tokenize=True,
        return_tensors="pt",
    )
    pad = processor.tokenizer.pad_token_id
    if pad is None:
        pad = processor.tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Tokenizer has no query placeholder token.")
    queries = torch.full((4,), int(pad), dtype=torch.long)
    return {
        "text_token_ids": torch.cat((inputs["input_ids"].reshape(-1).long(), queries))[None].to(device),
        "navigation_attention_mask": torch.cat((inputs["attention_mask"].reshape(-1).long(), torch.ones_like(queries)))[
            None
        ].to(device),
        "navigation_pixel_values_videos": inputs["pixel_values_videos"].to(device),
        "navigation_video_grid_thw": inputs["video_grid_thw"].long().to(device),
        "trajectory_plan_times": torch.tensor([[0.8, 1.6, 2.4, 3.2]], device=device),
    }


@torch.inference_mode()
def imagine_navigation(
    model, frames, instruction, *, num_frames=33, fps=10, num_steps=30, guidance=1.0, shift=3.0, seed=0
):
    """Official generate_samples_from_batch → decode, with the trained VLN prompt.

    Only the current image conditions the VAE. Future pixels are placeholders,
    not input observations. The reasoner receives all five causal history images.
    Returns uint8 [T,H,W,C] at the requested display FPS.
    """
    import numpy as np
    from PIL import Image

    from cosmos_framework.data.generator.sequence_packing import SequencePlan

    if num_frames < 5 or (num_frames - 1) % 4 or num_steps < 1:
        raise ValueError("num_frames must be 4k+1 (k>=1); num_steps must be positive.")
    if float(guidance) != 1.0 or float(fps) != 10.0:
        raise ValueError("This trained navigation recipe requires guidance=1 and fps=10.")
    device = next(model.parameters()).device
    batch = build_navigation_batch(model.vlm_processor, frames, instruction, device)
    current = frames[-1].convert("RGB")
    scale = max(256 / current.width, 256 / current.height)
    width, height = max(256, round(current.width * scale)), max(256, round(current.height * scale))
    current = current.resize((width, height), Image.Resampling.BICUBIC)
    left, top = (width - 256) // 2, (height - 256) // 2
    current = np.asarray(current.crop((left, top, left + 256, top + 256)), dtype=np.uint8).copy()
    video = torch.zeros((1, 3, num_frames, 256, 256), dtype=torch.uint8, device=device)
    video[0, :, 0] = torch.from_numpy(current).permute(2, 0, 1).to(device)
    batch.update(
        {
            # Official variable-shape batches are lists of [1,C,T,H,W] tensors.
            # A bare uint8 batch would cast normalized float items back to uint8.
            "video": [video],
            "ai_caption": [instruction],
            "fps": torch.tensor([30.0], device=device),
            "conditioning_fps": torch.tensor([float(fps)], device=device),
            "num_multiplier": torch.tensor([3], device=device),
            "num_frames": torch.tensor([num_frames], device=device),
            "padding_mask": torch.zeros((1, 1, 256, 256), device=device),
            "image_size": [torch.tensor([[256, 256, 256, 256]], dtype=torch.float32, device=device)],
            "sequence_plan": [SequencePlan(has_text=True, has_vision=True, condition_frame_indexes_vision=[0])],
        }
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model.generate_samples_from_batch(
            batch,
            seed=[int(seed)],
            num_steps=int(num_steps),
            guidance=float(guidance),
            shift=float(shift),
            has_negative_prompt=False,
        )
        video = model.decode(outputs["vision"][0]).float().clamp(-1, 1)
    if video.ndim == 5:
        video = video[0]
    return ((video.permute(1, 2, 3, 0) + 1) * 127.5).round().byte().cpu().numpy()
