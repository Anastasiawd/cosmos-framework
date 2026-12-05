# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Convert a Hugging Face model to a DCP checkpoint."""

from cosmos_framework.inference.common.init import init_script

init_script(
    env={
        "COSMOS_DEVICE": "cpu",
    }
)

import math
import shutil
from typing import Annotated

import pydantic
import torch
import torch.distributed.checkpoint as dcp
import tyro
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.metadata import TensorStorageMetadata
from torch.distributed.checkpoint.state_dict import get_model_state_dict

from cosmos_framework.checkpoint.dcp import CustomSavePlanner
from cosmos_framework.inference.args import OmniSetupOverrides
from cosmos_framework.inference.common.args import CheckpointOverrides, ResolvedPath
from cosmos_framework.inference.common.checkpoints import register_checkpoints
from cosmos_framework.inference.common.public_model_config import build_public_model_config
from cosmos_framework.inference.model import Cosmos3OmniConfig, Cosmos3OmniModel, _diffusers_weight_map
from cosmos_framework.utils.checkpoint_db import _CHECKPOINTS

_AVAE_REGISTRY_URI = "s3://bucket/pretrained/tokenizers/audio/avae"


def _redirect_avae_to_local(hf_path):
    """Point the AVAE registry entry at hf_path/sound_tokenizer/.

    Pre-seeds the CheckpointDirHf._path cache so the registered AVAE checkpoint
    resolves to the local sibling directory instead of fetching the pinned
    revision of nvidia/Cosmos3-Nano from the HF Hub during hydra instantiation.
    """
    sound_tokenizer_dir = hf_path / "sound_tokenizer"
    if not sound_tokenizer_dir.is_dir():
        return
    register_checkpoints()
    avae = _CHECKPOINTS.get(_AVAE_REGISTRY_URI)
    if avae is not None:
        avae.hf._path = str(sound_tokenizer_dir)


class Args(pydantic.BaseModel):
    checkpoint: CheckpointOverrides
    """Hugging Face checkpoint."""
    output_path: Annotated[ResolvedPath, tyro.conf.arg(aliases=("-o",))]
    """Output DCP checkpoint directory."""
    video_backbone_dcp: ResolvedPath | None = None
    """Warm-start a joint video/action model from a video training DCP, retaining the HF action head."""
    require_pretrained_action_head: bool = False
    """Require the released action projections and modality embedding in the source HF snapshot."""


def _load_video_backbone(state_dict: dict, checkpoint: ResolvedPath) -> None:
    action_prefixes = ("net.action2llm.", "net.llm2action.", "net.action_modality_embed")
    if not all(any(key.startswith(prefix) for key in state_dict) for prefix in action_prefixes):
        raise ValueError("--video-backbone-dcp requires a target model with an action head")
    reader = FileSystemReader(checkpoint / "model")
    metadata = reader.read_metadata().state_dict_metadata
    backbone = {}
    for key, tensor in state_dict.items():
        if key.startswith("net.") and not key.startswith(action_prefixes):
            spec = metadata.get(key)
            if not isinstance(spec, TensorStorageMetadata) or spec.size != tensor.shape:
                raise ValueError(f"Missing or incompatible backbone tensor {key} in {checkpoint}")
            dtype = spec.properties.dtype
            backbone[key] = tensor if tensor.dtype == dtype else torch.empty_like(tensor, dtype=dtype)
    if not backbone:
        raise ValueError("The target model has no backbone tensors")
    print(f"Loading {len(backbone)} backbone tensors from {checkpoint}")
    dcp.load(backbone, storage_reader=reader, no_dist=True)
    state_dict.update(backbone)


def convert_model_to_dcp(args: Args):
    print("Loading model...")
    checkpoint_config = args.checkpoint.build_checkpoint(checkpoints=OmniSetupOverrides.CHECKPOINTS)
    hf_path = checkpoint_config.download_checkpoint()
    if args.require_pretrained_action_head or args.video_backbone_dcp is not None:
        head = {f"{layer}.{part}.weight" for layer in ("action_proj_in", "action_proj_out") for part in ("fc", "bias")}
        missing = (head | {"action_modality_embed"}).difference(_diffusers_weight_map(hf_path))
        if missing:
            raise ValueError(f"Missing pretrained Nano action tensors in {hf_path}: {sorted(missing)}")
    _redirect_avae_to_local(hf_path)
    model_dict = checkpoint_config.load_model_config_dict()
    hf_config = Cosmos3OmniConfig(model=build_public_model_config(model_dict))
    hf_model = Cosmos3OmniModel.from_pretrained_dcp(hf_path, config=hf_config)
    state_dict = get_model_state_dict(hf_model.model)
    if args.video_backbone_dcp is not None:
        _load_video_backbone(state_dict, args.video_backbone_dcp)

    # Match transformers default max shard size = 5GB.
    max_shard_size = 5 * 1024**3
    model_size = sum(p.numel() * p.element_size() for p in state_dict.values() if isinstance(p, torch.Tensor))
    thread_count = math.ceil(model_size / max_shard_size)

    print("Saving model...")
    storage_writer = FileSystemWriter(args.output_path / "model", thread_count=thread_count)
    dcp.save(state_dict=state_dict, storage_writer=storage_writer, planner=CustomSavePlanner())
    # ``checkpoint.json`` only exists for DCP-format source repos (e.g. Cosmos3-Nano);
    # safetensors/diffusers-layout repos (e.g. Cosmos3-Edge) don't ship it. Copy when present.
    source_checkpoint_json = hf_path / "checkpoint.json"
    if source_checkpoint_json.exists():
        shutil.copy(source_checkpoint_json, args.output_path / "checkpoint.json")
    hf_config.save_pretrained(args.output_path / "model")
    print(f"Saved checkpoint to {args.output_path}")


def main():
    args = tyro.cli(Args, description=__doc__, config=(tyro.conf.OmitArgPrefixes,))
    convert_model_to_dcp(args)


if __name__ == "__main__":
    main()
