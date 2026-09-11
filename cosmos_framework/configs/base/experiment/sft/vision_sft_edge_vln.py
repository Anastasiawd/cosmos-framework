# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos3-Edge four-query slow-system SFT for InternData navigation."""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.callbacks.cosmos_dataloader_state import CosmosDataLoaderStateCallback
from cosmos_framework.configs.base.experiment.sft.vision_sft_edge import vision_sft_edge
from cosmos_framework.data.generator.joint_dataloader import PackingDataLoader, RankPartitionedDataLoader
from cosmos_framework.data.generator.local_datasets.internnav_vln_dataset import (
    MANIFEST_FILENAME,
    get_internnav_vln_dataset,
)
from cosmos_framework.utils.lazy_config import LazyCall as L

cs = ConfigStore.instance()

vision_sft_edge_vln = copy.deepcopy(vision_sft_edge)
vision_sft_edge_vln["job"].update(
    project="cosmos3",
    group="vln_slow_system",
    name="vision_sft_edge_vln",
)

model_config = vision_sft_edge_vln["model"]["config"]
model_config["resolution"] = "256"
model_config["parallelism"]["data_parallel_shard_degree"] = 4
model_config["compile"]["enabled"] = False
model_config["rectified_flow_training_config"]["loss_scale"] = 10.0
model_config["rectified_flow_training_config"]["normalize_loss_by_active"] = True
model_config["rectified_flow_inference_config"].update(scheduler_type="unipc", shift=3)
model_config["navigation"] = dict(
    enabled=True,
    num_trajectory_tokens=4,
    trajectory_dim=4,
    plan_times=[0.8, 1.6, 2.4, 3.2],
    time_fourier_frequencies=8,
    trajectory_loss_weight=5.0,
    ranking_loss_weight=10.0,
    ranking_margin=0.05,
    trajectory_mean=[0.0, 0.0, 0.0, 0.0],
    trajectory_std=[1.0, 1.0, 1.0, 1.0],
)

# The recipe TOML is the single source of truth for learning rates. Keep the
# parameter selection here because it is part of the experiment structure.
vision_sft_edge_vln["optimizer"].update(
    betas=[0.9, 0.95],
    eps=1.0e-6,
    keys_to_select=[
        "trajectory_",
        "moe_gen",
        "time_embedder",
        "vae2llm",
        "llm2vae",
        "k_norm_und_for_gen",
        "language_model.model.layers",
        "language_model.model.embed_tokens",
        "language_model.model.norm",
    ],
    weight_decay=0.05,
)
vision_sft_edge_vln["scheduler"].update(
    cycle_lengths=[25000],
    f_max=[1.0],
    f_min=[0.1],
    f_start=[0.0],
    warm_up_steps=[1000],
)
vision_sft_edge_vln["trainer"].update(
    grad_accum_iter=8,
    max_iter=25000,
    max_val_iter=20,
    run_validation=True,
    run_validation_on_start=False,
    validation_iter=500,
)
vision_sft_edge_vln["trainer"]["callbacks"]["grad_clip"].update(clip_norm=0.5)
vision_sft_edge_vln["trainer"]["callbacks"]["dataloader_state"] = L(CosmosDataLoaderStateCallback)(
    log_every_n_steps=1000
)
vision_sft_edge_vln["trainer"]["callbacks"]["every_n_sample_reg"] = dict(
    every_n=1000,
    guidance=[1.0],
    n_sample_to_save=1,
    n_viz_sample=1,
    save_s3=False,
)
vision_sft_edge_vln["trainer"]["callbacks"]["every_n_sample_ema"] = dict(
    every_n=1000,
    fps=10,
    guidance=[1.0],
    n_sample_to_save=1,
    n_viz_sample=1,
    num_sampling_step=30,
    save_local=True,
    save_s3=False,
    shift=3.0,
)
vision_sft_edge_vln["checkpoint"].update(
    keys_to_skip_loading=["net_ema.", "trajectory_"],
    save_iter=1000,
)


def _dataset(split: str):
    return L(get_internnav_vln_dataset)(
        manifest_path=f"${{oc.env:DATASET_PATH}}/{MANIFEST_FILENAME}",
        tokenizer_config="${model.config.vlm_config.tokenizer}",
        split=split,
        seed=42,
        overfit_num_windows=None,
    )


def _dataloader(split: str, *, num_workers: int, resumable: bool = False):
    return L(PackingDataLoader)(
        audio_sample_rate=48000,
        dataset_name=f"internnav_{split}",
        max_samples_per_batch=1,
        max_sequence_length=None,
        lazy_initialize_child_iterators=resumable,
        patch_spatial=2,
        sound_latent_fps=0,
        tokenizer_spatial_compression_factor=16,
        tokenizer_temporal_compression_factor=4,
        dataloader=L(RankPartitionedDataLoader)(
            batch_size=1,
            in_order=True,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=True,
            prefetch_factor=2 if num_workers > 0 else None,
            sampler=None,
            datasets={
                "navigation": {
                    "ratio": 1,
                    "dataset": _dataset(split),
                }
            },
        ),
    )


vision_sft_edge_vln["dataloader_train"] = _dataloader("train", num_workers=4, resumable=True)
vision_sft_edge_vln["dataloader_val"] = _dataloader("val", num_workers=2)

cs.store(
    group="experiment",
    package="_global_",
    name="vision_sft_edge_vln",
    node=vision_sft_edge_vln,
)
