# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Indexed navigation SFT windows. Keep the standard Edge decoder, prompt encoder and packer."""

import json
import math
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from cosmos_framework.data.generator.joint_dataloader import PackingDataLoader, custom_collate_fn
from cosmos_framework.data.generator.local_datasets.helper import get_aspect_ratio
from cosmos_framework.data.generator.local_datasets.sft_dataset import SFTDataset
from cosmos_framework.utils import distributed


class IndexedNavigationWindows(Dataset):
    def __init__(self, manifest: Path, decoder: SFTDataset):
        self.manifest = manifest
        self.decoder = decoder
        self.decoder.s3_client = None  # The prepared index contains only local media.
        report = json.loads((manifest.parent / "coverage.json").read_text(encoding="utf-8"))
        self.offsets = np.memmap(manifest.with_suffix(".idx"), mode="r", dtype="<u8")
        if (
            report["total_windows"] < 1
            or len(self.offsets) != report["total_windows"] + 1
            or int(self.offsets[0]) != 0
            or int(self.offsets[-1]) != manifest.stat().st_size
        ):
            raise ValueError(f"Manifest and coverage index disagree in {manifest.parent}")
        self.stream = None

    def __getstate__(self):
        # Spawned workers open their own stream. Forked workers can safely share a file
        # descriptor since pread does not change its position.
        return {**self.__dict__, "stream": None}

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.stream is None:
            self.stream = self.manifest.open("rb")
        first, following = map(int, self.offsets[index : index + 2])
        row = json.loads(os.pread(self.stream.fileno(), following - first, first))
        row["aspect_ratio"] = get_aspect_ratio(row["width"], row["height"])
        (window,) = row["t2w_windows"]
        start, end, stride = window["start_frame"], window["end_frame"], window["temporal_interval"]
        n = 1 + (end - start) // stride
        sample = self.decoder.process_one_sample(row)
        if (
            sample is None
            or (sample["frame_start"], sample["frame_end"], sample["num_multiplier"]) != (start, end, stride)
            or sample["num_frames"] != n
            or sample["n_orig_video_frames"] != row["nb_frames"]
            or not math.isclose(sample["conditioning_fps"], 10, rel_tol=1e-6)
        ):
            raise ValueError(f"{row['uuid']}: could not decode all {n} observations at 10 FPS in [{start}, {end}]")
        return sample


class NavigationWindowSampler(Sampler[int]):
    """Shard one global permutation and pad it to a whole number of optimizer updates."""

    def __init__(
        self,
        count: int,
        rank: int,
        world_size: int,
        accumulation: int,
        epochs: int,
        seed: int,
        samples_per_batch: int = 1,
    ):
        if min(count, world_size, accumulation, samples_per_batch, epochs) < 1 or not 0 <= rank < world_size:
            raise ValueError("Expected a nonempty dataset, positive epoch and batch sizes, and a valid data rank")
        self.count = count
        self.rank = rank
        self.world_size = world_size
        self.epochs = epochs
        self.seed = seed
        self.start = 0
        windows_per_rank_update = accumulation * samples_per_batch
        update_size = world_size * windows_per_rank_update
        self.per_rank_per_epoch = ((count + update_size - 1) // update_size) * windows_per_rank_update

    def __len__(self) -> int:
        return self.epochs * self.per_rank_per_epoch - self.start

    def __iter__(self) -> Iterator[int]:
        epoch, first = divmod(self.start, self.per_rank_per_epoch)
        for current_epoch in range(epoch, self.epochs):
            generator = torch.Generator(device="cpu").manual_seed(self.seed + current_epoch)
            order = torch.randperm(self.count, generator=generator, device="cpu")
            for window in range(first, self.per_rank_per_epoch):
                slot = window * self.world_size + self.rank
                yield int(order[slot % self.count])
            first = 0


class NavigationCoverageLoader:
    def __init__(
        self,
        manifest: str,
        tokenizer_config,
        grad_accum_iter: int,
        num_epochs: int,
        seed: int,
        i2v_probability: float = 0.5,
        max_sequence_length: int = 45056,
        max_samples_per_batch: int = 1,
        num_workers: int = 1,
        preserve_source_resolution: bool = False,
    ):
        if max_samples_per_batch < 1 or not 0 <= i2v_probability <= 1:
            raise ValueError("Coverage requires a positive microbatch size and an I2V probability in [0, 1]")
        decoder = SFTDataset(
            metadata=[],
            num_video_frames=25,
            resolution="256",
            preserve_source_resolution=preserve_source_resolution,
            s3_credentials={},
            temporal_interval_mode="manifest",
            frame_selection_mode="first",
            tokenizer_config=tokenizer_config,
            max_caption_tokens=2048,
            conditioning_fps=-1,
            cfg_dropout_rate=0.0,
            conditioning_config={1: i2v_probability, 2: 1 - i2v_probability},
        )
        self.dataset = IndexedNavigationWindows(Path(manifest), decoder)
        self.sampler = NavigationWindowSampler(
            len(self.dataset),
            distributed.get_rank(),
            distributed.get_world_size(),
            grad_accum_iter,
            num_epochs,
            seed,
            samples_per_batch=max_samples_per_batch,
        )
        self.max_samples_per_batch = max_samples_per_batch
        self.max_sequence_length = max_sequence_length
        self.num_workers = num_workers

    def validate_training_horizon(self, microbatches: int) -> None:
        expected = self.sampler.per_rank_per_epoch * self.sampler.epochs // self.max_samples_per_batch
        if microbatches != expected:
            raise ValueError(
                f"Configured {microbatches} microbatches per rank, coverage requires {expected}. "
                "Set trainer.steps_per_epoch and scheduler.cycle_lengths from train/coverage.json."
            )

    def set_start_iteration(self, microbatches: int) -> None:
        consumed_windows = microbatches * self.max_samples_per_batch
        if not 0 <= consumed_windows <= self.sampler.per_rank_per_epoch * self.sampler.epochs:
            raise ValueError(f"Resume position {microbatches} is outside the indexed training horizon")
        self.sampler.start = consumed_windows

    def __len__(self) -> int:
        return len(self.sampler) // self.max_samples_per_batch

    def __iter__(self) -> Iterator[dict]:
        # Construct the stock packer only after the trainer restores the checkpoint position.
        loader = DataLoader(
            self.dataset,
            sampler=self.sampler,
            batch_size=1,
            num_workers=self.num_workers,
            prefetch_factor=1 if self.num_workers else None,
            pin_memory=True,
            collate_fn=custom_collate_fn,
        )
        packer = PackingDataLoader(
            loader,
            tokenizer_spatial_compression_factor=16,
            tokenizer_temporal_compression_factor=4,
            patch_spatial=2,
            max_sequence_length=self.max_sequence_length,
            max_samples_per_batch=self.max_samples_per_batch,
            lookahead_limit=1,  # A checkpoint offset assumes windows are packed in sampler order.
            dataset_name="video",
        )
        batches = iter(packer)
        for _ in range(len(self)):
            batch = next(batches, None)
            if batch is None or batch["_dropped_count"]:
                raise RuntimeError("Coverage interrupted: the packer did not yield every indexed window")
            if len(batch["dataset_name"]) != self.max_samples_per_batch:
                raise RuntimeError(
                    f"Coverage requires {self.max_samples_per_batch} consecutive windows per microbatch. "
                    f"The packer could not fit them under max_sequence_length={self.max_sequence_length}."
                )
            yield batch
