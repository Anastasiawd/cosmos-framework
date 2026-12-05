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

from cosmos_framework.data.generator.action.utils.action_processing import (
    ActionProcessor,
    make_camera_global_asinh_normalizer,
)
from cosmos_framework.data.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.utils.transforms import build_sequence_plan_from_mode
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
        return self.decode_window(row)

    def decode_window(self, row: dict) -> dict:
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


class IndexedNavigationTrajectoryWindows(IndexedNavigationWindows):
    """Attach the future camera poses aligned with this RGB window."""

    def __init__(self, manifest: Path, decoder: SFTDataset, max_action_dim: int, history_frames: int = 1):
        super().__init__(manifest, decoder)
        report = json.loads((manifest.parent / "coverage.json").read_bytes())
        self.history_frames = history_frames
        if report.get("history_frames", 1) != history_frames or (
            history_frames == 5
            and (report.get("future_frames") != 24 or report.get("trajectory_rows") != 24 * len(self))
        ):
            raise ValueError(
                f"{manifest.parent}: incompatible trajectory bundle for {history_frames} observed frames. "
                "Build the 5+24 index with python -m data_preparation.prepare_navigation_trajectories."
            )
        self.pose_path = manifest.parent / "camera_trajectory.f32"
        self.pose_bytes = 9 * np.dtype("<f4").itemsize
        if max_action_dim < 9 or report.get("trajectory_rows", 0) < 1:
            raise ValueError("Joint navigation SFT requires a prepared 9D camera trajectory bundle")
        if self.pose_path.stat().st_size != report["trajectory_rows"] * self.pose_bytes:
            raise ValueError(f"Trajectory row count disagrees with {self.pose_path}")
        self.pose_stream = None
        self.action_processor = ActionProcessor(max_action_dim)
        self.action_normalizer = make_camera_global_asinh_normalizer(pose_convention="backward_anchored")

    def __getstate__(self):
        return {**super().__getstate__(), "pose_stream": None}

    def decode_window(self, row: dict) -> dict:
        sample = super().decode_window(row)
        if self.pose_stream is None:
            self.pose_stream = self.pose_path.open("rb")
        n = sample["num_frames"] - self.history_frames
        if self.history_frames == 5 and n != 24:
            raise ValueError(f"{row['uuid']}: expected 5 observed frames and 24 future frames")
        raw = os.pread(self.pose_stream.fileno(), n * self.pose_bytes, row["trajectory_start"] * self.pose_bytes)
        if len(raw) != n * self.pose_bytes:
            raise ValueError(f"{row['uuid']}: incomplete trajectory for {n} future frames")
        action = torch.from_numpy(np.frombuffer(raw, dtype="<f4").reshape(n, 9).copy())
        sample["sequence_plan"] = build_sequence_plan_from_mode(
            "wam", video_length=sample["num_frames"], action_length=n, num_observed_video_frames=self.history_frames
        )
        sample["domain_id"] = torch.tensor(get_domain_id("camera_pose"))
        return self.action_processor.preprocess_action(sample, action, action_normalizer=self.action_normalizer)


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
        trajectory_action_dim: int | None = None,
    ):
        if max_samples_per_batch < 1 or not 0 <= i2v_probability <= 1:
            raise ValueError("Coverage requires a positive microbatch size and an I2V probability in [0, 1]")
        if trajectory_action_dim is not None and i2v_probability not in (0, 1):
            raise ValueError("Paired WAM targets require a fixed observation prefix: i2v_probability=0 (5) or 1 (1)")
        history_wam = trajectory_action_dim is not None and i2v_probability == 0
        decoder = SFTDataset(
            metadata=[],
            num_video_frames=29 if history_wam else 25,
            resolution="256",
            preserve_source_resolution=preserve_source_resolution,
            s3_credentials={},
            temporal_interval_mode="manifest",
            frame_selection_mode="first",
            tokenizer_config=tokenizer_config,
            max_caption_tokens=2048,
            conditioning_fps=-1,
            cfg_dropout_rate=0.0,
            conditioning_config=None
            if trajectory_action_dim is not None
            else {1: i2v_probability, 2: 1 - i2v_probability},
        )
        if trajectory_action_dim is None:
            self.dataset = IndexedNavigationWindows(Path(manifest), decoder)
        else:
            self.dataset = IndexedNavigationTrajectoryWindows(
                Path(manifest), decoder, trajectory_action_dim, history_frames=5 if history_wam else 1
            )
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
