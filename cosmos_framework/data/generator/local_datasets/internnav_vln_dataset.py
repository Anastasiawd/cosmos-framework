# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""InternData RGB dataset for the Cosmos3-Edge hierarchical VLN slow system."""

from __future__ import annotations

import bisect
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from cosmos_framework.data.generator.sequence_packing import SequencePlan
from cosmos_framework.data.generator.sequence_packing.modalities import add_special_tokens
from cosmos_framework.utils import log
from cosmos_framework.utils.lazy_config import instantiate as lazy_instantiate

SOURCE_FPS = 30.0
GENERATOR_FPS = 10.0
FRAME_STRIDE = 3
FUTURE_SOURCE_SPAN = 96
WINDOW_STRIDE = 15
HISTORY_OFFSETS = (-60, -45, -30, -15, 0)
GENERATOR_OFFSETS = tuple(range(0, FUTURE_SOURCE_SPAN + 1, FRAME_STRIDE))
TRAJECTORY_OFFSETS = (24, 48, 72, 96)
NUM_TRAJECTORY_TOKENS = len(TRAJECTORY_OFFSETS)
TARGET_HEIGHT = 256
TARGET_WIDTH = 448
INFINITE_DATASET_LENGTH = 10**12
MANIFEST_FILENAME = "internnav_episodes.sum_only_full_coverage.parquet"
MANIFEST_METADATA = {
    b"internnav_manifest_version": b"2",
    b"instruction_policy": b"sum_only",
    b"window_policy": b"rgb_10hz_full_coverage_v1",
}


def _last_window_start(num_frames: int, stride: int) -> int:
    if stride <= 0 or stride % FRAME_STRIDE or stride > FUTURE_SOURCE_SPAN:
        raise ValueError(f"Window stride must be a multiple of {FRAME_STRIDE} in [3, 96], got {stride}.")
    # Stay on the episode-wide 10 Hz grid, including when N-1 is not divisible
    # by three. At most two unsampled source frames remain after this grid.
    return ((num_frames - 1) // FRAME_STRIDE) * FRAME_STRIDE - FUTURE_SOURCE_SPAN


def strict_window_count(num_frames: int, stride: int = WINDOW_STRIDE) -> int:
    """Count regular starts plus a unique, 10 Hz-aligned final full window."""

    last_start = _last_window_start(num_frames, stride)
    if last_start < 0:
        return 0
    regular_steps, remainder = divmod(last_start, stride)
    return regular_steps + 1 + int(remainder != 0)


def strict_window_start(num_frames: int, window_index: int, stride: int = WINDOW_STRIDE) -> int:
    """Map a local window ID to its start without materializing every window."""

    count = strict_window_count(num_frames, stride)
    if not 0 <= window_index < count:
        raise IndexError(f"Window index {window_index} outside [0, {count}) for {num_frames} frames.")
    return min(window_index * stride, _last_window_start(num_frames, stride))


def strict_window_starts(num_frames: int, stride: int = WINDOW_STRIDE) -> tuple[int, ...]:
    """All starts used by both manifest statistics and the runtime dataloader."""

    return tuple(
        strict_window_start(num_frames, index, stride) for index in range(strict_window_count(num_frames, stride))
    )


def history_frame_indexes(t: int) -> tuple[int, ...]:
    """Five 2 Hz history observations, left-padded only at episode start."""

    if t < 0:
        raise ValueError(f"Window start must be non-negative, got {t}.")
    return tuple(max(0, t + offset) for offset in HISTORY_OFFSETS)


def generator_frame_indexes(t: int, num_frames: int) -> tuple[int, ...]:
    """Return ``[I_t, I_{t+3}, ..., I_{t+96}]`` without tail padding."""

    if t < 0:
        raise ValueError(f"Window start must be non-negative, got {t}.")
    indexes = tuple(t + offset for offset in GENERATOR_OFFSETS)
    if indexes[-1] >= num_frames:
        raise ValueError(f"Future frames cannot be padded: t+96={indexes[-1]} must be < N={num_frames}.")
    return indexes


def egocentric_se2_waypoints(poses: np.ndarray, t: int) -> np.ndarray:
    """Convert camera poses to egocentric ``(right, forward, sin yaw, cos yaw)``.

    InternData is world-Z-up, while camera pitch differs across domains. Camera
    local -Z is projected onto world XY before constructing a yaw-only frame;
    this prevents camera pitch from shrinking the reported forward distance.
    """

    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses [N,4,4], got {poses.shape}.")
    future = np.asarray([t + offset for offset in TRAJECTORY_OFFSETS], dtype=np.int64)
    if future[-1] >= poses.shape[0]:
        raise ValueError(f"Trajectory future cannot be padded: t+96={future[-1]} must be < N={poses.shape[0]}.")
    positions = poses[:, :2, 3]
    forwards = -poses[:, :2, 2]
    forward_norm = np.linalg.norm(forwards, axis=-1, keepdims=True)
    if np.any(forward_norm < 1.0e-6):
        raise ValueError("Camera local -Z has no valid projection onto the world-XY navigation plane.")
    forwards = forwards / forward_norm
    rights = np.stack([forwards[:, 1], -forwards[:, 0]], axis=-1)
    displacement = positions[future] - positions[t]
    current_forward = forwards[t]
    future_forward = forwards[future]
    return np.stack(
        [
            displacement @ rights[t],
            displacement @ current_forward,
            current_forward[0] * future_forward[:, 1] - current_forward[1] * future_forward[:, 0],
            future_forward @ current_forward,
        ],
        axis=-1,
    ).astype(np.float32)


def select_full_route_instruction(episode: dict[str, Any]) -> str:
    """Select a nonempty route summary; never fall back to sub-instructions."""

    tasks = episode.get("tasks", [])
    for item in reversed(tasks):
        instruction = item.get("sum_instruction")
        if isinstance(instruction, str) and instruction.strip():
            return instruction.strip()
    return ""


def _resize_and_center_crop(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    scale = max(TARGET_WIDTH / image.width, TARGET_HEIGHT / image.height)
    resized_w = max(TARGET_WIDTH, round(image.width * scale))
    resized_h = max(TARGET_HEIGHT, round(image.height * scale))
    image = image.resize((resized_w, resized_h), Image.Resampling.BICUBIC)
    left = (resized_w - TARGET_WIDTH) // 2
    top = (resized_h - TARGET_HEIGHT) // 2
    return image.crop((left, top, left + TARGET_WIDTH, top + TARGET_HEIGHT))


class InternNavVLNDataset(torch.utils.data.IterableDataset):
    """Infinite, rank/worker-sharded stream over strict InternData windows.

    The manifest contains one row per eligible episode rather than one row per
    window.  Flat window IDs are mapped through cumulative counts, keeping the
    window corpus compact while retaining deterministic shuffling.
    """

    def __init__(
        self,
        manifest_path: str,
        tokenizer_config: Any,
        split: str = "train",
        seed: int = 42,
        action_cache_size: int = 8,
        overfit_num_windows: int | None = None,
    ) -> None:
        super().__init__()
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}.")
        table = pq.read_table(manifest_path)
        metadata = table.schema.metadata or {}
        if any(metadata.get(key) != value for key, value in MANIFEST_METADATA.items()):
            raise ValueError(
                f"{manifest_path} is not a sum-only/full-coverage v2 manifest. "
                f"Rebuild with tools/build_internnav_manifest.py and use {MANIFEST_FILENAME}; "
                "keep the old manifest/checkpoints separate."
            )
        records = [record for record in table.to_pylist() if record["split"] == split]
        if not records:
            raise ValueError(f"No {split!r} episodes found in {manifest_path}.")

        self.records = records
        self.window_counts = [strict_window_count(int(record["num_frames"])) for record in records]
        for record, count in zip(records, self.window_counts, strict=True):
            if (
                record.get("instruction_source") != "sum_instruction"
                or not isinstance(record.get("instruction"), str)
                or not record["instruction"].strip()
                or count == 0
                or record.get("num_windows") != count
            ):
                raise ValueError(
                    f"Invalid sum-only/full-coverage manifest row: {record['scene']}/{record['episode_index']}."
                )
        self.cumulative_windows = np.cumsum(self.window_counts, dtype=np.int64)
        available_windows = int(self.cumulative_windows[-1])
        if overfit_num_windows is not None and overfit_num_windows <= 0:
            raise ValueError(f"overfit_num_windows must be positive, got {overfit_num_windows}.")
        self.total_windows = (
            available_windows if overfit_num_windows is None else min(int(overfit_num_windows), available_windows)
        )
        self.split = split
        self.seed = int(seed)
        self.action_cache_size = int(action_cache_size)
        self._action_cache: OrderedDict[str, np.ndarray] = OrderedDict()

        self.shard_world_size: int | None = None
        self.shard_rank: int | None = None
        self.shard_id = 0

        self.vlm_processor = lazy_instantiate(tokenizer_config)
        self.vlm_tokenizer, _ = add_special_tokens(self.vlm_processor.tokenizer)
        self.query_placeholder_id = self.vlm_tokenizer.pad_token_id
        if self.query_placeholder_id is None:
            self.query_placeholder_id = self.vlm_tokenizer.eos_token_id
        if self.query_placeholder_id is None:
            raise ValueError("The Edge tokenizer needs a pad or EOS id for trajectory query placeholders.")

        domain_to_indices: dict[str, list[int]] = {}
        for index, record in enumerate(records):
            domain_to_indices.setdefault(str(record["domain"]), []).append(index)
        self.domain_to_indices = domain_to_indices
        log.info(
            f"InternNavVLNDataset split={split}: {len(records)} episodes, "
            f"{self.total_windows} strict windows (no future padding)."
        )

    def __len__(self) -> int:
        """Report the stream length without imposing a finite epoch boundary.

        ``total_windows`` remains the number of distinct eligible windows.  The
        iterator deliberately cycles over those windows forever, so returning
        that finite value makes PyTorch warn as soon as more than one cycle has
        been consumed (notably in the 32-window overfit recipe).
        """

        return INFINITE_DATASET_LENGTH

    def _flat_window(self, flat_index: int) -> tuple[int, int]:
        if not 0 <= flat_index < self.total_windows:
            raise IndexError(f"Flat window index {flat_index} outside [0, {self.total_windows}).")
        record_index = bisect.bisect_right(self.cumulative_windows, flat_index)
        previous = 0 if record_index == 0 else int(self.cumulative_windows[record_index - 1])
        local_window = flat_index - previous
        return record_index, strict_window_start(int(self.records[record_index]["num_frames"]), local_window)

    @staticmethod
    def _episode_stem(episode_index: int) -> str:
        return f"episode_{episode_index:06d}"

    def _rgb_path(self, record: dict[str, Any], frame_index: int) -> Path:
        scene_root = Path(record["scene_root"])
        episode_index = int(record["episode_index"])
        chunk = episode_index // int(record.get("chunk_size", 1000))
        return (
            scene_root
            / "videos"
            / f"chunk-{chunk:03d}"
            / "observation.images.rgb"
            / f"{self._episode_stem(episode_index)}_{frame_index:03d}.jpg"
        )

    def _parquet_path(self, record: dict[str, Any]) -> Path:
        scene_root = Path(record["scene_root"])
        episode_index = int(record["episode_index"])
        chunk = episode_index // int(record.get("chunk_size", 1000))
        return scene_root / "data" / f"chunk-{chunk:03d}" / f"{self._episode_stem(episode_index)}.parquet"

    def _load_poses(self, record: dict[str, Any]) -> np.ndarray:
        path = str(self._parquet_path(record))
        cached = self._action_cache.pop(path, None)
        if cached is not None:
            self._action_cache[path] = cached
            return cached
        values = pq.read_table(path, columns=["action"])["action"].to_pylist()
        poses = np.asarray(values, dtype=np.float32).reshape(-1, 4, 4)
        self._action_cache[path] = poses
        while len(self._action_cache) > self.action_cache_size:
            self._action_cache.popitem(last=False)
        return poses

    def _negative_instruction(self, record_index: int, flat_index: int) -> str:
        record = self.records[record_index]
        digest = hashlib.sha256(f"{self.seed}:{flat_index}".encode()).digest()
        offset = int.from_bytes(digest[:8], "little")

        def pick(indexes: list[int], require_different_scene: bool) -> str | None:
            if not indexes:
                return None
            for step in range(len(indexes)):
                candidate = self.records[indexes[(offset + step) % len(indexes)]]
                if candidate["instruction"] == record["instruction"]:
                    continue
                if require_different_scene and candidate["scene_root"] == record["scene_root"]:
                    continue
                return str(candidate["instruction"])
            return None

        negative = pick(self.domain_to_indices[str(record["domain"])], require_different_scene=True)
        if negative is None:
            # Scene-level splitting can leave a domain with a single scene in a
            # split (e.g. val).  Fall back to a different-scene episode from any
            # domain, then to any remaining episode with a distinct instruction.
            negative = pick(list(range(len(self.records))), require_different_scene=True)
        if negative is None:
            negative = pick(list(range(len(self.records))), require_different_scene=False)
        if negative is None:
            raise ValueError(f"No negative instruction candidate for domain {record['domain']!r}.")
        return negative

    def _reasoner_inputs(self, history: list[Image.Image], instruction: str) -> dict[str, torch.Tensor]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": history, "fps": 2.0},
                    {"type": "text", "text": f"Navigation instruction: {instruction}"},
                ],
            }
        ]
        inputs = self.vlm_processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=True,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].reshape(-1).to(torch.long)
        query_slots = torch.full(
            (NUM_TRAJECTORY_TOKENS,),
            int(self.query_placeholder_id),
            dtype=torch.long,
        )
        return {
            "input_ids": torch.cat([input_ids, query_slots]),
            "attention_mask": torch.cat(
                [inputs["attention_mask"].reshape(-1).to(torch.long), torch.ones_like(query_slots)]
            ),
            "pixel_values_videos": inputs["pixel_values_videos"],
            "video_grid_thw": inputs["video_grid_thw"].to(torch.long),
        }

    def process_window(self, flat_index: int) -> dict[str, Any]:
        record_index, t = self._flat_window(flat_index)
        record = self.records[record_index]
        num_frames = int(record["num_frames"])
        generator_indexes = generator_frame_indexes(t, num_frames)
        history_indexes = history_frame_indexes(t)

        history = []
        for frame_index in history_indexes:
            path = self._rgb_path(record, frame_index)
            if not path.is_file():
                raise FileNotFoundError(f"Missing history RGB frame: {path}")
            with Image.open(path) as image:
                history.append(image.convert("RGB").copy())

        generator_frames = []
        for frame_index in generator_indexes:
            path = self._rgb_path(record, frame_index)
            if not path.is_file():
                raise FileNotFoundError(f"Missing future RGB frame (tail padding is forbidden): {path}")
            with Image.open(path) as image:
                frame = np.asarray(_resize_and_center_crop(image), dtype=np.uint8).copy()
            generator_frames.append(frame)
        video = torch.from_numpy(np.stack(generator_frames, axis=0)).permute(3, 0, 1, 2).contiguous()

        instruction = str(record["instruction"])
        positive = self._reasoner_inputs(history, instruction)
        negative = self._reasoner_inputs(history, self._negative_instruction(record_index, flat_index))
        # The visual stream is determined only by history and must be identical
        # in the matched/shuffled branches.  Reuse the positive tensors.
        if not torch.equal(positive["video_grid_thw"], negative["video_grid_thw"]):
            raise RuntimeError("Matched and shuffled prompts produced different history video grids.")

        trajectory = egocentric_se2_waypoints(self._load_poses(record), t)
        return {
            "__key__": f"{record['domain']}/{record['scene']}/{self._episode_stem(int(record['episode_index']))}_t{t}",
            "video": video,
            "text_token_ids": positive["input_ids"],
            "negative_text_token_ids": negative["input_ids"],
            "navigation_pixel_values_videos": positive["pixel_values_videos"],
            "navigation_video_grid_thw": positive["video_grid_thw"],
            "navigation_attention_mask": positive["attention_mask"],
            "trajectory": torch.from_numpy(trajectory),
            "trajectory_plan_times": torch.tensor([0.8, 1.6, 2.4, 3.2], dtype=torch.float32),
            "ai_caption": instruction,
            "fps": torch.tensor(SOURCE_FPS, dtype=torch.float32),
            "conditioning_fps": torch.tensor(GENERATOR_FPS, dtype=torch.float32),
            "num_multiplier": torch.tensor(3, dtype=torch.int64),
            "num_frames": torch.tensor(video.shape[1], dtype=torch.int64),
            "frame_start": torch.tensor(t, dtype=torch.int64),
            "frame_end": torch.tensor(t + FUTURE_SOURCE_SPAN, dtype=torch.int64),
            "padding_mask": torch.zeros((1, TARGET_HEIGHT, TARGET_WIDTH), dtype=torch.float32),
            "image_size": torch.tensor([TARGET_HEIGHT, TARGET_WIDTH, TARGET_HEIGHT, TARGET_WIDTH], dtype=torch.float32),
            "sequence_plan": SequencePlan(
                has_text=True,
                has_vision=True,
                # VAE tcf=4: latent 0 contains clean I_t; latent 1..8 cover
                # only the 32 future RGB frames and are the CFM targets.
                condition_frame_indexes_vision=[0],
            ),
        }

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        worker_id = 0 if worker is None else worker.id
        num_workers = 1 if worker is None else worker.num_workers
        shard_world = self.shard_world_size or (
            torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        )
        shard_rank = self.shard_rank
        if shard_rank is None:
            shard_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        stream_rank = shard_rank * num_workers + worker_id
        stream_world = shard_world * num_workers
        resume_epoch = int(os.environ.pop(f"COSMOS_DL_STATE_WORKER_{worker_id}_EPOCH", 0))
        resume_position = int(os.environ.pop(f"COSMOS_DL_STATE_WORKER_{worker_id}_INDEX", -1))
        if resume_epoch < 0 or resume_position < -1:
            raise ValueError(
                f"Invalid InternNav resume position for worker {worker_id}: "
                f"epoch={resume_epoch}, index={resume_position}."
            )

        epoch = resume_epoch
        while True:
            rng = np.random.default_rng(self.seed + epoch)
            order = rng.permutation(self.total_windows)
            stream_order = order[stream_rank::stream_world]
            start = resume_position + 1 if epoch == resume_epoch else 0
            if start > len(stream_order):
                raise ValueError(
                    "InternNav checkpoint cursor is incompatible with the current rank/worker topology: "
                    f"worker={worker_id}, epoch={epoch}, start={start}, shard_size={len(stream_order)}."
                )
            for position in range(start, len(stream_order)):
                sample = self.process_window(int(stream_order[position]))
                # The DCP dataloader-state callback checkpoints these consumed
                # positions per rank and worker. Resume therefore continues at
                # the next unseen member of the same epoch permutation.
                sample["sample_worker_id"] = torch.tensor(worker_id, dtype=torch.int64)
                sample["sample_epoch"] = torch.tensor(epoch, dtype=torch.int64)
                sample["sample_index"] = torch.tensor(position, dtype=torch.int64)
                yield sample
            epoch += 1


def get_internnav_vln_dataset(
    manifest_path: str,
    tokenizer_config: Any,
    split: str = "train",
    seed: int = 42,
    overfit_num_windows: int | None = None,
    **kwargs: Any,
) -> InternNavVLNDataset:
    """Lazy-config factory for :class:`InternNavVLNDataset`."""

    if kwargs:
        log.info(f"Unknown kwargs for get_internnav_vln_dataset: {json.dumps(kwargs, default=str)}")
    return InternNavVLNDataset(
        manifest_path=manifest_path,
        tokenizer_config=tokenizer_config,
        split=split,
        seed=seed,
        overfit_num_windows=overfit_num_windows,
    )
