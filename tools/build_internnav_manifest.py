#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Audit InternData and build the compact episode manifest used by VLN SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cosmos_framework.data.generator.local_datasets.internnav_vln_dataset import (
    FUTURE_SOURCE_SPAN,
    SOURCE_FPS,
    TRAJECTORY_OFFSETS,
    WINDOW_STRIDE,
    select_full_route_instruction,
    strict_window_count,
)


def _scene_split(relative_scene: str, validation_fraction: float) -> str:
    value = int.from_bytes(hashlib.sha256(relative_scene.encode()).digest()[:8], "little") / 2**64
    return "val" if value < validation_fraction else "train"


def _trajectory_batch(poses: np.ndarray, starts: np.ndarray) -> np.ndarray:
    future = starts[:, None] + np.asarray(TRAJECTORY_OFFSETS, dtype=np.int64)[None]
    positions = poses[:, :2, 3]
    forwards = -poses[:, :2, 2]
    forward_norm = np.linalg.norm(forwards, axis=-1, keepdims=True)
    if np.any(forward_norm < 1.0e-6):
        raise ValueError("Camera local -Z has no valid projection onto the world-XY navigation plane.")
    forwards = forwards / forward_norm
    rights = np.stack([forwards[:, 1], -forwards[:, 0]], axis=-1)
    displacement = positions[future] - positions[starts, None]
    current_forward = forwards[starts]
    future_forward = forwards[future]
    return np.stack(
        [
            np.einsum("bkd,bd->bk", displacement, rights[starts]),
            np.einsum("bkd,bd->bk", displacement, current_forward),
            current_forward[:, None, 0] * future_forward[..., 1] - current_forward[:, None, 1] * future_forward[..., 0],
            np.einsum("bkd,bd->bk", future_forward, current_forward),
        ],
        axis=-1,
    )


def _read_info(scene_root: Path) -> dict[str, Any]:
    with open(scene_root / "meta" / "info.json") as handle:
        info = json.load(handle)
    if float(info["fps"]) != SOURCE_FPS:
        raise ValueError(f"{scene_root}: expected {SOURCE_FPS:g} FPS, got {info['fps']}.")
    return info


def build_manifest(dataset_root: Path, output_path: Path, validation_fraction: float) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    waypoint_sum = np.zeros(4, dtype=np.float64)
    waypoint_sum_sq = np.zeros(4, dtype=np.float64)
    waypoint_count = 0
    split_windows = {"train": 0, "val": 0}
    skipped_short = 0
    skipped_instruction = 0

    episode_files = sorted(dataset_root.glob("*/*/meta/episodes.jsonl"))
    if not episode_files:
        raise FileNotFoundError(f"No */*/meta/episodes.jsonl files found below {dataset_root}.")

    for episodes_path in episode_files:
        scene_root = episodes_path.parent.parent
        relative_scene = scene_root.relative_to(dataset_root).as_posix()
        domain, scene = relative_scene.split("/", 1)
        info = _read_info(scene_root)
        split = _scene_split(relative_scene, validation_fraction)

        with open(episodes_path) as handle:
            episodes = [json.loads(line) for line in handle if line.strip()]
        for episode in episodes:
            episode_index = int(episode["episode_index"])
            chunk = episode_index // int(info.get("chunks_size", 1000))
            parquet_path = scene_root / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"
            if not parquet_path.is_file():
                raise FileNotFoundError(f"Missing trajectory parquet: {parquet_path}")
            parquet_file = pq.ParquetFile(parquet_path)
            num_frames = int(parquet_file.metadata.num_rows)
            num_windows = strict_window_count(num_frames)
            if num_windows == 0:
                skipped_short += 1
                continue

            instruction = select_full_route_instruction(episode)
            if not instruction:
                skipped_instruction += 1
                continue

            last_start = (num_windows - 1) * WINDOW_STRIDE
            if not last_start + FUTURE_SOURCE_SPAN < num_frames:
                raise AssertionError(
                    f"Strict-tail invariant failed for {parquet_path}: {last_start}+96 !< {num_frames}."
                )
            split_windows[split] += num_windows
            records.append(
                {
                    "domain": domain,
                    "scene": scene,
                    "scene_root": str(scene_root.resolve()),
                    "episode_index": episode_index,
                    "chunk_size": int(info.get("chunks_size", 1000)),
                    "num_frames": num_frames,
                    "instruction": instruction,
                    "split": split,
                }
            )

            if split == "train":
                poses = np.asarray(
                    pq.read_table(parquet_path, columns=["action"])["action"].to_pylist(), dtype=np.float64
                ).reshape(-1, 4, 4)
                expected_bottom = np.broadcast_to(np.asarray([0.0, 0.0, 0.0, 1.0]), poses[:, 3].shape)
                if not np.allclose(poses[:, 3], expected_bottom, atol=1.0e-4):
                    raise ValueError(f"{parquet_path}: action is not a homogeneous 4x4 pose trajectory.")
                starts = np.arange(0, num_frames - FUTURE_SOURCE_SPAN, WINDOW_STRIDE, dtype=np.int64)
                waypoints = _trajectory_batch(poses, starts).reshape(-1, 4)
                waypoint_sum += waypoints.sum(axis=0)
                waypoint_sum_sq += np.square(waypoints).sum(axis=0)
                waypoint_count += waypoints.shape[0]

    if not records or waypoint_count == 0:
        raise ValueError("No trainable InternData episodes were found.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), output_path, compression="zstd")

    mean = waypoint_sum / waypoint_count
    variance = np.maximum(waypoint_sum_sq / waypoint_count - np.square(mean), 1.0e-12)
    std = np.sqrt(variance)
    stats = {
        "dataset_root": str(dataset_root.resolve()),
        "manifest": str(output_path.resolve()),
        "episodes": len(records),
        "train_windows": split_windows["train"],
        "val_windows": split_windows["val"],
        "skipped_short_episodes": skipped_short,
        "skipped_missing_instruction": skipped_instruction,
        "source_fps": SOURCE_FPS,
        "window_stride": WINDOW_STRIDE,
        "future_source_span": FUTURE_SOURCE_SPAN,
        "trajectory_offsets": list(TRAJECTORY_OFFSETS),
        "trajectory_frame": "world_xy_projected_camera_right_forward_yaw_about_z",
        "trajectory_mean": mean.tolist(),
        "trajectory_std": std.tolist(),
    }
    stats_path = output_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output parquet (default: <dataset_root>/internnav_episodes.parquet).",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    args = parser.parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1.")
    dataset_root = args.dataset_root.expanduser().resolve()
    output = args.output or dataset_root / "internnav_episodes.parquet"
    stats = build_manifest(dataset_root, output.resolve(), args.validation_fraction)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
