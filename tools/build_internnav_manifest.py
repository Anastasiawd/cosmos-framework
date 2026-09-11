#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Audit InternData and build the compact episode manifest used by VLN SFT."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cosmos_framework.data.generator.local_datasets.internnav_vln_dataset import (
    FRAME_STRIDE,
    FUTURE_SOURCE_SPAN,
    GENERATOR_FPS,
    MANIFEST_FILENAME,
    MANIFEST_METADATA,
    SOURCE_FPS,
    TRAJECTORY_OFFSETS,
    WINDOW_STRIDE,
    select_full_route_instruction,
    strict_window_starts,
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


@dataclass
class _SceneAudit:
    records: list[dict[str, Any]] = field(default_factory=list)
    excluded: list[dict[str, Any]] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    waypoint_sum: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    waypoint_sum_sq: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))


def _audit_scene(episodes_path: Path, dataset_root: Path, validation_fraction: float) -> _SceneAudit:
    result = _SceneAudit()
    scene_root = episodes_path.parent.parent
    resolved_scene_root = str(scene_root.resolve())
    relative_scene = scene_root.relative_to(dataset_root).as_posix()
    domain, scene = relative_scene.split("/", 1)
    info = _read_info(scene_root)
    split = _scene_split(relative_scene, validation_fraction)
    with episodes_path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            episode = json.loads(line)
            result.counts["source_episodes"] += 1
            episode_index = int(episode["episode_index"])
            chunk = episode_index // int(info.get("chunks_size", 1000))
            parquet_path = scene_root / "data" / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.parquet"
            if not parquet_path.is_file():
                raise FileNotFoundError(f"Missing trajectory parquet: {parquet_path}")
            instruction = select_full_route_instruction(episode)
            with pq.ParquetFile(parquet_path) as parquet_file:
                num_frames = int(parquet_file.metadata.num_rows)
                starts = np.asarray(strict_window_starts(num_frames), dtype=np.int64)
                reasons = []
                if len(starts) == 0:
                    reasons.append("short_episode")
                    result.counts["skipped_short_episodes"] += 1
                if not instruction:
                    reasons.append("missing_summary")
                    result.counts["skipped_missing_summary"] += 1
                    if len(starts):
                        result.counts["skipped_missing_summary_eligible_length"] += 1
                if reasons:
                    result.excluded.append(
                        dict(
                            domain=domain,
                            scene=scene,
                            episode_index=episode_index,
                            num_frames=num_frames,
                            reasons=reasons,
                        )
                    )
                    continue
                # Read poses once, reusing the already-open parquet metadata.
                # Scene-level threads provide I/O concurrency without spawning
                # an Arrow thread pool for each small episode file.
                if split == "train":
                    poses = np.asarray(
                        parquet_file.read(columns=["action"], use_threads=False)["action"].to_pylist(), dtype=np.float64
                    ).reshape(-1, 4, 4)

            num_windows = len(starts)
            last_sampled_frame = ((num_frames - 1) // FRAME_STRIDE) * FRAME_STRIDE
            if starts[-1] + FUTURE_SOURCE_SPAN != last_sampled_frame:
                raise AssertionError(f"Full-coverage tail invariant failed for {parquet_path}.")
            result.counts[f"{split}_windows"] += num_windows
            result.counts[f"{split}_episodes"] += 1
            result.counts[f"{split}_sampled_rgb_frames"] += last_sampled_frame // FRAME_STRIDE + 1
            result.counts[f"{split}_added_tail_windows"] += int(starts[-1] % WINDOW_STRIDE != 0)
            result.records.append(
                dict(
                    domain=domain,
                    scene=scene,
                    scene_root=resolved_scene_root,
                    episode_index=episode_index,
                    chunk_size=int(info.get("chunks_size", 1000)),
                    num_frames=num_frames,
                    num_windows=num_windows,
                    instruction=instruction,
                    instruction_source="sum_instruction",
                    split=split,
                )
            )
            if split == "train":
                if len(poses) != num_frames:
                    raise ValueError(f"{parquet_path}: pose count does not match RGB frame index space.")
                expected_bottom = np.broadcast_to(np.asarray([0.0, 0.0, 0.0, 1.0]), poses[:, 3].shape)
                if not np.allclose(poses[:, 3], expected_bottom, atol=1.0e-4):
                    raise ValueError(f"{parquet_path}: action is not a homogeneous 4x4 pose trajectory.")
                waypoints = _trajectory_batch(poses, starts).reshape(-1, 4)
                result.waypoint_sum += waypoints.sum(axis=0)
                result.waypoint_sum_sq += np.square(waypoints).sum(axis=0)
                result.counts["waypoint_count"] += waypoints.shape[0]
    return result


def build_manifest(
    dataset_root: Path, output_path: Path, validation_fraction: float, *, workers: int = 8
) -> dict[str, Any]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if workers < 1:
        raise ValueError("workers must be positive.")
    stats_path = output_path.with_suffix(".stats.json")
    excluded_path = output_path.with_suffix(".excluded.jsonl")
    for path in (output_path, stats_path, excluded_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}; choose a new --output path.")

    episode_files = sorted(dataset_root.glob("*/*/meta/episodes.jsonl"))
    if not episode_files:
        raise FileNotFoundError(f"No */*/meta/episodes.jsonl files found below {dataset_root}.")
    total = _SceneAudit()
    started = time.monotonic()
    print(
        f"Auditing {len(episode_files)} scenes with {workers} workers (sum-only, RGB 10 Hz full coverage).",
        file=sys.stderr,
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda path: _audit_scene(path, dataset_root, validation_fraction), episode_files)
        # Ordered reduction preserves row order, splits and deterministic
        # floating-point statistics regardless of scene worker scheduling.
        for index, result in enumerate(results, start=1):
            total.records.extend(result.records)
            total.excluded.extend(result.excluded)
            total.counts.update(result.counts)
            total.waypoint_sum += result.waypoint_sum
            total.waypoint_sum_sq += result.waypoint_sum_sq
            if index % 10 == 0 or index == len(episode_files):
                print(
                    f"Scenes {index}/{len(episode_files)} | episodes {total.counts['source_episodes']} | "
                    f"accepted {len(total.records)} | excluded {len(total.excluded)} | "
                    f"elapsed {time.monotonic() - started:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

    waypoint_count = total.counts["waypoint_count"]
    if not total.records or waypoint_count == 0:
        raise ValueError("No trainable InternData episodes were found.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(total.records).replace_schema_metadata(MANIFEST_METADATA)
    with output_path.open("xb") as handle:
        pq.write_table(table, handle, compression="zstd")
    with excluded_path.open("x") as handle:
        for record in total.excluded:
            handle.write(json.dumps(record) + "\n")

    mean = total.waypoint_sum / waypoint_count
    variance = np.maximum(total.waypoint_sum_sq / waypoint_count - np.square(mean), 1.0e-12)
    std = np.sqrt(variance)
    stats = {
        "dataset_root": str(dataset_root.resolve()),
        "manifest": str(output_path.resolve()),
        "manifest_version": 2,
        "instruction_policy": "sum_only",
        "window_policy": "rgb_10hz_full_coverage_v1",
        "supervision_source": "rgb_jpeg",
        "episodes": len(total.records),
        "excluded_episodes": len(total.excluded),
        "excluded_report": str(excluded_path.resolve()),
        **{
            key: total.counts[key]
            for key in (
                "source_episodes",
                "train_episodes",
                "val_episodes",
                "train_windows",
                "val_windows",
                "train_added_tail_windows",
                "val_added_tail_windows",
                "train_sampled_rgb_frames",
                "val_sampled_rgb_frames",
                "skipped_short_episodes",
                "skipped_missing_summary",
                "skipped_missing_summary_eligible_length",
            )
        },
        "source_fps": SOURCE_FPS,
        "generator_fps": GENERATOR_FPS,
        "frame_stride": FRAME_STRIDE,
        "window_stride": WINDOW_STRIDE,
        "future_source_span": FUTURE_SOURCE_SPAN,
        "trajectory_offsets": list(TRAJECTORY_OFFSETS),
        "trajectory_frame": "world_xy_projected_camera_right_forward_yaw_about_z",
        "trajectory_mean": mean.tolist(),
        "trajectory_std": std.tolist(),
    }
    with stats_path.open("x") as handle:
        handle.write(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output parquet (default: <dataset_root>/{MANIFEST_FILENAME}; existing files are never overwritten).",
    )
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=8, help="Parallel scene audits (default: 8).")
    args = parser.parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1.")
    dataset_root = args.dataset_root.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    output = args.output or dataset_root / MANIFEST_FILENAME
    stats = build_manifest(dataset_root, output.resolve(), args.validation_fraction, workers=args.workers)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
