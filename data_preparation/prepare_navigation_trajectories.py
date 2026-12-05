# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Join indexed RGB windows to camera poses for joint navigation SFT."""

import argparse
import json
import os
import struct
from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from cosmos_framework.data.generator.action.utils.pose_utils import convert_rotation
from data_preparation.data_check import fixed_windows, training_rows

HISTORY_FRAMES = 5
FUTURE_FRAMES = 24


@lru_cache(maxsize=128)
def _scene_layout(scene: Path) -> tuple[str, int]:
    info = scene / "meta/info.json"
    if info.is_file():
        layout = json.loads(info.read_bytes())
        return layout["data_path"], layout["chunks_size"]
    # Some partially extracted LeRobot v2 scenes retain episode files but lack meta/info.json.
    return "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", 1000


@lru_cache(maxsize=8)
def _episode(scene: Path, episode: int, column: str) -> tuple[np.ndarray, np.ndarray] | str:
    pattern, chunk_size = _scene_layout(scene)
    path = scene / pattern.format(episode_chunk=episode // chunk_size, episode_index=episode)
    if not path.is_file():
        return "missing_pose_file"
    frame_key = "index" if column == "action" else "frame_index"
    try:
        table = pq.ParquetFile(path).read(columns=[column, frame_key], use_threads=False)
        if column not in table.column_names or frame_key not in table.column_names:
            return "missing_pose_column"
        frame_ids = table[frame_key].to_numpy()
        if len(frame_ids) < 2 or not np.all(np.diff(frame_ids) == 1):
            return "nonconsecutive_pose_frames"
        if frame_key == "frame_index" and frame_ids[0] != 0:
            return "nonconsecutive_pose_frames"
        # Both sources store one 4x4 matrix per row. InternData flattens its matrix lists.
        values = table[column].combine_chunks()
        while pa.types.is_list(values.type) or pa.types.is_fixed_size_list(values.type):
            if values.null_count:
                return "invalid_pose_shape"
            if pa.types.is_list(values.type) and len(set(np.diff(values.offsets.to_numpy()))) != 1:
                return "invalid_pose_shape"
            values = values.flatten()
        poses = values.to_numpy(zero_copy_only=False).reshape(len(frame_ids), 4, 4)
    except (pa.ArrowInvalid, ValueError):
        return "invalid_pose_table"

    # InternData's per-frame action is camera-to-world in OpenGL axes. Its
    # observation.camera_extrinsic is the fixed mount. VLN-CE poses already use OpenCV axes.
    if column == "action":
        poses = poses * np.array([1, -1, -1, 1], dtype=poses.dtype)
    rot = poses[:, :3, :3]
    with np.errstate(invalid="ignore", over="ignore"):
        valid = (
            np.isfinite(poses).all(axis=(1, 2))
            & np.isclose(poses[:, 3], [0, 0, 0, 1], atol=1e-4).all(axis=1)
            & np.isclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=3e-3).all(axis=(1, 2))
            & np.isclose(np.linalg.det(rot), 1, atol=3e-3)
        )
    return poses, valid


def window_actions(row: dict, raw_root: Path, history_frames: int = 1) -> np.ndarray | str:
    src = row["source"]
    dataset = src["dataset"]
    if dataset == "InternData":
        scene = raw_root / dataset / src["domain"] / src["scene"]
        column = "action"
    elif dataset in {"r2r", "rxr"}:
        if src.get("split") != "train" and not (src.get("split") is None and src.get("train_matches")):
            raise ValueError(f"{row['uuid']}: expected a VLN-CE training episode")
        scene = raw_root / "vln_ce" / dataset / src["scene"]
        column = "pose." + src["camera"].removeprefix("observation.images.rgb.")
    else:
        raise ValueError(f"Unknown navigation source {dataset!r}")

    (window,) = row["t2w_windows"]
    start, end, stride = window["start_frame"], window["end_frame"], window["temporal_interval"]
    offset = src["start_frame"]
    if (
        not 0 <= start < end < row["nb_frames"]
        or offset < 0
        or src["end_frame"] - offset + 1 != row["nb_frames"]
        or stride < 1
        or (end - start) % stride
        or not np.isclose(row["framerate"] / stride, 10)
    ):
        raise ValueError(f"{row['uuid']}: inconsistent source frame bounds or cadence")
    episode = _episode(scene, src["local_episode"], column)
    if isinstance(episode, str):
        return episode
    poses, valid = episode
    selected = slice(offset + start, offset + end + 1, stride)
    if offset + end >= len(poses):
        return "missing_pose_frames"
    if not valid[selected].all():
        return "invalid_pose"
    sampled = poses[selected]
    if not 1 <= history_frames < len(sampled):
        raise ValueError(f"{row['uuid']}: expected observations followed by future poses")
    # backward_anchored: express every future camera in the last observed camera's frame.
    relative = np.linalg.inv(sampled[history_frames - 1]) @ sampled[history_frames:]
    rotation = convert_rotation(relative[:, :3, :3], input_format="matrix", output_format="rot6d")
    return np.concatenate((relative[:, :3, 3], rotation), axis=1).astype("<f4", copy=False)


def forecast_spans(n: int, stride: int) -> Iterator[tuple[int, int]]:
    """Advance by one prediction horizon, end-aligning the last full window."""
    length = HISTORY_FRAMES + FUTURE_FRAMES
    if n >= length:
        last = n - length
        for start in range(0, last, FUTURE_FRAMES):
            yield start * stride, (start + length - 1) * stride
        yield last * stride, (n - 1) * stride


def forecast_rows(source: Path, roots: tuple[Path, ...], short_recordings: Counter) -> Iterator[dict]:
    for dataset, row in training_rows(source, check_media=True, target_fps=10):
        stride = row["t2w_windows"][0]["temporal_interval"]
        n = 1 + (row["nb_frames"] - 1) // stride
        if n < HISTORY_FRAMES + FUTURE_FRAMES:
            short_recordings[dataset] += 1
            continue
        row["source"].setdefault("dataset", dataset)
        windows = fixed_windows(
            dataset, row, roots, spans=forecast_spans(n, stride), caption_start_offset=HISTORY_FRAMES * stride
        )
        for number, window in enumerate(windows):
            yield {**row, "uuid": f"{row['uuid']}/w{number:04d}", "t2w_windows": [window]}


def indexed_rows(source: Path) -> Iterator[dict]:
    with source.open("rb") as manifest:
        yield from map(json.loads, manifest)


def prepare(
    source_dir: Path | None,
    raw_root: Path,
    output_dir: Path,
    *,
    recording_manifest: Path | None = None,
    instruction_roots: tuple[Path, ...] = (),
) -> dict:
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Pose dataset root does not exist: {raw_root}")
    short_recordings = Counter()
    if recording_manifest is not None and source_dir is None:
        source = recording_manifest
        history_frames = HISTORY_FRAMES
        roots = instruction_roots or (source.parent.parent / "archive_rgb/InternData", raw_root / "InternData")
        windows = forecast_rows(source, roots, short_recordings)
        expected = None
    elif source_dir is not None and recording_manifest is None:
        source = source_dir / "train/video_dataset_file.jsonl"
        history_frames = 1
        expected = json.loads((source.parent / "coverage.json").read_bytes())["total_windows"]
        windows = indexed_rows(source)
    else:
        raise ValueError("Specify one recording manifest or one legacy window bundle")
    target = output_dir / "train"
    if target.exists():
        raise FileExistsError(f"Dataset already exists at {target}. Choose a fresh output directory.")
    kept = Counter()
    excluded = defaultdict(Counter)
    rows = 0
    total_actions = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        draft = Path(staging) / "train"
        draft.mkdir()
        with (
            (draft / "video_dataset_file.jsonl").open("wb") as out,
            (draft / "video_dataset_file.idx").open("wb") as index,
            (draft / "camera_trajectory.f32").open("wb") as labels,
        ):
            for row in windows:
                dataset = row["source"]["dataset"]
                rows += 1
                action = window_actions(row, raw_root, history_frames)
                if isinstance(action, str):
                    excluded[dataset][action] += 1
                    continue
                if recording_manifest is not None and len(action) != FUTURE_FRAMES:
                    raise ValueError(f"{row['uuid']}: expected {FUTURE_FRAMES} future camera poses")
                index.write(struct.pack("<Q", out.tell()))
                row["trajectory_start"] = total_actions
                if not os.path.isabs(row["vision_path"]):
                    row["vision_path"] = str((source.parent / row["vision_path"]).resolve())
                out.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                labels.write(action.tobytes())
                total_actions += len(action)
                kept[dataset] += 1
            index.write(struct.pack("<Q", out.tell()))
        if not kept or (expected is not None and rows != expected):
            raise ValueError(f"Read {rows} of {expected} source windows and retained {sum(kept.values())}")
        report = dict(
            source_manifest=str(source.resolve()),
            raw_root=str(raw_root.resolve()),
            source_windows=rows,
            total_windows=sum(kept.values()),
            windows=dict(kept),
            excluded=dict(excluded),
            trajectory_rows=total_actions,
            history_frames=history_frames,
            fps=10,
        )
        if recording_manifest is not None:
            report.update(future_frames=FUTURE_FRAMES, short_recordings=dict(short_recordings))
        (draft / "coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        draft.rename(target)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--source-dir", type=Path, help="Legacy first-frame recipe: use its existing RGB windows")
    source_group.add_argument("--source-manifest", type=Path, help="Full recording manifest for 5+24 WAM training")
    parser.add_argument(
        "--interndata-root", type=Path, action="append", help="InternData annotation root, in precedence order"
    )
    parser.add_argument("--raw-root", type=Path, default=Path("../dataset"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.source_dir is None and args.source_manifest is None:
        args.source_manifest = Path("../cosmos_assets/examples/data/navigation_sft/train/video_dataset_file.jsonl")
    output = args.output_dir or Path(
        "outputs/navigation_trajectory" if args.source_dir else "outputs/navigation_trajectory_history5_future24"
    )
    print(
        json.dumps(
            prepare(
                args.source_dir,
                args.raw_root,
                output,
                recording_manifest=args.source_manifest,
                instruction_roots=tuple(args.interndata_root or ()),
            ),
            indent=2,
        )
    )
