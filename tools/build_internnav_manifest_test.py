# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cosmos_framework.data.generator.local_datasets.internnav_vln_dataset import (
    MANIFEST_METADATA,
    InternNavVLNDataset,
    egocentric_se2_waypoints,
    strict_window_starts,
)
from tools import build_internnav_manifest as builder


def _poses(length: int) -> np.ndarray:
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], length, axis=0)
    poses[:, :3, :3] = np.asarray([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    poses[:, 1, 3] = np.arange(length) * 0.1
    return poses


def _scene(root: Path, name: str) -> None:
    scene = root / "domain" / name
    (scene / "meta").mkdir(parents=True)
    (scene / "data" / "chunk-000").mkdir(parents=True)
    (scene / "meta" / "info.json").write_text(json.dumps({"fps": 30, "chunks_size": 1000}))
    episodes = []
    for index, (length, summary) in enumerate(
        [(97, True), (111, True), (601, True), (96, True), (112, False), (96, False)]
    ):
        tasks = [{"sub_instruction": "must never be used", "revised_sub_instruction": "nor this"}]
        if summary:
            tasks.append({"sum_instruction": f" complete route {index} "})
        episodes.append({"episode_index": index, "tasks": tasks})
        pq.write_table(
            pa.table({"action": _poses(length).reshape(length, 16).tolist()}),
            scene / "data" / "chunk-000" / f"episode_{index:06d}.parquet",
        )
    (scene / "meta" / "episodes.jsonl").write_text("".join(json.dumps(episode) + "\n" for episode in episodes))


def test_manifest_sum_only_tail_statistics_and_preservation(tmp_path, monkeypatch) -> None:
    root = tmp_path / "data"
    _scene(root, "train")
    _scene(root, "val")
    monkeypatch.setattr(builder, "_scene_split", lambda scene, fraction: scene.rsplit("/", 1)[-1])
    legacy = root / "internnav_episodes.parquet"
    legacy.write_bytes(b"untouched original manifest")
    legacy_stats = root / "internnav_episodes.stats.json"
    legacy_stats.write_text('{"original": true}\n')
    output = root / "new.parquet"
    stats = builder.build_manifest(root, output, 0.02, workers=2)
    assert legacy.read_bytes() == b"untouched original manifest"
    assert legacy_stats.read_text() == '{"original": true}\n'
    assert stats["source_episodes"] == 12
    assert stats["episodes"] == stats["excluded_episodes"] == 6
    assert stats["train_windows"] == stats["val_windows"] == 38
    assert stats["train_added_tail_windows"] == stats["val_added_tail_windows"] == 2
    assert stats["skipped_short_episodes"] == 4
    assert stats["skipped_missing_summary"] == 4  # Includes two also-short episodes.
    assert stats["skipped_missing_summary_eligible_length"] == 2
    assert stats["generator_fps"] == 10
    assert stats["frame_stride"] == 3
    table = pq.read_table(output)
    assert all(table.schema.metadata[key] == value for key, value in MANIFEST_METADATA.items())
    rows = table.to_pylist()
    assert all(row["instruction_source"] == "sum_instruction" for row in rows)
    assert all(row["instruction"] == f"complete route {row['episode_index']}" for row in rows)
    excluded = [json.loads(line) for line in output.with_suffix(".excluded.jsonl").read_text().splitlines()]
    assert len(excluded) == 6
    assert {tuple(row["reasons"]) for row in excluded} == {
        ("short_episode",),
        ("missing_summary",),
        ("short_episode", "missing_summary"),
    }
    waypoints = np.concatenate(
        [
            egocentric_se2_waypoints(_poses(length), start)
            for length in (97, 111, 601)
            for start in strict_window_starts(length)
        ]
    ).astype(np.float64)
    np.testing.assert_allclose(stats["trajectory_mean"], waypoints.mean(axis=0), atol=1e-6)
    expected_std = np.sqrt(np.maximum(waypoints.var(axis=0), 1e-12))
    np.testing.assert_allclose(stats["trajectory_std"], expected_std, atol=1e-6)
    sequential = root / "new_sequential.parquet"
    sequential_stats = builder.build_manifest(root, sequential, 0.02, workers=1)
    assert pq.read_table(sequential).equals(table)
    for key in ("trajectory_mean", "trajectory_std", "train_windows", "val_windows"):
        assert sequential_stats[key] == stats[key]
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        builder.build_manifest(root, output, 0.02)


@pytest.mark.parametrize("bad_field", ["instruction_source", "instruction", "num_windows", "num_frames"])
def test_loader_rejects_invalid_v2_manifest_rows(tmp_path, bad_field) -> None:
    record = dict(
        scene="test",
        episode_index=0,
        split="train",
        instruction="whole route",
        instruction_source="sum_instruction",
        num_frames=97,
        num_windows=1,
    )
    record[bad_field] = {
        "instruction_source": "sub_instruction",
        "instruction": "  ",
        "num_windows": 2,
        "num_frames": 96,
    }[bad_field]
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.Table.from_pylist([record]).replace_schema_metadata(MANIFEST_METADATA), path)
    with pytest.raises(ValueError, match="Invalid sum-only/full-coverage manifest row"):
        InternNavVLNDataset(str(path), tokenizer_config=None)
