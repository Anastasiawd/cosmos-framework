# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import numpy as np
import pytest
import torch

from cosmos_framework.data.generator.local_datasets.internnav_vln_dataset import (
    GENERATOR_OFFSETS,
    INFINITE_DATASET_LENGTH,
    InternNavVLNDataset,
    egocentric_se2_waypoints,
    generator_frame_indexes,
    history_frame_indexes,
    select_full_route_instruction,
    strict_window_count,
)


def test_infinite_dataset_length_does_not_claim_one_finite_cycle() -> None:
    dataset = object.__new__(InternNavVLNDataset)
    dataset.total_windows = 32
    assert len(dataset) == INFINITE_DATASET_LENGTH
    assert dataset.total_windows == 32


def _index_only_dataset(*, total_windows: int, shard_rank: int, shard_world_size: int):
    dataset = object.__new__(InternNavVLNDataset)
    dataset.total_windows = total_windows
    dataset.seed = 42
    dataset.shard_rank = shard_rank
    dataset.shard_world_size = shard_world_size
    dataset.process_window = lambda flat_index: {"flat_index": torch.tensor(flat_index)}
    return dataset


def test_epoch_permutation_is_disjoint_across_ranks_and_covers_every_window() -> None:
    total_windows = 101
    rank_streams = []
    for rank in range(4):
        dataset = _index_only_dataset(total_windows=total_windows, shard_rank=rank, shard_world_size=4)
        expected_rank_size = len(range(rank, total_windows, 4))
        iterator = iter(dataset)
        rank_streams.append([int(next(iterator)["flat_index"]) for _ in range(expected_rank_size)])

    flattened = [flat_index for rank_stream in rank_streams for flat_index in rank_stream]
    assert len(flattened) == total_windows
    assert len(set(flattened)) == total_windows
    assert set(flattened) == set(range(total_windows))


def test_resume_continues_at_next_unseen_window(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _index_only_dataset(total_windows=17, shard_rank=0, shard_world_size=1)
    expected_order = np.random.default_rng(42).permutation(17)
    monkeypatch.setenv("COSMOS_DL_STATE_WORKER_0_EPOCH", "0")
    monkeypatch.setenv("COSMOS_DL_STATE_WORKER_0_INDEX", "5")

    sample = next(iter(dataset))

    assert int(sample["flat_index"]) == int(expected_order[6])
    assert int(sample["sample_epoch"]) == 0
    assert int(sample["sample_index"]) == 6


def test_strict_windows_never_pad_future_tail() -> None:
    assert strict_window_count(96) == 0
    assert strict_window_count(97) == 1
    assert strict_window_count(111) == 1
    assert strict_window_count(112) == 2
    assert generator_frame_indexes(15, 112) == tuple(15 + offset for offset in GENERATOR_OFFSETS)
    with pytest.raises(ValueError, match="cannot be padded"):
        generator_frame_indexes(16, 112)


def test_only_history_is_left_padded() -> None:
    assert history_frame_indexes(0) == (0, 0, 0, 0, 0)
    assert history_frame_indexes(30) == (0, 0, 0, 15, 30)
    assert history_frame_indexes(60) == (0, 15, 30, 45, 60)


def test_egocentric_waypoints_are_aligned_to_video_horizon() -> None:
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 97, axis=0)
    poses[:, 1, 3] = np.arange(97, dtype=np.float32) * 0.1
    yaw = np.arange(97, dtype=np.float32) * 0.01
    # Camera columns are right, pitched local-up, and local +Z (backward).
    pitch = np.deg2rad(30.0)
    poses[:, 0, 0] = np.cos(yaw)
    poses[:, 1, 0] = np.sin(yaw)
    poses[:, 2, 0] = 0.0
    poses[:, 0, 1] = -np.sin(yaw) * np.sin(pitch)
    poses[:, 1, 1] = np.cos(yaw) * np.sin(pitch)
    poses[:, 2, 1] = np.cos(pitch)
    poses[:, 0, 2] = np.sin(yaw) * np.cos(pitch)
    poses[:, 1, 2] = -np.cos(yaw) * np.cos(pitch)
    poses[:, 2, 2] = np.sin(pitch)
    waypoints = egocentric_se2_waypoints(poses, 0)
    expected_yaw = np.asarray([0.24, 0.48, 0.72, 0.96])
    # Pitch does not alter either ground-plane distance or yaw.
    np.testing.assert_allclose(waypoints[:, 0], 0.0, atol=1.0e-6)
    np.testing.assert_allclose(waypoints[:, 1], [2.4, 4.8, 7.2, 9.6], atol=1.0e-5)
    np.testing.assert_allclose(waypoints[:, 2], np.sin(expected_yaw), atol=1.0e-6)
    np.testing.assert_allclose(waypoints[:, 3], np.cos(expected_yaw), atol=1.0e-6)


def test_full_route_instruction_and_fallback() -> None:
    assert (
        select_full_route_instruction(
            {"tasks": [{"revised_sub_instruction": "first"}, {"sum_instruction": "whole route"}]}
        )
        == "whole route"
    )
    assert (
        select_full_route_instruction({"tasks": [{"revised_sub_instruction": "first"}, {"sub_instruction": "second"}]})
        == "first second"
    )
