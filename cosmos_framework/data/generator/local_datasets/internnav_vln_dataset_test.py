# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from itertools import islice
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image

from cosmos_framework.data.generator.local_datasets.internnav_vln_dataset import (
    FRAME_STRIDE,
    GENERATOR_OFFSETS,
    INFINITE_DATASET_LENGTH,
    InternNavVLNDataset,
    egocentric_se2_waypoints,
    generator_frame_indexes,
    history_frame_indexes,
    select_full_route_instruction,
    strict_window_count,
    strict_window_start,
    strict_window_starts,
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


@pytest.mark.parametrize("world_size", [4, 8])
def test_epoch_permutation_is_disjoint_across_ranks_and_covers_every_window(world_size: int) -> None:
    total_windows = 101
    rank_streams = []
    for rank in range(world_size):
        dataset = _index_only_dataset(total_windows=total_windows, shard_rank=rank, shard_world_size=world_size)
        expected_rank_size = len(range(rank, total_windows, world_size))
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
    assert strict_window_count(98) == 1
    assert strict_window_count(99) == 1
    assert strict_window_count(100) == 2
    assert strict_window_count(111) == 2
    assert strict_window_count(112) == 2
    assert strict_window_starts(111) == (0, 12)
    assert strict_window_starts(112) == (0, 15)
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


def test_full_route_instruction_is_strictly_sum_only() -> None:
    assert (
        select_full_route_instruction(
            {"tasks": [{"revised_sub_instruction": "first"}, {"sum_instruction": "whole route"}]}
        )
        == "whole route"
    )
    assert (
        select_full_route_instruction({"tasks": [{"revised_sub_instruction": "first"}, {"sub_instruction": "second"}]})
        == ""
    )
    assert select_full_route_instruction({"tasks": [{"sum_instruction": "  "}, {"sub_instruction": "no"}]}) == ""
    assert select_full_route_instruction({"tasks": [{"sum_instruction": 42}]}) == ""
    assert select_full_route_instruction({}) == ""
    assert select_full_route_instruction({"tasks": [{"sum_instruction": "  entire route  "}]}) == "entire route"


def test_all_10hz_frames_are_covered_including_tail() -> None:
    for num_frames in range(97, 2049):
        starts = strict_window_starts(num_frames)
        assert len(starts) == strict_window_count(num_frames)
        assert starts == tuple(sorted(set(starts)))
        assert starts[0] == 0
        assert starts[-1] + 96 == ((num_frames - 1) // FRAME_STRIDE) * FRAME_STRIDE
        all_frames = set()
        supervised_frames = set()
        for index, start in enumerate(starts):
            assert strict_window_start(num_frames, index) == start
            assert start % FRAME_STRIDE == 0
            frames = generator_frame_indexes(start, num_frames)
            assert len(frames) == len(set(frames)) == 33
            assert frames[-1] < num_frames
            all_frames.update(frames)
            supervised_frames.update(frames[1:])
        assert all_frames == set(range(0, num_frames, FRAME_STRIDE))
        # Frame zero is the clean condition, not a future supervision target.
        assert supervised_frames == set(range(FRAME_STRIDE, num_frames, FRAME_STRIDE))


@pytest.mark.parametrize("stride", [-3, 0, 1, 4, 99])
def test_invalid_window_strides_are_rejected(stride: int) -> None:
    with pytest.raises(ValueError, match="Window stride"):
        strict_window_count(601, stride=stride)


def test_flat_indexes_include_each_episodes_aligned_tail() -> None:
    dataset = object.__new__(InternNavVLNDataset)
    lengths = [97, 111, 112, 601, 602, 603]
    dataset.records = [{"num_frames": length} for length in lengths]
    dataset.window_counts = [strict_window_count(length) for length in lengths]
    dataset.cumulative_windows = np.cumsum(dataset.window_counts)
    dataset.total_windows = int(dataset.cumulative_windows[-1])
    expected = [(record, start) for record, length in enumerate(lengths) for start in strict_window_starts(length)]
    assert [dataset._flat_window(index) for index in range(dataset.total_windows)] == expected
    for invalid in (-1, dataset.total_windows):
        with pytest.raises(IndexError):
            dataset._flat_window(invalid)


@pytest.mark.parametrize("num_workers", [1, 4])
def test_eight_rank_worker_shards_and_resume_cover_same_permutation(monkeypatch, num_workers: int) -> None:
    from cosmos_framework.callbacks.cosmos_dataloader_state import CosmosDataLoaderStateCallback

    total_windows = 1001  # Deliberately not divisible by 8 or 32.
    world_size = 8
    all_seen = []
    for rank in range(world_size):
        checkpoint = CosmosDataLoaderStateCallback()
        expected_by_worker = []
        for worker in range(num_workers):
            monkeypatch.setattr(
                torch.utils.data, "get_worker_info", lambda w=worker: SimpleNamespace(id=w, num_workers=num_workers)
            )
            dataset = _index_only_dataset(total_windows=total_windows, shard_rank=rank, shard_world_size=world_size)
            order = np.random.default_rng(42).permutation(total_windows)[
                rank * num_workers + worker :: world_size * num_workers
            ]
            expected_by_worker.append(order)
            prefix = list(islice(iter(dataset), 3 + worker))
            for sample in prefix:
                checkpoint._update_state_from_batch(sample)
                all_seen.append(int(sample["flat_index"]))
            assert [int(sample["flat_index"]) for sample in prefix] == order[: 3 + worker].tolist()

        restored = CosmosDataLoaderStateCallback()
        restored.load_state_dict(checkpoint.state_dict())
        for worker, order in enumerate(expected_by_worker):
            monkeypatch.setattr(
                torch.utils.data, "get_worker_info", lambda w=worker: SimpleNamespace(id=w, num_workers=num_workers)
            )
            dataset = _index_only_dataset(total_windows=total_windows, shard_rank=rank, shard_world_size=world_size)
            iterator = iter(dataset)
            suffix = list(islice(iterator, len(order) - (3 + worker)))
            assert [int(sample["flat_index"]) for sample in suffix] == order[3 + worker :].tolist()
            all_seen.extend(int(sample["flat_index"]) for sample in suffix)
            next_epoch = next(iterator)
            assert int(next_epoch["sample_epoch"]) == 1
            assert int(next_epoch["sample_index"]) == 0
    assert sorted(all_seen) == list(range(total_windows))


def test_resume_at_epoch_boundary(monkeypatch) -> None:
    dataset = _index_only_dataset(total_windows=17, shard_rank=0, shard_world_size=8)
    monkeypatch.setenv("COSMOS_DL_STATE_WORKER_0_EPOCH", "2")
    monkeypatch.setenv("COSMOS_DL_STATE_WORKER_0_INDEX", "2")  # This rank has three windows.
    sample = next(iter(dataset))
    assert int(sample["sample_epoch"]) == 3
    assert int(sample["sample_index"]) == 0
    assert int(sample["flat_index"]) == int(np.random.default_rng(45).permutation(17)[0])


def test_legacy_manifest_is_rejected_before_processor_initialization(tmp_path) -> None:
    path = tmp_path / "legacy.parquet"
    pq.write_table(pa.table({"instruction": ["unverified old instruction"]}), path)
    with pytest.raises(ValueError, match="sum-only/full-coverage v2"):
        InternNavVLNDataset(str(path), tokenizer_config=None)


def test_windows_read_rgb_jpegs_and_reuse_the_episode_summary(tmp_path) -> None:
    rgb_dir = tmp_path / "videos" / "chunk-000" / "observation.images.rgb"
    rgb_dir.mkdir(parents=True)
    for frame in range(0, 111, 3):
        Image.new("RGB", (16, 16), color=(frame, frame, frame)).save(rgb_dir / f"episode_000000_{frame:03d}.jpg")
    dataset = object.__new__(InternNavVLNDataset)
    record = dict(
        domain="test",
        scene="scene",
        scene_root=str(tmp_path),
        episode_index=0,
        num_frames=111,
        instruction="leave room, turn right, enter bedroom",
    )
    dataset.records = [
        record,
        {**record, "scene": "other", "episode_index": 1, "instruction": "another complete route"},
    ]
    dataset.domain_to_indices = {"test": [0, 1]}
    dataset.seed = 42
    dataset.total_windows = 4
    dataset.cumulative_windows = np.asarray([2, 4])
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 111, axis=0)
    poses[:, :3, :3] = np.asarray([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    dataset._load_poses = lambda _: poses
    seen_instructions = []

    def reasoner_inputs(history, instruction):
        assert len(history) == 5
        seen_instructions.append(instruction)
        return dict(
            input_ids=torch.tensor([1]),
            attention_mask=torch.tensor([1]),
            pixel_values_videos=torch.zeros(1),
            video_grid_thw=torch.tensor([[5, 1, 1]]),
        )

    dataset._reasoner_inputs = reasoner_inputs
    for index, expected_start in enumerate((0, 12)):
        sample = dataset.process_window(index)
        assert tuple(sample["video"].shape) == (3, 33, 256, 448)
        assert int(sample["frame_start"]) == expected_start
        assert int(sample["frame_end"]) == expected_start + 96
        assert int(sample["video"][0, 0, 0, 0]) == expected_start
        assert int(sample["video"][0, -1, 0, 0]) == expected_start + 96
        assert float(sample["conditioning_fps"]) == 10.0
        assert sample["ai_caption"] == record["instruction"]
        torch.testing.assert_close(sample["trajectory_plan_times"], torch.tensor([0.8, 1.6, 2.4, 3.2]))
    assert seen_instructions[::2] == [record["instruction"]] * 2
