# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from cosmos_framework.data.generator.action.utils.action_processing import make_camera_global_asinh_normalizer
from cosmos_framework.data.generator.action.utils.domain_utils import get_domain_id
from cosmos_framework.data.generator.action.utils.pose_utils import pose_abs_to_rel
from cosmos_framework.data.generator.local_datasets.navigation_coverage import IndexedNavigationTrajectoryWindows
from data_preparation.prepare_navigation_trajectories import forecast_spans, prepare


@pytest.mark.parametrize("history,future", [(1, 20), (5, 24)])
def test_joint_windows_align_camera_axes_clip_offsets_stride_and_future_masks(tmp_path, history, future):
    source = tmp_path / "rgb/train"
    raw = tmp_path / "raw"
    output = tmp_path / "paired"
    source.mkdir(parents=True)
    poses = np.tile(np.eye(4), (100, 1, 1))
    theta = np.linspace(0.1, 1.1, len(poses))
    poses[:, 0, 0] = poses[:, 2, 2] = np.cos(theta)
    poses[:, 0, 2] = np.sin(theta)
    poses[:, 2, 0] = -np.sin(theta)
    poses[:, 2, 3] = np.arange(len(poses)) * 0.1

    rows = []
    expected = []
    for name, stride in [("r2r", 3), ("InternData", 1)]:
        scene = raw / ("vln_ce/r2r/scene" if name == "r2r" else "InternData/domain/scene")
        folder = scene / "data/chunk-000"
        folder.mkdir(parents=True)
        if name == "r2r":
            columns = {"frame_index": list(range(100)), "pose.125cm_0deg": poses.tolist()}
        else:
            gl = poses * [1, -1, -1, 1]
            columns = {
                "index": list(range(100)),
                "action": gl.reshape(100, 16).tolist(),
                "observation.camera_extrinsic": np.tile(np.eye(4).flatten(), (100, 1)).tolist(),
            }
        pq.write_table(pa.table(columns), folder / "episode_000002.parquet")
        start = 3 if history == 1 else 0
        end = start + (history + future - 1) * stride
        n = 80 if history == 1 else end + 1
        rows.append(
            dict(
                uuid=name,
                width=640,
                height=480,
                nb_frames=n,
                framerate=10 * stride,
                vision_path="rgb.mp4",
                t2w_windows=[
                    dict(
                        start_frame=start,
                        end_frame=end,
                        temporal_interval=stride,
                        caption_json={"context": "route", "temporal_caption": "turn"},
                    )
                ],
                source=dict(
                    dataset=name,
                    scene="scene",
                    domain="domain",
                    camera="observation.images.rgb.125cm_0deg",
                    local_episode=2,
                    split="train",
                    start_frame=7,
                    end_frame=7 + n - 1,
                ),
            )
        )
        anchor = 7 + start + (history - 1) * stride
        expected.append(pose_abs_to_rel(poses[anchor : 7 + end + 1 : stride], "rot6d", "backward_anchored"))
    missing = {**rows[0], "uuid": "r2r/missing", "source": {**rows[0]["source"], "local_episode": 3}}
    manifest = source / "video_dataset_file.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in [rows[0], missing, rows[1]]))
    (source / "coverage.json").write_text('{"total_windows":3}')
    if history == 1:
        report = prepare(source.parent, raw, output)
    else:
        (source / "rgb.mp4").touch()
        meta = raw / "InternData/domain/scene/meta"
        meta.mkdir()
        tasks = [
            {"sub_indexes": [7, 11], "sub_instruction": "Walk forward"},
            {"sub_indexes": [12, 35], "sub_instruction": "Turn left"},
        ]
        (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 2, "tasks": tasks}) + "\n")
        report = prepare(None, raw, output, recording_manifest=manifest)
        assert report["future_frames"] == 24
        entries = [json.loads(line) for line in (output / "train" / manifest.name).read_text().splitlines()]
        assert entries[1]["t2w_windows"][0]["caption"] == "Turn left"
    assert report["history_frames"] == history
    assert report["total_windows"] == 2 and report["trajectory_rows"] == 2 * future
    assert report["excluded"] == {"r2r": {"missing_pose_file": 1}}

    def decoded(row):
        (w,) = row["t2w_windows"]
        return dict(
            frame_start=w["start_frame"],
            frame_end=w["end_frame"],
            num_multiplier=w["temporal_interval"],
            num_frames=history + future,
            n_orig_video_frames=row["nb_frames"],
            conditioning_fps=10,
        )

    dataset = IndexedNavigationTrajectoryWindows(
        output / "train/video_dataset_file.jsonl", SimpleNamespace(process_one_sample=decoded), 64, history
    )
    for index, target in enumerate(expected):
        sample = dataset[index]
        plan = sample["sequence_plan"]
        assert plan.has_action and plan.has_vision
        assert plan.condition_frame_indexes_vision == ([0, 1] if history == 5 else [0])
        assert plan.condition_frame_indexes_action == [] and plan.action_start_frame_offset == history
        assert sample["domain_id"].item() == get_domain_id("camera_pose")
        assert sample["raw_action_dim"].item() == 9
        torch.testing.assert_close(sample["action_raw"], torch.from_numpy(target))
        normalizer = make_camera_global_asinh_normalizer(pose_convention="backward_anchored")
        torch.testing.assert_close(sample["action"][:, :9], normalizer.normalize_action(torch.from_numpy(target)))
        torch.testing.assert_close(normalizer.denormalize_action(sample["action"][:, :9]), sample["action_raw"])
        assert sample["action"].shape == (future, 64) and not sample["action"][:, 9:].any()
    with pytest.raises(ValueError, match="incompatible trajectory bundle"):
        IndexedNavigationTrajectoryWindows(dataset.manifest, dataset.decoder, 64, 1 if history == 5 else 5)


def test_forecast_windows_exclude_short_clips_and_cover_the_tail_at_native_stride():
    assert list(forecast_spans(28, 1)) == []
    assert list(forecast_spans(29, 3)) == [(0, 84)]
    assert list(forecast_spans(53, 1)) == [(0, 28), (24, 52)]
    assert list(forecast_spans(54, 1)) == [(0, 28), (24, 52), (25, 53)]
