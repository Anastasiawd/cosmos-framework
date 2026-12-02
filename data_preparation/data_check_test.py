import errno
import json
import os
import struct
import sys

import pytest

from data_preparation.data_check import coverage_windows, main, window_instruction, write_coverage_bundle


@pytest.mark.parametrize("stride", [1, 3])
def test_every_sampled_frame_including_tail(stride):
    for n in range(9, 165):
        windows = list(coverage_windows(n, stride))
        indices = set()
        for start, end in windows:
            frames = range(start, end + 1, stride)
            assert len(frames) <= 25 and len(frames) % 4 == 1
            indices.update(frames)
        assert indices == set(range(0, n * stride, stride))
        assert len(windows) == len(set(windows))


def test_partial_and_missing_original_instructions():
    steps = [(3, 5, "Turn."), (8, 9, "Walk.")]
    assert window_instruction(steps, "Go to the door.", 3, 9)[::2] == ("Turn. Walk.", "partial_sub_instruction")
    assert window_instruction(steps, "Go to the door.", 10, 30)[::2] == ("Go to the door.", "route_goal_only")


@pytest.fixture
def annotated_source(tmp_path):
    meta = tmp_path / "InternData" / "domain" / "scene" / "meta"
    meta.mkdir(parents=True)
    tasks = [
        {"sub_indexes": [0, 77], "sub_instruction": "Walk.", "revised_sub_instruction": "Rewrite."},
        {"sub_indexes": [78, 98], "sub_instruction": "Turn."},
        {"sub_indexes": [99, 145], "sub_instruction": "Stop."},
        {"sum_instruction": "Finish the route."},
    ]
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "tasks": tasks}) + "\n")
    source = tmp_path / "source.jsonl"
    rows = []
    for name, fps, length, offset in [("InternData", 10, 31, 75), ("r2r", 30, 65, 0), ("rxr", 30, 73, 0)]:
        goal = {"temporal_caption": "Finish the route.", "context": "First-person navigation."}
        rows.append({
            "uuid": f"{name}/a", "nb_frames": length, "framerate": fps, "vision_path": "video.mp4",
            "source": dict(domain="domain", scene="scene", local_episode=0, split="train",
                           start_frame=offset, end_frame=offset + length - 1),
            "t2w_windows": [dict(start_frame=0, end_frame=length - 1, caption_json=goal)],
        })
    rows.extend([{**rows[1], "uuid": "r2r/held-out", "source": {"split": "val_seen"}}, {"uuid": "OmniNavBench/a"}])
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source


def test_indexed_bundle_uses_episode_offsets_and_original_wording(tmp_path, annotated_source):
    report = write_coverage_bundle(annotated_source, tmp_path / "coverage", False, (tmp_path / "InternData",))
    stats = json.loads(report.read_text())
    assert stats["timeline_frames"] == {"InternData": 31, "r2r": 22, "rxr": 25}
    assert stats["windows"] == {"InternData": 2, "r2r": 2, "rxr": 1}
    assert stats["interndata_captions"] == {"sub_instruction": 2}
    data = (report.parent / "video_dataset_file.jsonl").read_bytes()
    offsets = [i for (i,) in struct.iter_unpack("<Q", (report.parent / "video_dataset_file.idx").read_bytes())]
    assert offsets[0] == 0 and offsets[-1] == len(data)
    records = [json.loads(data[a:b]) for a, b in zip(offsets, offsets[1:])]
    windows = [row["t2w_windows"][0] for row in records]
    assert [w["caption_json"]["temporal_caption"] for w in windows[:2]] == ["Walk. Turn. Stop.", "Turn. Stop."]
    assert [(w["start_frame"], w["end_frame"]) for w in windows[2:]] == [(0, 60), (3, 63), (0, 72)]


def test_full_disk_error_survives_staging_cleanup_and_allows_retry(tmp_path, annotated_source, monkeypatch, capsys):
    directory = tmp_path / "coverage"
    annotation_root = tmp_path / "InternData"
    rmdir = os.rmdir
    busy_directories = []

    def full_disk(_fd):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def delayed_rmdir(path, *args, **kwargs):
        if os.path.basename(path) == "train":
            busy_directories.append(path)
            raise OSError(errno.ENOTEMPTY, os.strerror(errno.ENOTEMPTY), path)
        return rmdir(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", full_disk)
        patch.setattr(os, "rmdir", delayed_rmdir)
        patch.setattr(
            sys,
            "argv",
            [
                "data_check.py",
                "--full-coverage",
                "--source-manifest", str(annotated_source),
                "--interndata-root", str(annotation_root),
                "--output-dir", str(directory),
            ],
        )
        with pytest.raises(SystemExit) as exit_info:
            main()
    assert exit_info.value.code == 1
    message = capsys.readouterr().err
    assert os.strerror(errno.ENOSPC) in message and str(directory) in message
    assert busy_directories and not (directory / "train").exists()

    report = write_coverage_bundle(annotated_source, directory, False, (annotation_root,))
    assert json.loads(report.read_text())["total_windows"] == 5
