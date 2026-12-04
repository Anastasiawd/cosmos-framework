# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Tests for SFT caption selection and the media fields attached to video crops."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from cosmos_framework.data.generator.local_datasets import sft_dataset
from cosmos_framework.data.generator.local_datasets.sft_dataset import _select_caption
from cosmos_framework.inference.structured_caption import CAPTION_JSON_KEY


def test_caption_json_dict_serialized_verbatim_no_trailing_period():
    cj = {"background_setting": "kitchen", "fps": 5}
    key, text, used_json = _select_caption({CAPTION_JSON_KEY: cj})
    assert key == CAPTION_JSON_KEY and used_json is True
    assert not text.endswith(".")  # MUST NOT append a stray '.' after '}'
    assert text.endswith("}")
    assert json.loads(text) == cj


def test_caption_json_priority_over_dense():
    cj = {"background_setting": "x"}
    key, text, used_json = _select_caption({CAPTION_JSON_KEY: cj, "caption": "dense backup"})
    assert key == CAPTION_JSON_KEY and used_json is True


def test_caption_json_as_preserialized_string():
    key, text, used_json = _select_caption({CAPTION_JSON_KEY: '{"a": 1}  '})
    assert key == CAPTION_JSON_KEY and used_json is True
    assert text == '{"a": 1}'  # stripped, no period


def test_dense_caption_gets_terminal_period():
    key, text, used_json = _select_caption({"caption": "a robot arm moves"})
    assert key == "caption" and used_json is False
    assert text == "a robot arm moves."


def test_dense_caption_period_not_doubled():
    _, text, _ = _select_caption({"caption": "ends with period."})
    assert text == "ends with period."


def test_rewrite_dense_key_priority_over_generic_caption():
    key, _, used_json = _select_caption({"qwen3_32b_rewrite-dense": "x", "caption": "y"})
    assert key == "qwen3_32b_rewrite-dense" and used_json is False


def test_weighted_caption_types_fallback():
    key, text, used_json = _select_caption({"qwen3_235b_dense": "some dense caption"})
    assert key == "qwen3_235b_dense" and used_json is False
    assert text.endswith(".")


def test_no_known_caption_key_returns_none():
    assert _select_caption({"start_frame": 0, "end_frame": 84}) is None


@pytest.fixture
def mock_sft_inputs(monkeypatch):
    monkeypatch.setattr(sft_dataset, "lazy_instantiate", lambda _: SimpleNamespace(tokenizer=None))
    monkeypatch.setattr(sft_dataset, "add_special_tokens", lambda tokenizer: (tokenizer, {}))
    monkeypatch.setattr(sft_dataset.SFTDataset, "_tokenize_caption", lambda self, caption: ([1], caption))
    monkeypatch.setattr(sft_dataset, "download_from_s3", lambda *args: b"video")


@pytest.mark.parametrize(
    ("source_fps", "source_frames", "stride", "prefix", "expected_frames"),
    [(10, 146, 1, 1, 25), (30, 74, 3, 2, 25), (30, 72, 3, 2, 21)],
)
def test_manifest_crop_uses_source_stride_and_matches_caption(
    monkeypatch, mock_sft_inputs, source_fps, source_frames, stride, prefix, expected_frames
):
    monkeypatch.setattr(sft_dataset, "get_video_metadata", lambda _: {"fps": source_fps, "total_frames": source_frames})
    monkeypatch.setattr(sft_dataset.random, "randint", lambda low, high: high)

    def decode(path, *, scale_hw, num_threads, source_hw):
        for frame_number in range(source_frames):
            yield np.full((*scale_hw, 3), frame_number, dtype=np.uint8)

    monkeypatch.setattr(sft_dataset, "ffmpeg_decode_video", decode)
    dataset = sft_dataset.SFTDataset(
        metadata=[],
        num_video_frames=25,
        resolution="256",
        s3_credentials={},
        temporal_interval_mode="manifest",
        frame_selection_mode="random",
        conditioning_fps=-1,
        conditioning_config={prefix: 1.0},
    )
    dataset.s3_client = None
    parent_caption = {"temporal_caption": "Go straight.", "duration": "14s", "fps": source_fps}
    window = {
        "start_frame": 0,
        "end_frame": source_frames - 1,
        "temporal_interval": stride,
        "caption_json": parent_caption,
    }
    sample = dataset.process_one_sample(
        {
            "uuid": "route",
            "vision_path": "route.mp4",
            "width": 480,
            "height": 272,
            "aspect_ratio": "16,9",
            "t2w_windows": [window],
        }
    )

    assert sample is not None
    start = source_frames - 1 - (expected_frames - 1) * stride
    assert sample["video"].shape == (3, expected_frames, 192, 320)
    assert sample["video"][0, :, 0, 0].tolist() == list(range(start, source_frames, stride))
    assert sample["conditioning_fps"] == 10
    assert sample["sequence_plan"].condition_frame_indexes_vision == list(range(prefix))
    assert json.loads(sample["ai_caption"]) == {
        "temporal_caption": "Go straight.",
        "duration": "2s",
        "fps": 10,
        "resolution": {"H": 192, "W": 320},
        "aspect_ratio": "16,9",
    }
    assert parent_caption["duration"] == "14s"


@pytest.mark.parametrize(("width", "height", "aspect"), [(480, 272, "16,9"), (640, 480, "4,3")])
def test_preserve_source_resolution_keeps_pixels_and_camera_geometry(
    monkeypatch, mock_sft_inputs, width, height, aspect
):
    metadata = {"width": width, "height": height, "fps": 10, "total_frames": 5}
    monkeypatch.setattr(sft_dataset, "get_video_metadata", lambda _: metadata)
    frames = np.random.default_rng(0).integers(0, 256, size=(5, height, width, 3), dtype=np.uint8)

    def decode(path, *, scale_hw, num_threads, source_hw):
        assert scale_hw is None
        assert source_hw == (height, width)
        yield from frames

    monkeypatch.setattr(sft_dataset, "ffmpeg_decode_video", decode)
    dataset = sft_dataset.SFTDataset(
        metadata=[],
        num_video_frames=5,
        resolution="256",
        s3_credentials={},
        temporal_interval_mode="manifest",
        preserve_source_resolution=True,
    )
    dataset.s3_client = None
    window = {"start_frame": 0, "end_frame": 4, "temporal_interval": 1, "caption_json": {"temporal_caption": "Turn."}}
    # Source geometry must survive even when the cached manifest geometry is stale.
    sample = dataset.process_one_sample(
        {
            "vision_path": "clip.mp4",
            "uuid": "clip",
            "width": 256,
            "height": 256,
            "aspect_ratio": "1,1",
            "t2w_windows": [window],
        }
    )
    assert sample is not None
    np.testing.assert_array_equal(sample["video"].permute(1, 2, 3, 0).numpy(), frames)
    assert sample["image_size"].tolist() == [height, width, height, width]
    assert sample["padding_mask"].shape == (1, height, width)
    caption = json.loads(sample["ai_caption"])
    assert caption["resolution"] == {"H": height, "W": width}
    assert caption["aspect_ratio"] == aspect
