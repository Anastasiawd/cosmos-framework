# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import json
import struct
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.data.generator.local_datasets import navigation_coverage
from cosmos_framework.data.generator.local_datasets.navigation_coverage import (
    IndexedNavigationWindows,
    NavigationCoverageLoader,
    NavigationWindowSampler,
)


def test_sharded_windows_and_resume_across_epochs():
    samplers = [NavigationWindowSampler(13, rank, 4, 2, 2, 42) for rank in range(4)]
    rank_orders = [list(sampler) for sampler in samplers]
    combined = [index for slot in zip(*rank_orders, strict=True) for index in slot]
    for epoch in (combined[:16], combined[16:]):
        assert sorted(epoch[:13]) == list(range(13))
        assert epoch[13:] == epoch[:3]
    for sampler, order in zip(samplers, rank_orders, strict=True):
        for consumed in (0, 2, 4, 6, 8):
            sampler.start = consumed
            assert list(sampler) == order[consumed:]


def test_truncated_decode_fails_with_window_id(tmp_path):
    row = dict(
        uuid="r2r/episode/w0001", width=640, height=480, nb_frames=84,
        t2w_windows=[dict(start_frame=9, end_frame=81, temporal_interval=3)],
    )
    manifest = tmp_path / "video_dataset_file.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    manifest.with_suffix(".idx").write_bytes(struct.pack("<QQ", 0, manifest.stat().st_size))
    (tmp_path / "coverage.json").write_text('{"total_windows": 1}')
    decoded = dict(
        frame_start=9, frame_end=81, num_multiplier=3, num_frames=25, n_orig_video_frames=84, conditioning_fps=10
    )
    dataset = IndexedNavigationWindows(manifest, SimpleNamespace(process_one_sample=lambda row: decoded))
    assert dataset[0] == decoded
    decoded["num_frames"] = 21
    with pytest.raises(ValueError, match=row["uuid"]):
        dataset[0]


def test_training_packer_resumes_in_order_and_rejects_drops(monkeypatch):
    samples = [
        {"__key__": str(i), "video": torch.zeros(3, 9, 32, 32, dtype=torch.uint8), "text_token_ids": torch.tensor([1])}
        for i in range(3)
    ]
    monkeypatch.setattr(navigation_coverage, "SFTDataset", lambda **kwargs: None)
    monkeypatch.setattr(navigation_coverage, "IndexedNavigationWindows", lambda *args: samples)
    loader = NavigationCoverageLoader("manifest", None, grad_accum_iter=2, num_epochs=1, seed=42, num_workers=0)
    loader.validate_training_horizon(4)
    with pytest.raises(ValueError, match="coverage requires"):
        loader.validate_training_horizon(2)
    batches = list(loader)
    keys = [batch["__key__"][0] for batch in batches]
    assert sorted(keys[:3]) == ["0", "1", "2"] and keys[3] == keys[0]
    assert all(batch["video"][0][0].shape == (3, 9, 32, 32) for batch in batches)
    loader.set_start_iteration(2)
    assert [batch["__key__"][0] for batch in loader] == keys[2:]
    loader.max_sequence_length = 1
    with pytest.raises(RuntimeError, match="packer"):
        next(iter(loader))
