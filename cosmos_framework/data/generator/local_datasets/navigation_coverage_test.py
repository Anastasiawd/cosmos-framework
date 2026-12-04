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


@pytest.mark.parametrize(("samples_per_batch", "slots_per_epoch"), [(1, 16), (3, 24)])
def test_sharded_windows_and_resume_across_epochs(samples_per_batch, slots_per_epoch):
    samplers = [NavigationWindowSampler(13, rank, 4, 2, 2, 42, samples_per_batch) for rank in range(4)]
    rank_orders = [list(sampler) for sampler in samplers]
    combined = [index for slot in zip(*rank_orders, strict=True) for index in slot]
    assert len(combined) == 2 * slots_per_epoch
    for epoch in (combined[:slots_per_epoch], combined[slots_per_epoch:]):
        assert sorted(epoch[:13]) == list(range(13))
        assert epoch[13:] == epoch[: slots_per_epoch - 13]
    for sampler, order in zip(samplers, rank_orders, strict=True):
        for consumed in range(0, len(order) + 1, 2 * samples_per_batch):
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


@pytest.mark.parametrize(("samples_per_batch", "microbatches"), [(1, 4), (2, 2), (4, 2)])
def test_training_packer_resumes_in_order_and_rejects_drops(monkeypatch, samples_per_batch, microbatches):
    shapes = [(3, 9, 32, 64), (3, 9, 64, 32), (3, 5, 32, 96)]
    samples = [
        {"__key__": str(i), "video": torch.zeros(shape, dtype=torch.uint8), "text_token_ids": torch.tensor([i])}
        for i, shape in enumerate(shapes)
    ]
    monkeypatch.setattr(navigation_coverage, "SFTDataset", lambda **kwargs: None)
    monkeypatch.setattr(navigation_coverage, "IndexedNavigationWindows", lambda *args: samples)
    loader = NavigationCoverageLoader(
        "manifest",
        None,
        grad_accum_iter=2,
        num_epochs=1,
        seed=42,
        num_workers=0,
        max_samples_per_batch=samples_per_batch,
    )
    loader.validate_training_horizon(microbatches)
    with pytest.raises(ValueError, match="coverage requires"):
        loader.validate_training_horizon(microbatches - 1)
    batches = list(loader)
    assert len(batches) == microbatches
    assert all(len(batch["video"]) == samples_per_batch for batch in batches)
    for batch in batches:
        for key, (clip,), (tokens,) in zip(batch["__key__"], batch["video"], batch["text_token_ids"], strict=True):
            assert clip.shape == shapes[int(key)]
            assert tokens.tolist() == [int(key)]
    keys = [batch["__key__"] for batch in batches]
    flat_keys = [key for batch_keys in keys for key in batch_keys]
    assert sorted(flat_keys[:3]) == ["0", "1", "2"]
    assert all(key == flat_keys[i % 3] for i, key in enumerate(flat_keys))

    for consumed in (1, microbatches):
        loader.set_start_iteration(consumed)
        assert len(loader) == microbatches - consumed
        assert [batch["__key__"] for batch in loader] == keys[consumed:]

    loader.set_start_iteration(0)
    if samples_per_batch > 1:
        # Each window fits individually. The strict token limit rejects the complete group.
        loader.max_sequence_length = batches[0]["_num_tokens"]
        with pytest.raises(RuntimeError, match="consecutive windows"):
            next(iter(loader))
    loader.max_sequence_length = 1
    with pytest.raises(RuntimeError, match="packer"):
        next(iter(loader))
