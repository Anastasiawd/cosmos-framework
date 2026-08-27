# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace

import torch

from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import get_rope_index


def test_get_rope_index_ignores_unpaired_trailing_vision_start() -> None:
    model = SimpleNamespace(
        config=SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=19,
            video_token_id=18,
            vision_start_token_id=20,
        )
    )
    # One valid video span (four merged placeholders) followed by the
    # generator packer's standalone beginning-of-vision boundary.
    packed_ids = torch.tensor([[10, 20, 18, 18, 18, 18, 21, 11, 20]])
    text_tail_ids = packed_ids.clone()
    text_tail_ids[0, -1] = 11

    packed_positions, packed_delta = get_rope_index(
        model,
        input_ids=packed_ids,
        video_grid_thw=torch.tensor([[1, 4, 4]]),
    )
    expected_positions, expected_delta = get_rope_index(
        model,
        input_ids=text_tail_ids,
        video_grid_thw=torch.tensor([[1, 4, 4]]),
    )

    torch.testing.assert_close(packed_positions, expected_positions)
    torch.testing.assert_close(packed_delta, expected_delta)
