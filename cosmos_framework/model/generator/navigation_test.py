# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from cosmos_framework.configs.base.defaults.model_config import NavigationConditioningConfig
from cosmos_framework.data.generator.sequence_packing import PackedSequence
from cosmos_framework.model.generator.algorithm.loss.flow_matching import compute_flow_matching_loss
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetwork
from cosmos_framework.model.generator.navigation import (
    denormalize_trajectory,
    normalize_trajectory,
    per_sample_cfm_ranking_accuracy,
    per_sample_cfm_ranking_loss,
    smooth_l1_trajectory_loss,
)
from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel, _config_to_dict
from cosmos_framework.model.generator.reasoner.nemotron_3_dense_vl import reasoner_multimodal_utils


def _navigation_network_stub(num_trajectory_tokens: int = 4) -> Cosmos3VFMNetwork:
    network = Cosmos3VFMNetwork.__new__(Cosmos3VFMNetwork)
    torch.nn.Module.__init__(network)
    network.num_trajectory_tokens = num_trajectory_tokens
    return network


def test_navigation_batch_tensors_concatenate_packed_samples() -> None:
    batch = {
        "navigation_pixel_values_videos": [torch.zeros(1, 6, 3), torch.ones(1, 6, 3)],
        "trajectory": [torch.zeros(1, 4, 4), torch.ones(1, 4, 4)],
    }
    pixels = OmniMoTModel._get_navigation_batch_tensor(batch, "navigation_pixel_values_videos")
    trajectory = OmniMoTModel._get_navigation_batch_tensor(batch, "trajectory")
    assert pixels.shape == (2, 6, 3)
    assert trajectory.shape == (2, 4, 4)
    torch.testing.assert_close(pixels[1], torch.ones(6, 3))


def test_navigation_text_batch_recovers_per_sample_query_offsets() -> None:
    network = _navigation_network_stub()
    packed = PackedSequence(
        text_ids=torch.arange(22),
        text_indexes=torch.arange(22),
        sample_lens=[110, 112],
        split_lens=[10, 100, 12, 100],
        attn_modes=["causal", "full", "causal", "full"],
    )
    input_ids, attention_mask, query_offsets = network._navigation_text_batch(packed)
    assert input_ids.shape == (2, 12)
    torch.testing.assert_close(attention_mask.sum(dim=1), torch.tensor([10, 12]))
    torch.testing.assert_close(query_offsets, torch.tensor([[4, 5, 6, 7], [6, 7, 8, 9]]))
    torch.testing.assert_close(input_ids[0, :10], torch.arange(10))
    torch.testing.assert_close(input_ids[1], torch.arange(10, 22))


def test_navigation_reasoner_supports_padded_multi_sample_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    hidden_size = 8

    class _Reasoner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(128, hidden_size)

        def reasoner_forward(self, *, inputs_embeds, **_kwargs):
            return inputs_embeds

    class _LanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _Reasoner()
            self.visual = torch.nn.Identity()

        def _ensure_vision_tower(self) -> None:
            return None

    def _prepare(causal_lm, input_ids, attention_mask, **_kwargs):
        embeds = causal_lm.model.embed_tokens(input_ids)
        batch_size, prompt_length = input_ids.shape
        positions = torch.arange(prompt_length).view(1, 1, -1).expand(3, batch_size, -1)
        return embeds, torch.zeros_like(input_ids, dtype=torch.bool), [], positions, torch.zeros(batch_size, 1)

    monkeypatch.setattr(reasoner_multimodal_utils, "prepare_multimodal_reasoner_inputs", _prepare)

    network = _navigation_network_stub()
    network.navigation_enabled = True
    network.hidden_size = hidden_size
    network.trajectory_dim = 4
    network.trajectory_num_time_frequencies = 1
    network.trajectory_plan_times = [0.8, 1.6, 2.4, 3.2]
    network.trajectory_query_tokens = torch.nn.Parameter(torch.randn(4, hidden_size))
    network.trajectory_time_projection = torch.nn.Linear(2, hidden_size)
    network.trajectory_norm = torch.nn.Identity()
    network.trajectory_head = torch.nn.Linear(hidden_size, 4)
    network.language_model = _LanguageModel()
    network.config = SimpleNamespace(navigation_config={"trajectory_mean": [0.0] * 4, "trajectory_std": [1.0] * 4})

    input_ids = torch.arange(20).reshape(2, 10)
    attention_mask = torch.tensor([[1] * 10, [1] * 8 + [0] * 2])
    query_offsets = torch.tensor([[4, 5, 6, 7], [2, 3, 4, 5]])
    output = network._encode_navigation_context(
        input_ids=input_ids,
        pixel_values_videos=torch.zeros(12, 3),
        video_grid_thw=torch.tensor([[1, 2, 3], [1, 2, 3]]),
        query_offsets=query_offsets,
        attention_mask=attention_mask,
        plan_times=torch.tensor([[0.8, 1.6, 2.4, 3.2], [0.8, 1.6, 2.4, 3.2]]),
    )
    assert output["reasoner_hidden_states"].shape == (2, 10, hidden_size)
    assert output["trajectory_embeddings"].shape == (2, 4, hidden_size)
    assert output["trajectory_normalized"].shape == (2, 4, 4)
    assert output["context_embeddings"].shape == (2, 6, hidden_size)
    torch.testing.assert_close(output["context_attention_mask"].sum(dim=1), torch.tensor([6, 4]))
    output["trajectory_normalized"].sum().backward()
    assert network.trajectory_query_tokens.grad is not None


def test_ranking_hinge_is_reduced_per_sample_before_batch() -> None:
    positive = torch.tensor([0.10, 0.40], requires_grad=True)
    negative = torch.tensor([0.30, 0.42], requires_grad=True)
    loss = per_sample_cfm_ranking_loss(positive, negative, margin=0.05)
    assert loss.item() == pytest.approx(0.015, abs=1e-7)
    loss.backward()
    torch.testing.assert_close(positive.grad, torch.tensor([0.0, 0.5]))
    torch.testing.assert_close(negative.grad, torch.tensor([-0.0, -0.5]))
    assert per_sample_cfm_ranking_accuracy(positive, negative, margin=0.05).item() == 0.5


def test_ranking_rejects_preaveraged_batch_scalars() -> None:
    with pytest.raises(ValueError, match="one scalar per sample"):
        per_sample_cfm_ranking_loss(torch.tensor(0.1), torch.tensor(0.2))
    with pytest.raises(ValueError, match="one scalar per sample"):
        per_sample_cfm_ranking_accuracy(torch.tensor(0.1), torch.tensor(0.2))


def test_trajectory_normalization_round_trip_and_loss() -> None:
    target = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4)
    mean = torch.tensor([1.0, 2.0, 3.0, 4.0])
    std = torch.tensor([2.0, 3.0, 4.0, 5.0])
    normalized = normalize_trajectory(target, mean, std)
    torch.testing.assert_close(denormalize_trajectory(normalized, mean, std), target)
    assert smooth_l1_trajectory_loss(normalized, normalized).item() == 0.0


def test_clean_current_latent_is_excluded_from_cfm() -> None:
    class _UniformRF:
        @staticmethod
        def train_time_weight(timesteps, _tensor_kwargs):
            return torch.ones_like(timesteps)

    prediction = torch.zeros(1, 1, 9, 1, 1)
    target = torch.ones_like(prediction)
    target[:, :, 0] = 1000.0  # must have no effect because latent 0 is clean
    condition_mask = torch.zeros(9, 1, 1)
    condition_mask[0] = 1
    scalar, per_sample = compute_flow_matching_loss(
        pred=[prediction],
        target=[target],
        condition_mask=[condition_mask],
        timesteps=torch.ones(1, 1),
        has_valid_tokens=True,
        rectified_flow=_UniformRF(),
        tensor_kwargs_fp32={"device": "cpu", "dtype": torch.float32},
        normalize_by_active=True,
    )
    torch.testing.assert_close(per_sample, torch.ones(1))
    torch.testing.assert_close(scalar, torch.tensor(1.0))


def test_config_to_dict_accepts_omegaconf_attrs_and_plain_dict() -> None:
    nav = NavigationConditioningConfig(enabled=True, plan_times=[0.25, 0.5, 0.75, 1.0])
    expected = {
        "enabled": True,
        "num_trajectory_tokens": 4,
        "trajectory_dim": 4,
        "plan_times": [0.25, 0.5, 0.75, 1.0],
        "time_fourier_frequencies": 8,
        "trajectory_loss_weight": 5.0,
        "ranking_loss_weight": 1.0,
        "ranking_margin": 0.05,
        "trajectory_mean": [0.0, 0.0, 0.0, 0.0],
        "trajectory_std": [1.0, 1.0, 1.0, 1.0],
    }
    assert _config_to_dict(nav) == expected
    assert _config_to_dict(OmegaConf.create(expected)) == expected
    assert _config_to_dict(dict(expected)) == expected


def test_config_to_dict_rejects_unsupported_inputs() -> None:
    with pytest.raises(TypeError, match="Unsupported config type"):
        _config_to_dict("navigation")
    with pytest.raises(TypeError, match="Unsupported config type"):
        _config_to_dict(OmegaConf.create([1, 2, 3]))


def test_navigation_inference_preserves_pretokenized_query_slots() -> None:
    model = OmniMoTModel.__new__(OmniMoTModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(navigation=SimpleNamespace(enabled=True))
    tokens = torch.tensor([[11, 12, 99, 99, 99, 99]])
    conditional, unconditional = model._get_inference_text_tokens({"text_token_ids": tokens}, False)
    assert conditional == [[11, 12, 99, 99, 99, 99]]
    assert unconditional == conditional
    with pytest.raises(ValueError, match="guidance=1"):
        model._get_inference_text_tokens({"text_token_ids": tokens}, True)
