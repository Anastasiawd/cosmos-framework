# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Loss and trajectory helpers for hierarchical VLN slow-system training."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_per_sample_ranking_inputs(
    positive_loss: torch.Tensor,
    negative_loss: torch.Tensor,
) -> None:
    """Require one already-reduced scalar for every sample in both branches."""

    if positive_loss.ndim != 1 or negative_loss.ndim != 1:
        raise ValueError(
            "Ranking inputs must be one scalar per sample; "
            f"got {tuple(positive_loss.shape)} and {tuple(negative_loss.shape)}."
        )
    if positive_loss.shape != negative_loss.shape:
        raise ValueError(
            "Positive and negative per-sample losses must have the same shape; "
            f"got {tuple(positive_loss.shape)} and {tuple(negative_loss.shape)}."
        )


def per_sample_cfm_ranking_loss(
    positive_loss: torch.Tensor,
    negative_loss: torch.Tensor,
    margin: float = 0.05,
) -> torch.Tensor:
    """Rank matched prompts ahead of shuffled prompts, sample by sample.

    Both inputs must already be reduced over each sample's channel, temporal,
    and spatial dimensions.  The batch reduction deliberately happens only
    after the hinge, implementing ``mean_i max(0, m + ell_i+ - ell_i-)``.
    """

    _validate_per_sample_ranking_inputs(positive_loss, negative_loss)
    return F.relu(float(margin) + positive_loss - negative_loss).mean()


def per_sample_cfm_ranking_accuracy(
    positive_loss: torch.Tensor,
    negative_loss: torch.Tensor,
    margin: float = 0.05,
) -> torch.Tensor:
    """Fraction of samples whose shuffled-prompt loss clears the margin."""

    _validate_per_sample_ranking_inputs(positive_loss, negative_loss)
    return (positive_loss + float(margin) <= negative_loss).float().mean()


def smooth_l1_trajectory_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Average trajectory regression dimensions per sample, then the batch."""

    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            "Trajectory prediction and target must both be [B,K,D] with equal shape; "
            f"got {tuple(prediction.shape)} and {tuple(target.shape)}."
        )
    return F.smooth_l1_loss(prediction, target, reduction="none").mean(dim=(1, 2)).mean()


def normalize_trajectory(
    trajectory: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Normalize the final trajectory dimension with validated statistics."""

    if trajectory.shape[-1] != mean.numel() or mean.shape != std.shape:
        raise ValueError(
            f"Trajectory/stat dimensions do not match: trajectory={trajectory.shape[-1]}, "
            f"mean={tuple(mean.shape)}, std={tuple(std.shape)}."
        )
    if torch.any(std <= 0):
        raise ValueError("Every trajectory standard deviation must be positive.")
    return (trajectory - mean) / std


def denormalize_trajectory(
    trajectory: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Invert :func:`normalize_trajectory`."""

    return trajectory * std + mean
