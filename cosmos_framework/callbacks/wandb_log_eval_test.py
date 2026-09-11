# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import pytest
import torch

from cosmos_framework.callbacks import wandb_log_eval

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


@pytest.fixture
def callback():
    # Exercise the real step hook without allocating CUDA state in __init__.
    result = object.__new__(wandb_log_eval.WandbCallback)
    result.final_loss_log = wandb_log_eval._LossRecord()
    result.final_loss_log_per_dataset = {}
    result.unstable_count = torch.zeros(1)
    result.url_key_list = []
    result.wandb_extra_tag = ""
    result.save_s3 = False
    return result


@pytest.mark.parametrize("batch_size", [1, 8, 16])
def test_packed_batch_records_one_loss_and_all_samples(callback, batch_size):
    batch = {
        "dataset_name": ["navigation"] * batch_size,
        "__url__": ["rgb"] * batch_size,
        "__key__": [f"window_{index}" for index in range(batch_size)],
    }
    loss = torch.tensor(2.5, requires_grad=True)
    callback.on_validation_step_end(None, batch, {}, loss)

    assert callback.final_loss_log.loss.item() == 2.5
    assert not callback.final_loss_log.loss.requires_grad
    assert callback.final_loss_log.iter_count == 1
    assert callback.final_loss_log_per_dataset["navigation"].iter_count == 1
    assert callback.url_key_list == [f"rgb, window_{index}" for index in range(batch_size)]


@pytest.mark.parametrize(
    "batch, dataset_name, expected_keys",
    [
        ({}, "default", [", "]),
        ({"dataset_name": "navigation", "__url__": "rgb", "__key__": "one"}, "navigation", ["rgb, one"]),
        ({"dataset_name": ["navigation"] * 8}, "navigation", [", "] * 8),
        ({"dataset_name": ["navigation"] * 2, "__key__": ["one", "two"]}, "navigation", [", one", ", two"]),
        ({"dataset_name": "navigation", "__key__": ["one", "two"]}, "navigation", [", one", ", two"]),
    ],
)
def test_scalar_and_missing_metadata(callback, batch, dataset_name, expected_keys):
    callback.on_validation_step_end(None, batch, {}, torch.tensor(1.0))
    assert list(callback.final_loss_log_per_dataset) == [dataset_name]
    assert callback.url_key_list == expected_keys


@pytest.mark.parametrize("names", [[], ["navigation", "other"]])
def test_rejects_empty_or_mixed_dataset_names(callback, names):
    with pytest.raises(ValueError, match="exactly one distinct dataset_name"):
        callback.on_validation_step_end(None, {"dataset_name": names}, {}, torch.tensor(1.0))
    assert callback.final_loss_log.iter_count == 0
    assert callback.url_key_list == []


@pytest.mark.parametrize("field", ["__url__", "__key__"])
def test_rejects_metadata_length_mismatch(callback, field):
    with pytest.raises(ValueError, match="match the batch size"):
        callback.on_validation_step_end(
            None, {"dataset_name": ["navigation"] * 8, field: ["one"]}, {}, torch.tensor(1.0)
        )
    assert callback.final_loss_log.iter_count == 0


def test_validation_end_logs_all_rank_samples_and_resets_state(callback, monkeypatch):
    batch = {"dataset_name": ["navigation"] * 16, "__key__": [f"window_{i}" for i in range(16)]}
    callback.on_validation_step_end(None, batch, {}, torch.tensor(3.0))
    logged = []
    monkeypatch.setattr(wandb_log_eval._LossRecord, "get_stat", lambda self: 3.0)
    monkeypatch.setattr(wandb_log_eval.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(wandb_log_eval.dist, "get_world_size", lambda: 8)

    def gather_samples(output, local_keys):
        for rank in range(8):
            output[rank] = [f"rank_{rank}/{key}" for key in local_keys]

    monkeypatch.setattr(wandb_log_eval.dist, "all_gather_object", gather_samples)
    monkeypatch.setattr(wandb_log_eval.distributed, "is_rank0", lambda: True)
    monkeypatch.setattr(wandb_log_eval.wandb, "run", object())
    monkeypatch.setattr(wandb_log_eval.wandb, "log", lambda info, step: logged.append((info, step)))

    callback.on_validation_end(None, iteration=6)

    info, step = logged[0]
    assert step == 6
    assert info["val/loss"] == 3.0
    assert info["val/total_url_key"] == 128
    assert info["val/num_unique_url_key"] == 128
    assert callback.url_key_list == []
    assert callback.unstable_count.item() == 0
