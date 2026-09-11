#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Four-H200 launcher for the Cosmos3-Edge hierarchical-VLN slow system.
# Prepare the compact manifest once before launching:
#   uv run python tools/build_internnav_manifest.py "$DATASET_PATH"
#
# Validation stages (in order): overfit -> smoke -> resume -> train.
#   VLN_STAGE=overfit bash examples/launch_sft_vision_edge_vln.sh
# Learning rates are configured exclusively in the paired TOML recipe.

TOML_FILE="examples/toml/sft_config/vision_sft_edge_vln.toml"
: "${DATASET_PATH:=$HOME/dataset/InternData}"
: "${BASE_CHECKPOINT_PATH:=examples/checkpoints/Cosmos3-Edge}"
: "${NPROC_PER_NODE:=4}"

MANIFEST_PATH="${VLN_MANIFEST_PATH:-$DATASET_PATH/internnav_episodes.sum_only_full_coverage.parquet}"
STATS_PATH="${VLN_STATS_PATH:-${MANIFEST_PATH%.parquet}.stats.json}"
EXTRA_DATASET_CHECK='[[ -f "$MANIFEST_PATH" ]] || { echo "ERROR: missing $MANIFEST_PATH; run: uv run python tools/build_internnav_manifest.py $DATASET_PATH" >&2; exit 1; }; [[ -f "$STATS_PATH" ]] || { echo "ERROR: missing $STATS_PATH" >&2; exit 1; }'

[[ ${TAIL_OVERRIDES+x} ]] || TAIL_OVERRIDES=()
TAIL_OVERRIDES+=(
    "dataloader_train.dataloader.datasets.navigation.dataset.manifest_path=${MANIFEST_PATH}"
    "dataloader_val.dataloader.datasets.navigation.dataset.manifest_path=${MANIFEST_PATH}"
)
if [[ -f "$STATS_PATH" ]]; then
    mapfile -t NAV_STATS_OVERRIDES < <(
        python - "$STATS_PATH" <<'PY'
import json
import sys

with open(sys.argv[1]) as handle:
    stats = json.load(handle)
for key in ("trajectory_mean", "trajectory_std"):
    values = ",".join(f"{float(value):.12g}" for value in stats[key])
    print(f"model.config.navigation.{key}=[{values}]")
PY
    )
    TAIL_OVERRIDES+=("${NAV_STATS_OVERRIDES[@]}")
fi

VLN_STAGE="${VLN_STAGE:-train}"
case "$VLN_STAGE" in
    overfit)
        STAGE_JOB_NAME="vision_sft_edge_vln_overfit"
        STAGE_WANDB_MODE="offline"
        TAIL_OVERRIDES+=(
            "dataloader_train.dataloader.datasets.navigation.dataset.overfit_num_windows=32"
            "trainer.max_iter=500"
            "trainer.run_validation=false"
            "trainer.callbacks.every_n_sample_reg.every_n=501"
            "trainer.callbacks.every_n_sample_ema.every_n=501"
            "checkpoint.save_iter=500"
            "scheduler.cycle_lengths=[500]"
            "scheduler.warm_up_steps=[20]"
        )
        ;;
    smoke)
        STAGE_JOB_NAME="vision_sft_edge_vln_smoke"
        STAGE_WANDB_MODE="offline"
        TAIL_OVERRIDES+=(
            "trainer.max_iter=2"
            "trainer.run_validation=false"
            "trainer.callbacks.every_n_sample_reg.every_n=3"
            "trainer.callbacks.every_n_sample_ema.every_n=3"
            "checkpoint.save_iter=1"
        )
        ;;
    resume)
        # Same default job name as smoke: the checkpointer must discover iter_2
        # and strictly restore model (including trajectory + EMA), optimizer,
        # scheduler, and RNG/trainer state before steps 3 and 4. Dataloader
        # state is restored only when the configured iterable exposes it.
        STAGE_JOB_NAME="vision_sft_edge_vln_smoke"
        STAGE_WANDB_MODE="offline"
        TAIL_OVERRIDES+=(
            "trainer.max_iter=4"
            "trainer.run_validation=false"
            "trainer.callbacks.every_n_sample_reg.every_n=5"
            "trainer.callbacks.every_n_sample_ema.every_n=5"
            "checkpoint.save_iter=1"
        )
        ;;
    train)
        STAGE_JOB_NAME="vision_sft_edge_vln"
        STAGE_WANDB_MODE="disabled"
        ;;
    *)
        echo "ERROR: VLN_STAGE must be one of: overfit, smoke, resume, train (got '$VLN_STAGE')." >&2
        exit 2
        ;;
esac

TAIL_OVERRIDES+=("job.name=${VLN_RUN_NAME:-$STAGE_JOB_NAME}")
TAIL_OVERRIDES+=("job.wandb_mode=${VLN_WANDB_MODE:-$STAGE_WANDB_MODE}")
: "${LOG_FILENAME:=vision_sft_edge_vln_${VLN_STAGE}.log}"

source "$(dirname "${BASH_SOURCE[0]}")/_sft_launcher_common.sh"
