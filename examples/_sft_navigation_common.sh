#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

set -euo pipefail

nav_variant=$1
shift
case "$nav_variant" in
    edge) model_name=Cosmos3-Edge; default_hf_offline=1; default_gpus=4 ;;
    nano) model_name=Cosmos3-Nano; default_hf_offline=0; default_gpus=4 ;;
    nano_wam) model_name=Cosmos3-Nano; default_hf_offline=0; default_gpus=8 ;;
    *) printf 'Unsupported navigation model: %s\n' "$nav_variant" >&2; exit 1 ;;
esac

usage() {
    local modes="[--dry-run]"
    if [[ $model_name == Cosmos3-Nano ]]; then
        modes="[--dry-run | --prepare-checkpoint]"
    fi
    cat <<HELP
Usage: bash examples/launch_sft_navi_${nav_variant}.sh $modes [-- key=value ...]

Launch $model_name navigation SFT on one node using an indexed 10 FPS dataset.
Set any of these environment variables before the command.

  DATASET_PATH       Dataset with train/coverage.json, JSONL and .idx.
                     WAM uses outputs/navigation_trajectory_history5_future24. Vision uses outputs/navigation_coverage.
  NPROC_PER_NODE     GPUs on this node (default $default_gpus).
  NAV_MICROBATCH     Video windows per GPU per pass (from the model's TOML).
  NAV_GRAD_ACCUM     Passes per optimizer update (default 8).
  NAV_EPOCHS         Full dataset passes (default 1).
  NAV_WARMUP_STEPS   Warmup updates (default 50, capped for short runs).
  NAV_WORKERS        Video-loading workers per GPU (default 1).
  NAV_RESOLUTION     Set to native to keep each video's original pixels and field of view.
                     Set to 256 for resized, center-cropped inputs. WAM defaults to native.
  NAV_MAX_TOKENS     Packing limit per GPU (default 45056).
  NAV_AC_MODE        Activation checkpointing mode (full, selective or none).
  NAV_LR             Peak learning rate (from the recipe TOML).
  NAV_SEED           Training seed (default 42).
  NAV_SAVE_EVERY     Checkpoint cadence in updates (from the model's TOML).
  NAV_WANDB_MODE     W&B mode (default online, or offline / disabled).
  NAV_JOB_NAME       Run name. Omit to start a fresh run.
  OUTPUT_ROOT        Logs and checkpoints (default ../checkpoints/cosmos3-${nav_variant}-navi).
  COSMOS_ASSETS      Asset bundle root (default ../cosmos_assets).
  BASE_CHECKPOINT_PATH, WAN_VAE_PATH
                     Override the base $model_name checkpoint and Wan VAE.
  PYTHON_BIN         Training interpreter (default this checkout's .venv/bin/python).
  HF_HUB_OFFLINE     Hugging Face offline mode (default $default_hf_offline).

Relative paths are interpreted from the repo root. IMAGINAIRE_OUTPUT_ROOT, if set,
takes precedence over OUTPUT_ROOT. NAV_COVERAGE_DIR is a fallback for DATASET_PATH.
To resume, reuse the same output root, job name, dataset, resolution, seed and batch settings.
--dry-run resolves the config in a separate directory and uses no GPUs.

Examples
  bash examples/launch_sft_navi_${nav_variant}.sh --dry-run
  NAV_MICROBATCH=2 NAV_GRAD_ACCUM=4 NAV_WORKERS=2 bash examples/launch_sft_navi_${nav_variant}.sh
  bash examples/launch_sft_navi_${nav_variant}.sh -- trainer.callbacks.device_monitor.every_n=10
HELP
    if [[ $nav_variant == nano_wam ]]; then
        cat <<'WAM_HELP'

Prepare the paired dataset from the full recording manifest and the original camera poses:
  .venv/bin/python -m data_preparation.prepare_navigation_trajectories
WAM observes five consecutive RGB frames and the instruction, then predicts 24 future frames and camera poses at 10 FPS.
WAM includes the pretrained Nano action head. The base converts to ../cosmos_assets/checkpoints/Cosmos3-Nano-wam-dcp.
With BASE_CHECKPOINT_PATH set to a video-only DCP, the launcher combines its backbone with the pretrained head.
WAM_HELP
    fi
    if [[ $model_name == Cosmos3-Nano ]]; then
        cat <<'NANO_HELP'

For Nano, the launcher accepts the default cache from hf download nvidia/Cosmos3-Nano.
It also accepts a local snapshot or DCP via BASE_CHECKPOINT_PATH. Cached weights are
converted on CPU into ../cosmos_assets/checkpoints/Cosmos3-Nano-dcp for video SFT.
Use --prepare-checkpoint to do just the conversion, without needing a dataset or GPU.
Set NAV_TOKENIZER_PATH to use local tokenizer files with an existing DCP.
NANO_HELP
    fi
}

die() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

dry_run=false
prepare_checkpoint=false
while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run|--dryrun) dry_run=true; shift ;;
        --prepare-checkpoint)
            [[ $model_name == Cosmos3-Nano ]] || die '--prepare-checkpoint is available for the Nano launcher.'
            prepare_checkpoint=true
            shift ;;
        --) shift; break ;;
        -*) die "Unknown flag $1. See --help." ;;
        *) break ;;
    esac
done

if $prepare_checkpoint && $dry_run; then
    die 'Choose either --prepare-checkpoint or --dry-run.'
fi
if $prepare_checkpoint && (( $# )); then
    die '--prepare-checkpoint takes no training config overrides.'
fi

case ${NAV_RESOLUTION:-} in
    native) preserve_source_resolution=true ;;
    256) preserve_source_resolution=false ;;
    '') preserve_source_resolution= ;;
    *) die 'NAV_RESOLUTION must be native or 256.' ;;
esac

# Batch geometry and the training horizon must agree with the indexed sampler.
for override in "$@"; do
    [[ $override == *=* ]] || die "Expected a Hydra key=value override, got $override."
    key=${override%%=*}
    key=${key#++}
    key=${key#+}
    key=${key#\~}
    case "$key" in
        dataloader_train.max_samples_per_batch) die 'Set the microbatch with NAV_MICROBATCH.' ;;
        trainer.grad_accum_iter) die 'Set gradient accumulation with NAV_GRAD_ACCUM.' ;;
        trainer.num_epochs) die 'Set the number of epochs with NAV_EPOCHS.' ;;
        scheduler.warm_up_steps) die 'Set warmup with NAV_WARMUP_STEPS.' ;;
        job.name) die 'Set the run name with NAV_JOB_NAME.' ;;
        dataloader_train.manifest) die 'Select the indexed dataset with DATASET_PATH.' ;;
        trainer.steps_per_epoch|trainer.max_iter|scheduler.cycle_lengths|dataloader_train.num_epochs|dataloader_train.grad_accum_iter)
            die "$key is derived from the indexed dataset and batch settings." ;;
        experiment|dataloader_train|trainer|scheduler|model.config.parallelism.context_parallel_shard_degree)
            die "$key replaces settings required by the navigation coverage recipe. Override individual compatible fields." ;;
    esac
done

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
toml=examples/toml/sft_config/vision_sft_${nav_variant}_navigation_coverage.toml
python_bin=${PYTHON_BIN:-$repo_root/.venv/bin/python}
command -v "$python_bin" >/dev/null || die "Python not found at $python_bin. Set PYTHON_BIN or install the training environment."

assets_root=${COSMOS_ASSETS:-$repo_root/../cosmos_assets}
default_dataset=$repo_root/outputs/navigation_coverage
if [[ $nav_variant == edge && -s $repo_root/outputs/navigation_coverage.aivv3gS8/train/coverage.json ]]; then
    default_dataset=$repo_root/outputs/navigation_coverage.aivv3gS8
fi
if [[ $nav_variant == nano_wam ]]; then
    default_dataset=$repo_root/outputs/navigation_trajectory_history5_future24
    toml=examples/toml/sft_config/navigation_wam_nano.toml
fi
export DATASET_PATH="${DATASET_PATH:-${NAV_COVERAGE_DIR:-$default_dataset}}"
requested_checkpoint=${BASE_CHECKPOINT_PATH:-}
export BASE_CHECKPOINT_PATH="${requested_checkpoint:-$assets_root/checkpoints/$model_name}"
export WAN_VAE_PATH="${WAN_VAE_PATH:-$assets_root/checkpoints/wan22_vae/Wan2.2_VAE.pth}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${NAV_BUNDLE:-$assets_root/examples/data/navigation_sft}/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export IMAGINAIRE_HF_CLI_ENVIRONMENT="${IMAGINAIRE_HF_CLI_ENVIRONMENT:-$repo_root/.cache/cosmos-hf-cli}"
if [[ $nav_variant == edge ]]; then
    export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME:-$repo_root/../.cache/huggingface}/hub}"
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-$default_hf_offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

nano_snapshot=
tokenizer_path=
video_backbone=
if [[ $model_name == Cosmos3-Nano ]]; then
    checkpoint_input=${BASE_CHECKPOINT_PATH%/}
    [[ ${checkpoint_input##*/} != Cosmos3-Edge ]] ||
        die 'BASE_CHECKPOINT_PATH points to Edge. Unset it to use the Nano default, or set it to your Nano checkpoint.'
    if [[ -s $checkpoint_input/model_index.json ]]; then
        nano_snapshot=$checkpoint_input
    elif [[ -z $requested_checkpoint || $nav_variant == nano_wam || -z ${NAV_TOKENIZER_PATH:-} ]]; then
        nano_snapshot=$("$python_bin" - <<'PY'
from pathlib import Path

from huggingface_hub import try_to_load_from_cache

marker = try_to_load_from_cache("nvidia/Cosmos3-Nano", "model_index.json")
if isinstance(marker, str):
    print(Path(marker).parent)
PY
)
    fi
    if [[ $nav_variant == nano_wam && -s $checkpoint_input/model/.metadata ]]; then
        head=$("$python_bin" - "$checkpoint_input/model" <<'PY'
import sys
from torch.distributed.checkpoint import FileSystemReader

keys = FileSystemReader(sys.argv[1]).read_metadata().state_dict_metadata
head = {f"net.{layer}.{part}.weight" for layer in ("action2llm", "llm2action") for part in ("fc", "bias")}
head.add("net.action_modality_embed")
found = head.intersection(keys)
if found and found != head:
    raise SystemExit(f"Incomplete Nano action head in {sys.argv[1]}. Missing {sorted(head - found)}")
print("action" if found else "video")
PY
)
        if [[ $head == video ]]; then
            video_backbone=$checkpoint_input
            export BASE_CHECKPOINT_PATH="${checkpoint_input}-wam-dcp"
        fi
    elif [[ ! -s $checkpoint_input/model/.metadata ]]; then
        converted_checkpoint="${checkpoint_input}-dcp"
        [[ $nav_variant != nano_wam ]] || converted_checkpoint="${checkpoint_input}-wam-dcp"
        if [[ -s $converted_checkpoint/model/.metadata || -s $checkpoint_input/model_index.json || -z $requested_checkpoint ]]; then
            export BASE_CHECKPOINT_PATH="$converted_checkpoint"
        else
            die "No checkpoint at $checkpoint_input. Set BASE_CHECKPOINT_PATH to a Nano HF snapshot or a DCP containing model/.metadata."
        fi
    fi
    tokenizer_path=${NAV_TOKENIZER_PATH:-}
    tokenizer_candidate=${nano_snapshot:-$checkpoint_input}
    if [[ -z $tokenizer_path && -s $tokenizer_candidate/tokenizer.json && -s $tokenizer_candidate/tokenizer_config.json ]]; then
        tokenizer_path=$tokenizer_candidate
    fi
    if [[ -n $tokenizer_path ]]; then
        [[ -d $tokenizer_path ]] || die "Nano tokenizer directory not found: $tokenizer_path"
        export NAV_TOKENIZER_PATH="$(cd -- "$tokenizer_path" && pwd)"
    fi
fi

prepare_nano_dcp() (
    if [[ -s $BASE_CHECKPOINT_PATH/model/.metadata ]]; then
        return
    fi
    [[ -n $nano_snapshot ]] ||
        die "No Nano DCP or HF snapshot found. Run hf download nvidia/Cosmos3-Nano or set BASE_CHECKPOINT_PATH to the downloaded directory."
    [[ -f $WAN_VAE_PATH ]] || die "Wan VAE not found: $WAN_VAE_PATH"
    command -v flock >/dev/null || die 'flock is required to convert the Nano checkpoint.'
    exec 9>"$BASE_CHECKPOINT_PATH.lock"
    flock 9
    if [[ -s $BASE_CHECKPOINT_PATH/model/.metadata ]]; then
        return
    fi
    [[ ! -e $BASE_CHECKPOINT_PATH ]] || die "DCP destination already exists without model/.metadata: $BASE_CHECKPOINT_PATH"
    staging=$(mktemp -d "$BASE_CHECKPOINT_PATH.tmp.XXXXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    local action_gen=false
    local -a conversion_args=()
    if [[ $nav_variant == nano_wam ]]; then
        action_gen=true
        conversion_args=(--require-pretrained-action-head)
        if [[ -n $video_backbone ]]; then
            conversion_args+=(--video-backbone-dcp "$video_backbone")
            printf 'Using video backbone weights from %s and pretrained action weights from %s\n' "$video_backbone" "$nano_snapshot"
        fi
    fi
    printf 'Converting Nano snapshot %s to DCP %s\n' "$nano_snapshot" "$BASE_CHECKPOINT_PATH"
    "$python_bin" -m cosmos_framework.scripts.convert_model_to_dcp \
        --checkpoint-path "$nano_snapshot" \
        --config-file cosmos_framework/inference/configs/model/Cosmos3-Nano.yaml -o "$staging" \
        "${conversion_args[@]}" \
        --experiment-overrides \
        "model.config.action_gen=$action_gen" \
        model.config.sound_gen=false \
        model.config.vlm_config.model_instance.config.include_visual=false \
        'model.config.vlm_config.tokenizer.repository=null' \
        "model.config.vlm_config.tokenizer.tokenizer_type=$nano_snapshot" \
        'model.config.tokenizer.bucket_name=""' \
        "model.config.tokenizer.vae_path=$WAN_VAE_PATH"
    [[ -s $staging/model/.metadata ]] || die 'Nano conversion did not produce a training DCP.'
    mv -nT -- "$staging" "$BASE_CHECKPOINT_PATH"
    [[ -s $BASE_CHECKPOINT_PATH/model/.metadata ]] || die "Could not publish Nano DCP at $BASE_CHECKPOINT_PATH"
)

if $prepare_checkpoint; then
    prepare_nano_dcp
    printf 'Nano DCP ready at %s\n' "$BASE_CHECKPOINT_PATH"
    exit 0
fi

if [[ $nav_variant == nano_wam && ! -s $DATASET_PATH/train/camera_trajectory.f32 ]]; then
    die "Missing $DATASET_PATH/train/camera_trajectory.f32. Prepare the dataset with python -m data_preparation.prepare_navigation_trajectories and set DATASET_PATH to its output directory."
fi
for file in coverage.json video_dataset_file.jsonl video_dataset_file.idx; do
    [[ -s "$DATASET_PATH/train/$file" ]] ||
        die "Missing $DATASET_PATH/train/$file. Set DATASET_PATH to a prepared coverage bundle (NAVIGATION_SFT.md §7)."
done
if ! $dry_run; then
    if [[ $nav_variant == edge ]]; then
        [[ -d $BASE_CHECKPOINT_PATH ]] || die "Base DCP directory not found: $BASE_CHECKPOINT_PATH"
    fi
    [[ -f $WAN_VAE_PATH ]] || die "Wan VAE not found: $WAN_VAE_PATH"
    required_tools=(ffmpeg ffprobe)
    if [[ $nav_variant == edge ]]; then
        required_tools+=(uv)
    fi
    for tool in "${required_tools[@]}"; do
        command -v "$tool" >/dev/null || die "$tool is missing from PATH."
    done
fi

plan=$("$python_bin" - "$DATASET_PATH/train/coverage.json" "$toml" "$default_gpus" <<'PY'
import json
import os
import sys
import tomllib


def value(name, default, minimum=1):
    raw = os.environ.get(name) or str(default)
    try:
        number = int(raw)
    except ValueError:
        raise SystemExit(f"{name} must be an integer, got {raw!r}") from None
    if number < minimum:
        raise SystemExit(f"{name} must be at least {minimum}, got {number}")
    return number


with open(sys.argv[1], encoding="utf-8") as fh:
    windows = json.load(fh)["total_windows"]
if type(windows) is not int or windows < 1:
    raise SystemExit("coverage.json must contain a positive integer total_windows")
with open(sys.argv[2], "rb") as fh:
    recipe = tomllib.load(fh)

trainer = recipe["trainer"]
gpus = value("NPROC_PER_NODE", sys.argv[3])
microbatch = value("NAV_MICROBATCH", recipe["dataloader_train"]["max_samples_per_batch"])
accum = value("NAV_GRAD_ACCUM", trainer["grad_accum_iter"])
epochs = value("NAV_EPOCHS", trainer["num_epochs"])
global_batch = gpus * microbatch * accum
steps = (windows + global_batch - 1) // global_batch
updates = steps * epochs
warmup = min(value("NAV_WARMUP_STEPS", recipe["scheduler"]["warm_up_steps"][0], 0), updates - 1)
print(windows, gpus, microbatch, accum, epochs, global_batch, steps, updates, warmup)
PY
)
read -r windows gpus microbatch accum epochs global_batch steps updates warmup <<< "$plan"

if [[ $model_name == Cosmos3-Nano ]] && ! $dry_run; then
    prepare_nano_dcp
fi

job_name=${NAV_JOB_NAME:-navigation_${nav_variant}_dp${gpus}_mb${microbatch}_ga${accum}_$(date -u +%Y%m%dT%H%M%SZ)_$$}
[[ $job_name =~ ^[[:alnum:]_][[:alnum:]_.-]*$ ]] || die 'NAV_JOB_NAME must start with a letter, digit or underscore and contain only letters, digits, underscores, dots or hyphens.'
output_root=${IMAGINAIRE_OUTPUT_ROOT:-${OUTPUT_ROOT:-$repo_root/../checkpoints/cosmos3-${nav_variant}-navi}}
mkdir -p "$output_root"
if $dry_run; then
    output_root=$(mktemp -d "$output_root/.dry-run.XXXXXXXX")
fi
export IMAGINAIRE_OUTPUT_ROOT="$output_root"
mkdir -p "$output_root/logs"
log_file="$output_root/logs/$job_name.log"

overrides=(
    "job.name=$job_name"
    "job.wandb_mode=${NAV_WANDB_MODE:-online}"
    "dataloader_train.max_samples_per_batch=$microbatch"
    "trainer.grad_accum_iter=$accum"
    "trainer.seed=${NAV_SEED:-42}"
    "trainer.num_epochs=$epochs"
    "trainer.steps_per_epoch=$steps"
    "trainer.max_iter=$updates"
    "scheduler.cycle_lengths=[$updates]"
    "scheduler.warm_up_steps=[$warmup]"
)
[[ -z ${NAV_WORKERS:-} ]]    || overrides+=("dataloader_train.num_workers=$NAV_WORKERS")
if [[ -n $preserve_source_resolution ]]; then
    overrides+=("dataloader_train.preserve_source_resolution=$preserve_source_resolution")
fi
[[ -z ${NAV_MAX_TOKENS:-} ]] || overrides+=("dataloader_train.max_sequence_length=$NAV_MAX_TOKENS")
[[ -z ${NAV_AC_MODE:-} ]]    || overrides+=("model.config.activation_checkpointing.mode=$NAV_AC_MODE")
[[ -z ${NAV_LR:-} ]]         || overrides+=("optimizer.lr=$NAV_LR")
[[ -z ${NAV_SAVE_EVERY:-} ]] || overrides+=("checkpoint.save_iter=$NAV_SAVE_EVERY")
if [[ $model_name == Cosmos3-Nano ]]; then
    monitor_every=10
    if (( updates == 1 )); then
        monitor_every=1
    fi
    overrides+=(
        "trainer.callbacks.device_monitor.every_n=$monitor_every"
        trainer.callbacks.device_monitor.log_memory_detail=false
    )
    if [[ -n $tokenizer_path ]]; then
        overrides+=('model.config.vlm_config.tokenizer.pretrained_model_name=${oc.env:NAV_TOKENIZER_PATH}')
    fi
fi
overrides+=("$@")

printf 'Dataset %s\nCheckpoint %s\nRun %s\nOutput %s\nLog %s\n' \
    "$DATASET_PATH" "$BASE_CHECKPOINT_PATH" "$job_name" "$output_root" "$log_file"
printf '%s windows | %s GPUs × %s windows/GPU × %s accumulation = %s windows/update\n' \
    "$windows" "$gpus" "$microbatch" "$accum" "$global_batch"
printf '%s updates/epoch × %s epochs = %s updates (%s warmup)\n' "$steps" "$epochs" "$updates" "$warmup"

if $dry_run; then
    "$python_bin" -m cosmos_framework.scripts.train --dryrun --sft-toml="$toml" -- "${overrides[@]}" 2>&1 | tee -a "$log_file"
else
    "$python_bin" -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
        -m cosmos_framework.scripts.train --sft-toml="$toml" -- "${overrides[@]}" 2>&1 | tee -a "$log_file"
fi
