#!/usr/bin/env bash
#SBATCH --job-name=cosmos-vln-edge
#SBATCH --partition=A800
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --gres=gpu:a800:8
#SBATCH --exclusive
# A800 currently contains gpu8001-8015 and gpu8017-8020. Excluding the nodes
# below leaves exactly gpu8004-8006, gpu8009-8010, gpu8013 and gpu8018-8020.
#SBATCH --exclude=gpu[8001-8003,8007-8008,8011-8012,8014-8015,8017]
# Site QoS caps A800 jobs at seven days even though the partition advertises
# an unlimited maximum.
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=/share/home/u20512/data/cosmos-framework/outputs/slurm/cosmos-vln-edge-%j.out

set -euo pipefail

WORKDIR=/share/home/u20512/data/cosmos-framework
IMAGE=/share/home/u20512/ubuntu-2204-ai.sif
DATASET_PATH=/share/home/u20512/data/InternData-N1/vln_n1/traj_data
BASE_CHECKPOINT_PATH=/share/home/u20512/data/weights/Cosmos3-Edge-DCP
WAN_VAE_PATH=/share/home/u20512/data/weights/wan22_vae/Wan2.2_VAE.pth
MANIFEST_PATH="${DATASET_PATH}/internnav_episodes.sum_only_full_coverage.parquet"
STATS_PATH="${MANIFEST_PATH%.parquet}.stats.json"
OUTPUT_ROOT="${VLN_OUTPUT_ROOT:-${WORKDIR}/outputs/train/a800_8gpu_vln_sum_only_rgb10hz}"

# Eight-A800 RGB/sum-only tests: bs=8, accumulation=2 passed training,
# validation and checkpoint saving; bs=16, accumulation=1 OOMed.
# All values remain overridable at sbatch submission time via --export=ALL,... .
VLN_BATCH_SIZE="${VLN_BATCH_SIZE:-8}"
VLN_GRAD_ACCUM="${VLN_GRAD_ACCUM:-2}"
VLN_WORLD_SIZE=8

for required_path in \
    "$IMAGE" \
    "$MANIFEST_PATH" \
    "$STATS_PATH" \
    "$BASE_CHECKPOINT_PATH" \
    "$WAN_VAE_PATH"; do
    if [[ ! -e "$required_path" ]]; then
        echo "ERROR: required path is missing: $required_path" >&2
        exit 2
    fi
done

TRAIN_WINDOWS=$(python3 -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["train_windows"]))' "$STATS_PATH")
EFFECTIVE_BATCH=$((VLN_BATCH_SIZE * VLN_WORLD_SIZE * VLN_GRAD_ACCUM))
ONE_EPOCH_ITERS=$(((TRAIN_WINDOWS + EFFECTIVE_BATCH - 1) / EFFECTIVE_BATCH))
VLN_MAX_ITER="${VLN_MAX_ITER:-$ONE_EPOCH_ITERS}"

# Prefer online W&B when credentials exist. Otherwise retain every metric in an
# offline W&B run so an unattended allocation never dies at the login prompt.
WANDB_MODE=offline
WANDB_AUTH_SOURCE=offline
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    WANDB_MODE=online
    WANDB_AUTH_SOURCE=environment
elif [[ -n "${WANDB_API_KEY_FILE:-}" && -r "${WANDB_API_KEY_FILE}" ]]; then
    IFS= read -r WANDB_API_KEY < "$WANDB_API_KEY_FILE"
    export WANDB_API_KEY
    WANDB_MODE=online
    WANDB_AUTH_SOURCE=file
elif [[ -r "$HOME/.netrc" ]] && grep -Eq '^machine (api\.)?wandb\.ai([[:space:]]|$)' "$HOME/.netrc"; then
    WANDB_MODE=online
    WANDB_AUTH_SOURCE=netrc
fi
if [[ "${VLN_REQUIRE_WANDB_ONLINE:-0}" == 1 && "$WANDB_MODE" != online ]]; then
    echo "ERROR: online W&B was requested but no credentials were found." >&2
    exit 2
fi

mkdir -p "$OUTPUT_ROOT" "$WORKDIR/outputs/slurm"
exec 9>"$OUTPUT_ROOT/train.lock"
if ! flock -n 9; then
    echo "ERROR: another training process owns $OUTPUT_ROOT/train.lock" >&2
    exit 2
fi

echo "[$(date --iso-8601=seconds)] Starting job ${SLURM_JOB_ID:-unknown} on $(hostname -s)"
echo "Eligible nodes: gpu8004-8006, gpu8009-8010, gpu8013, gpu8018-8020"
echo "Train windows: $TRAIN_WINDOWS"
echo "Per-GPU batch: $VLN_BATCH_SIZE"
echo "Gradient accumulation: $VLN_GRAD_ACCUM"
echo "Effective batch: $EFFECTIVE_BATCH"
echo "Optimizer iterations: $VLN_MAX_ITER"
echo "W&B mode: $WANDB_MODE (credential source: $WANDB_AUTH_SOURCE)"

case "$(hostname -s)" in
    gpu8004|gpu8005|gpu8006|gpu8009|gpu8010|gpu8013|gpu8018|gpu8019|gpu8020) ;;
    *)
        echo "ERROR: Slurm selected a node outside the CUDA 13 allowlist: $(hostname -s)" >&2
        exit 4
        ;;
esac

GPU_COUNT=$(nvidia-smi -L | wc -l)
if [[ "$GPU_COUNT" -ne "$VLN_WORLD_SIZE" ]]; then
    echo "ERROR: expected $VLN_WORLD_SIZE visible GPUs, found $GPU_COUNT" >&2
    exit 3
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader

export WANDB_PROJECT="${WANDB_PROJECT:-cosmos3}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1

singularity exec --nv --bind /share:/share "$IMAGE" \
    bash -s -- "$VLN_BATCH_SIZE" "$VLN_GRAD_ACCUM" "$VLN_MAX_ITER" "$WANDB_MODE" "$OUTPUT_ROOT" <<'SINGULARITY_SCRIPT'
set -euo pipefail

VLN_BATCH_SIZE=$1
VLN_GRAD_ACCUM=$2
VLN_MAX_ITER=$3
VLN_WANDB_MODE=$4
VLN_OUTPUT_ROOT=$5

WORKDIR=/share/home/u20512/data/cosmos-framework
cd "$WORKDIR"
source .venv/bin/activate

# Keep torch's matched cuBLAS/cuBLASLt pair ahead of host CUDA while retaining
# Singularity's injected libcuda driver shim.
export LD_LIBRARY_PATH="$WORKDIR/.venv/lib/python3.13/site-packages/nvidia/cu13/lib:/.singularity.d/libs"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export DATASET_PATH=/share/home/u20512/data/InternData-N1/vln_n1/traj_data
export BASE_CHECKPOINT_PATH=/share/home/u20512/data/weights/Cosmos3-Edge-DCP
export WAN_VAE_PATH=/share/home/u20512/data/weights/wan22_vae/Wan2.2_VAE.pth
export OUTPUT_ROOT="$VLN_OUTPUT_ROOT"
export IMAGINAIRE_OUTPUT_ROOT="$OUTPUT_ROOT"
export VLN_MANIFEST_PATH="$DATASET_PATH/internnav_episodes.sum_only_full_coverage.parquet"
export VLN_STATS_PATH="$DATASET_PATH/internnav_episodes.sum_only_full_coverage.stats.json"
export NPROC_PER_NODE=8
export MASTER_PORT=50012
export VLN_STAGE=train
export VLN_RUN_NAME="vision_sft_edge_vln_8xa800_bs${VLN_BATCH_SIZE}"
export VLN_WANDB_MODE
export LOG_FILENAME="vision_sft_edge_vln_8xa800_${SLURM_JOB_ID:-manual}_$(date +%Y%m%d_%H%M%S).log"

python - <<'PY'
import torch

assert torch.cuda.device_count() == 8, torch.cuda.device_count()
x = torch.randn((2400, 768), device="cuda", dtype=torch.bfloat16)
layer = torch.nn.Linear(768, 1152, device="cuda", dtype=torch.bfloat16)
layer(x)
torch.cuda.synchronize()
print(f"CUDA preflight OK: torch={torch.__version__}, runtime={torch.version.cuda}, GPUs={torch.cuda.device_count()}")
PY

TAIL_OVERRIDES=(
    "model.config.ema.enabled=false"
    "model.config.parallelism.data_parallel_shard_degree=8"
    "model.config.parallelism.data_parallel_replicate_degree=1"
    "model.config.parallelism.context_parallel_shard_degree=1"
    "model.config.parallelism.cfg_parallel_shard_degree=1"
    "dataloader_train.max_samples_per_batch=${VLN_BATCH_SIZE}"
    "dataloader_val.max_samples_per_batch=${VLN_BATCH_SIZE}"
    "dataloader_train.dataloader.num_workers=4"
    "dataloader_train.dataloader.persistent_workers=true"
    "dataloader_train.dataloader.prefetch_factor=2"
    "trainer.seed=42"
    "trainer.grad_accum_iter=${VLN_GRAD_ACCUM}"
    "trainer.logging_iter=10"
    "trainer.max_iter=${VLN_MAX_ITER}"
    "trainer.run_validation=true"
    "trainer.callbacks.every_n_sample_ema.every_n=$((VLN_MAX_ITER + 1))"
    "scheduler.cycle_lengths=[${VLN_MAX_ITER}]"
    "scheduler.warm_up_steps=[500]"
)

source examples/launch_sft_vision_edge_vln.sh
SINGULARITY_SCRIPT

echo "[$(date --iso-8601=seconds)] Training command completed successfully."
