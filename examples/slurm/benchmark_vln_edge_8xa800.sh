#!/usr/bin/env bash
# Bounded benchmark inside an existing eight-A800 allocation. Never submits a job.
set -euo pipefail

WORKDIR=/share/home/u20512/data/cosmos-framework
IMAGE=/share/home/u20512/ubuntu-2204-ai.sif
BENCH_BATCH=${1:-8}
BENCH_ACCUM=${2:-2}
BENCH_STEPS=${3:-6}
if [[ ! "$BENCH_BATCH" =~ ^(8|16)$ || ! "$BENCH_ACCUM" =~ ^(1|2)$ || ! "$BENCH_STEPS" =~ ^[3-9]$ ]]; then
    echo "Usage: bash $0 {8|16} {1|2} [3-9 optimizer steps]" >&2
    exit 2
fi
if [[ "$(hostname -s)" != gpu8005 || "$(nvidia-smi -L | wc -l)" -ne 8 ]]; then
    echo "ERROR: expected the current gpu8005 eight-GPU allocation." >&2
    exit 2
fi

BENCH_ROOT=$(mktemp -d "$WORKDIR/outputs/train/vln_bench_8xa800_bs${BENCH_BATCH}_ga${BENCH_ACCUM}_XXXXXX")
export BENCH_ROOT BENCH_BATCH BENCH_ACCUM BENCH_STEPS
echo "BENCH_ROOT=$BENCH_ROOT"
echo "Per-GPU batch=$BENCH_BATCH accumulation=$BENCH_ACCUM global_batch=$((8 * BENCH_BATCH * BENCH_ACCUM)) steps=$BENCH_STEPS"

nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,power.draw \
    --format=csv -lms 500 -f "$BENCH_ROOT/gpu.csv" &
MONITOR_PID=$!
cleanup_monitor() {
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup_monitor EXIT

singularity exec --nv --bind /share:/share "$IMAGE" bash -s <<'CONTAINER'
set -euo pipefail
WORKDIR=/share/home/u20512/data/cosmos-framework
cd "$WORKDIR"
source .venv/bin/activate
export LD_LIBRARY_PATH="$WORKDIR/.venv/lib/python3.13/site-packages/nvidia/cu13/lib:/.singularity.d/libs"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export DATASET_PATH=/share/home/u20512/data/InternData-N1/vln_n1/traj_data
export BASE_CHECKPOINT_PATH=/share/home/u20512/data/weights/Cosmos3-Edge-DCP
export WAN_VAE_PATH=/share/home/u20512/data/weights/wan22_vae/Wan2.2_VAE.pth
export VLN_MANIFEST_PATH="$DATASET_PATH/internnav_episodes.sum_only_full_coverage.parquet"
export VLN_STATS_PATH="$DATASET_PATH/internnav_episodes.sum_only_full_coverage.stats.json"
export OUTPUT_ROOT="$BENCH_ROOT"
export IMAGINAIRE_OUTPUT_ROOT="$BENCH_ROOT"
export NPROC_PER_NODE=8
export MASTER_PORT=50012
export VLN_STAGE=train
export VLN_RUN_NAME="benchmark_bs${BENCH_BATCH}_ga${BENCH_ACCUM}"
export VLN_WANDB_MODE=offline
export WANDB_MODE=offline
export LOG_FILENAME=benchmark.log

python -B - <<'PY'
import torch
assert torch.cuda.device_count() == 8, torch.cuda.device_count()
for device in range(8):
    x = torch.randn((2400, 768), device=f"cuda:{device}", dtype=torch.bfloat16)
    layer = torch.nn.Linear(768, 1152, device=f"cuda:{device}", dtype=torch.bfloat16)
    layer(x).float().mean().backward()
    torch.cuda.synchronize(device)
    del x, layer
    torch.cuda.empty_cache()
print(f"Eight-GPU BF16 linear forward/backward preflight OK: {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
PY

TAIL_OVERRIDES=(
    "model.config.ema.enabled=false"
    "model.config.parallelism.data_parallel_shard_degree=8"
    "model.config.parallelism.data_parallel_replicate_degree=1"
    "model.config.parallelism.context_parallel_shard_degree=1"
    "model.config.parallelism.cfg_parallel_shard_degree=1"
    "dataloader_train.max_samples_per_batch=${BENCH_BATCH}"
    "dataloader_val.max_samples_per_batch=${BENCH_BATCH}"
    "dataloader_train.dataloader.num_workers=4"
    "dataloader_train.dataloader.persistent_workers=true"
    "dataloader_train.dataloader.prefetch_factor=2"
    "trainer.seed=42"
    "trainer.grad_accum_iter=${BENCH_ACCUM}"
    "trainer.max_iter=${BENCH_STEPS}"
    "trainer.logging_iter=1"
    "trainer.run_validation=true"
    "trainer.run_validation_on_start=false"
    "trainer.validation_iter=${BENCH_STEPS}"
    "trainer.max_val_iter=1"
    "trainer.callbacks.device_monitor.every_n=1"
    "trainer.callbacks.device_monitor.save_s3=false"
    "trainer.callbacks.device_monitor.log_memory_detail=false"
    "trainer.callbacks.every_n_sample_reg.every_n=$((BENCH_STEPS + 1))"
    "trainer.callbacks.every_n_sample_ema.every_n=$((BENCH_STEPS + 1))"
    "checkpoint.save_iter=${BENCH_STEPS}"
)
source examples/launch_sft_vision_edge_vln.sh
CONTAINER
