#!/usr/bin/env bash
# Start inside the existing allocation; this does NOT submit or cancel Slurm jobs.
# The allocation and the parent srun step must remain alive independently of tmux.
set -euo pipefail

WORKDIR=/share/home/u20512/data/cosmos-framework
SESSION=cosmos-vln
if [[ "$(hostname -s)" != gpu8005 || -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: run this on gpu8005 inside the allocated Slurm job." >&2
    exit 2
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "Session $SESSION already exists; attach with: tmux attach -t $SESSION"
    exit 2
fi

export VLN_BATCH_SIZE=8
export VLN_GRAD_ACCUM=2
export VLN_REQUIRE_WANDB_ONLINE=1
export WANDB_ENTITY=wdzhihan123-
export WANDB_PROJECT=cosmos3
export VLN_OUTPUT_ROOT="$WORKDIR/outputs/train/a800_8gpu_vln_sum_only_rgb10hz"

# Pass the fixed run settings to the pane even if an existing tmux server has
# a stale environment. Credentials stay in the user's existing W&B login.
tmux new-session -d -s "$SESSION" -n train -c "$WORKDIR" \
    "env SLURM_JOB_ID=$SLURM_JOB_ID VLN_BATCH_SIZE=8 VLN_GRAD_ACCUM=2 VLN_REQUIRE_WANDB_ONLINE=1 WANDB_ENTITY=wdzhihan123- WANDB_PROJECT=cosmos3 VLN_OUTPUT_ROOT=$VLN_OUTPUT_ROOT bash $WORKDIR/examples/slurm/train_vln_edge_8xa800.sbatch"
tmux set-window-option -t "$SESSION:train" remain-on-exit on
tmux new-window -d -t "$SESSION" -n gpu "watch -n 5 nvidia-smi"
echo "Started tmux session: $SESSION on $(hostname -s), Slurm job $SLURM_JOB_ID"
echo "Attach: tmux attach -t $SESSION"
echo "Detach without stopping training: Ctrl-b, then d"
echo "Output root: $VLN_OUTPUT_ROOT"
echo "tmux does not prevent Slurm from reclaiming an expired or cancelled allocation."
