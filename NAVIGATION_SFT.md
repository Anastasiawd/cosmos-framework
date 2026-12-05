# Cosmos3 navigation fine-tuning

Run these commands from the Cosmos Framework checkout. The Edge examples store checkpoints under `/home_sairpro/csevolunt/dongzhih/checkpoints/cosmos3-edge-navi/`. The training sources are InternData and the R2R and RxR train splits from VLN-CE. Reserve OmniNavBench for zero-shot evaluation. For joint Nano video and trajectory training, use [section 7e](#7e-train-nano-to-predict-future-video-and-camera-trajectory-together).

For **one complete pass over every frame on the 10 FPS timeline**, run section 1 and then [section 7](#7-train-one-complete-10-fps-epoch) in the same Bash shell. Section 7 includes a three-recording preflight. Sections 2–5 describe the separate 500-update random-crop pilot. Both recipes train one checkpoint for image-to-video and video-to-video. Section 6 generates a 25-frame rollout including the supplied observations.

## 1. Select the workspace and existing assets

The assets directory supplies the navigation videos, FFmpeg tools, original Cosmos3-Edge DCP and Wan VAE. Its copied virtual environment contains launchers that point to the old checkout. Use the training environment in this checkout’s `.venv`. If you need to build it, run `UV_PROJECT_ENVIRONMENT="$PWD/.venv" uv sync --all-extras --group=cu130-train` from the repo root for the CUDA 13.0 build. The CUDA 12.8 build uses `cu128-train`. [Training environment setup](docs/setup.md)

Use the original Edge DCP for this experiment. The earlier three-scene pilot included OmniNavBench in its training manifest.

```bash
export CODE_BASE=/home_sairpro/csevolunt/dongzhih/cosmos-framework
cd "$CODE_BASE"
source "$CODE_BASE/.venv/bin/activate"
export COSMOS_ASSETS=/home_sairpro/csevolunt/dongzhih/cosmos_assets
export NAV_BUNDLE="$COSMOS_ASSETS/examples/data/navigation_sft"
source_manifest="$CODE_BASE/outputs/navi_data/train/video_dataset_file.jsonl"
if [[ ! -s "$source_manifest" ]]; then
  source_manifest="$NAV_BUNDLE/train/video_dataset_file.jsonl"
fi
export DATASET_PATH="$CODE_BASE/outputs/navi_data_10fps"
export BASE_CHECKPOINT_PATH="$COSMOS_ASSETS/checkpoints/Cosmos3-Edge"
export WAN_VAE_PATH="$COSMOS_ASSETS/checkpoints/wan22_vae/Wan2.2_VAE.pth"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$NAV_BUNDLE/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$CODE_BASE${PYTHONPATH:+:$PYTHONPATH}"
export IMAGINAIRE_HF_CLI_ENVIRONMENT="$CODE_BASE/.cache/cosmos-hf-cli"
export HF_HUB_CACHE=/home_sairpro/csevolunt/dongzhih/.cache/huggingface/hub
export HF_HUB_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
```

Check the launch environment in the same shell. `python` should resolve under `$CODE_BASE/.venv/bin`, `ffprobe` and `ffmpeg` under `$NAV_BUNDLE/bin`, and `nvcc` under your selected toolkit. The coverage decoder calls `ffprobe` by name. The distributed commands below use the active Python to start the workers. [Video metadata reader](cosmos_framework/data/generator/local_datasets/helper.py)

```bash
command -v python ffprobe ffmpeg nvcc
python -m torch.distributed.run --help >/dev/null &&
  ffprobe -version >/dev/null && ffmpeg -version >/dev/null && nvcc -V
```

Resolve the Edge processor once before starting workers. This uses the same locked Hugging Face CLI and cache as training. Success prints JSON with the local snapshot path. An `unrecognized arguments: --format=json` error identifies an older CLI. Check that `IMAGINAIRE_HF_CLI_ENVIRONMENT` points to the checkout-local CLI environment above. [Downloader](cosmos_framework/utils/checkpoint_db.py) · [Processor revision](cosmos_framework/configs/base/experiment/sft/models/edge_model_config.py)

```bash
UV_PROJECT_ENVIRONMENT="$IMAGINAIRE_HF_CLI_ENVIRONMENT" \
  uv run --project "$CODE_BASE/cosmos_framework/utils/hf_cli" --locked --no-default-groups \
  hf download --format=json nvidia/Cosmos3-Edge --repo-type model \
  --revision 2a00e87e9976dc3ed5533dd18caf4cdbc3a1bcb2 --include "*"
```

The pilot, preview and full launch commands pass `job.wandb_mode=online`. Authenticate once with `python -m wandb login --verify` or supply `WANDB_API_KEY` in the launch environment. Runs appear in W&B project `cosmos3`, group `sft`, under the configured job name. You can select a project with `WANDB_PROJECT` and a team with `WANDB_ENTITY`. [W&B project and entity](cosmos_framework/utils/launch_defaults.py)

On a node without W&B connectivity, set `export NAV_WANDB_MODE=offline` before building the launch arguments. Later, run `wandb sync` on the offline run directory printed by W&B. `HF_HUB_OFFLINE` controls the Hugging Face cache independently. [Training guide](docs/training.md) · [W&B initialization and resume](cosmos_framework/utils/wandb_util.py)

## 2. Prepare and check the training manifest

```bash
python data_preparation/data_check.py \
  --source-manifest "$source_manifest" \
  --output-dir "$DATASET_PATH" \
  --target-fps 10 \
  --check-media
```

The new JSONL references the original media. Top-level `framerate` describes the file. Each `t2w_windows[].temporal_interval` is the number of source frames between training observations. The 10 FPS InternData files use stride 1 and the 30 FPS VLN-CE files use stride 3. The preparation command updates the window's structured FPS and duration and preserves the source bounds and navigation wording. [Cosmos caption format](docs/dataset_jsonl.md#format)

In the original prepared manifest, 164,757 InternData rows used stride 2 or higher, and 126 VLN-CE rows used stride 4 or higher. Those 164,883 rows sampled below 10 FPS. This check prints the source and effective rates and the expected lengths for the **new** manifest.

```bash
python - "$DATASET_PATH/train/video_dataset_file.jsonl" <<'PY'
import json
import sys
from collections import Counter

rates, lengths = Counter(), Counter()
with open(sys.argv[1]) as rows:
    for line in rows:
        row = json.loads(line)
        for w in row["t2w_windows"]:
            stride = w["temporal_interval"]
            fps = row["framerate"] / stride
            assert fps == w["caption_json"]["fps"] == 10, row["uuid"]
            rates[(row["framerate"], stride, fps)] += 1
            n = min(25, 1 + (w["end_frame"] - w["start_frame"]) // stride)
            lengths[1 + 4 * ((n - 1) // 4)] += 1
print("Windows by (source FPS, stride, sampled FPS)", dict(rates))
print("Windows by training frame count", dict(lengths))
PY
```

| Prepared training source | Expected clips in the audited bundle |
| --- | ---: |
| InternData | 177,114 |
| VLN-CE R2R train | 5,564 |
| VLN-CE RxR train | 14,178 |
| **Total** | **196,856** |

These counts describe the prepared bundle. Its audit lists 12 unreadable and 9 partial InternData archives, as well as 821 RGB recordings without episode metadata. Random crops keep the supplied instruction as a navigation goal. To use a timed `sub_instruction`, restrict its parent window to the annotated interval before sampling a crop. [Source audit](</home_sairpro/csevolunt/dongzhih/cosmos_assets/examples/data/navigation_sft/validation.json>)

## 3. Choose an external run directory and check the recipe

Create a fresh output root once per new experiment. Keep the printed path for resuming. Both the dry run and training use this external directory.

```bash
checkpoint_root=/home_sairpro/csevolunt/dongzhih/checkpoints/cosmos3-edge-navi
mkdir -p "$checkpoint_root"
OUTPUT_ROOT=$(mktemp -d "$checkpoint_root/10fps-25f.XXXXXXXX")
export OUTPUT_ROOT IMAGINAIRE_OUTPUT_ROOT="${OUTPUT_ROOT:?Could not create the checkpoint directory}"
nav_job=navigation_edge_10fps_25f
printf 'Run directory: %s\n' "$OUTPUT_ROOT"

recipe_args=(
  --sft-toml=examples/toml/sft_config/vision_sft_edge.toml
  --
  trainer.seed=42
  "job.wandb_mode=${NAV_WANDB_MODE:-online}"
  trainer.callbacks.wandb.log_train_loss_to_console=true
  dataloader_train.max_samples_per_batch=1
  dataloader_train.dataloader.num_workers=2
  dataloader_train.dataloader.prefetch_factor=1
  dataloader_train.dataloader.datasets.video.dataset.cfg_dropout_rate=0.0
  dataloader_train.dataloader.datasets.video.dataset.temporal_interval_mode=manifest
  dataloader_train.dataloader.datasets.video.dataset.num_video_frames=25
  dataloader_train.dataloader.datasets.video.dataset.frame_selection_mode=random
  dataloader_train.dataloader.datasets.video.dataset.conditioning_fps=-1
  'dataloader_train.dataloader.datasets.video.dataset.conditioning_config={0:0.0,1:0.5,2:0.5}'
)
python -m cosmos_framework.scripts.train --dryrun "${recipe_args[@]}" "job.name=$nav_job"
```

The `manifest` sampling mode reads the parent window's stride and picks a random crop on each visit. The 61-raw-frame admission filter still applies to the parent. Shorter 10 FPS crops remain eligible. For these inputs, the expected lengths are 192,953 windows at 25 frames and 3,903 at 21 frames. At tokenization the structured caption's FPS, duration, resolution and aspect ratio describe the sampled crop. [SFT dataset](cosmos_framework/data/generator/local_datasets/sft_dataset.py)

The keys in `conditioning_config` count **VAE latent frames**. The navigation mix gives equal probability to one latent frame (one RGB observation) and two latent frames (five consecutive RGB observations). Both inference requests below include the observations in their 25-frame total.

| Mode | Observations | Future frames | Time from latest observation to last prediction |
| --- | ---: | ---: | ---: |
| Image-to-video | 1 | 24 | 2.4 s |
| Video-to-video | 5 spanning 0.4 s | 20 | 2.0 s |

The `256` training tier resizes and center-crops both the conditioning observations and target frames. Use the corresponding aspect ratio at inference. Dimensions below are width × height. [Edge recipe](cosmos_framework/configs/base/experiment/sft/vision_sft_edge.py) · [Pixel dimensions](cosmos_framework/data/generator/utils.py)

| Source | File size | Request `aspect_ratio` | Model input and output size |
| --- | --- | --- | --- |
| InternData | 480 × 272 | `16,9` | 320 × 192 |
| VLN-CE R2R and RxR | 640 × 480 | `4,3` | 320 × 256 |

To check the sampler on CPU, the following test uses numbered frames to verify the exact 10 FPS sequence, both history lengths, shorter VLN-CE crops, and the structured caption fields.

```bash
python -m pytest -q cosmos_framework/data/generator/local_datasets/sft_dataset_caption_test.py
```

## 4. Optional one-update GPU smoke run

On an allocated GPU, this command starts from the original Edge checkpoint, uses a nonzero initial learning rate, and saves one update under a distinct smoke job name.

```bash
set -o pipefail
python -m torch.distributed.run --standalone --nproc-per-node=1 -m cosmos_framework.scripts.train \
  "${recipe_args[@]}" "job.name=${nav_job}_smoke" \
  trainer.max_iter=1 trainer.grad_accum_iter=1 checkpoint.save_iter=1 \
  'scheduler.f_start=[0.02]' 2>&1 | tee -a "$OUTPUT_ROOT/smoke.log"
cat "$OUTPUT_ROOT/cosmos3/sft/${nav_job}_smoke/checkpoints/latest_checkpoint.txt"
```

The expected checkpoint marker is `iter_000000001`. The smoke run samples one clip from the filtered manifest.

## 5. Train and locate the checkpoint

The command below uses one allocated GPU by default. Set `NPROC_PER_NODE` to the number of allocated GPUs to run on a single node with more devices. The Edge TOML defaults to a pilot budget of 500 optimizer updates and saves every 100 updates. With one sample per microbatch and two accumulation steps on one GPU, that budget draws about 1,000 samples from the 196,856-row manifest. Set `TRAIN_STEPS` before launching to choose a different update budget. For a longer experiment, also review the learning-rate schedule in the Edge TOML.

```bash
set -o pipefail
python -m torch.distributed.run --standalone --nproc-per-node="${NPROC_PER_NODE:-1}" -m cosmos_framework.scripts.train \
  "${recipe_args[@]}" "job.name=$nav_job" "trainer.max_iter=${TRAIN_STEPS:-500}" 2>&1 | tee -a "$OUTPUT_ROOT/train.log"
```

Find the latest saved DCP after a successful save.

```bash
job_dir="$OUTPUT_ROOT/cosmos3/sft/$nav_job"
latest=$(cat "$job_dir/checkpoints/latest_checkpoint.txt")
printf 'Checkpoint: %s\n' "$job_dir/checkpoints/$latest"
printf 'Training config: %s\n' "$job_dir/config.yaml"
```

To resume, restore the same shell settings, set both `OUTPUT_ROOT` and `IMAGINAIRE_OUTPUT_ROOT` to the previously printed run directory, and repeat the section 5 launch with the same job name. [Cosmos training guide](docs/training.md)

## 6. Generate 25 frames at 10 FPS with either observation history

The following example takes the first five 10 FPS observations from a training window. It defaults to InternData Coffeen. To try a 30 FPS VLN-CE source, set `nav_uuid=r2r/SN83YJsR3w2/episode_000000` in the same block. Image-to-video receives the fifth image. Video-to-video receives all five, so both predictions start from the same latest observation. Use the training examples to check the pipeline and a held-out episode to measure prediction quality.

```bash
rollout_dir=$(mktemp -d "$OUTPUT_ROOT/rollout.XXXXXXXX")
nav_uuid=InternData/gibson_d435i/Coffeen/episode_000000
python - "$DATASET_PATH/train/video_dataset_file.jsonl" "$rollout_dir" "$nav_uuid" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

from cosmos_framework.data.generator.local_datasets.helper import get_aspect_ratio

directory = Path(sys.argv[2])
with open(sys.argv[1]) as rows:
    row = next(r for r in map(json.loads, rows) if r["uuid"] in {sys.argv[3], sys.argv[3] + "/w0000"})
window = row["t2w_windows"][0]
start, stride = window["start_frame"], window["temporal_interval"]
last = start + 4 * stride
assert row["framerate"] / stride == 10 and last <= window["end_frame"]
history = directory / "history.mp4"
current = directory / "current.png"
ffmpeg = ["ffmpeg", "-nostdin", "-loglevel", "error"]
history_filter = f"trim=start_frame={start}:end_frame={last + 1},select='not(mod(n,{stride}))',setpts=N/(10*TB)"
subprocess.run([*ffmpeg, "-i", row["vision_path"], "-vf", history_filter, "-an", "-frames:v", "5", "-r", "10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(history)], check=True)
subprocess.run([*ffmpeg, "-i", str(history), "-vf", r"select=eq(n\,4)", "-frames:v", "1", str(current)], check=True)

for mode, observation in [("image2video", current), ("video2video", history)]:
    request = {
        "name": mode,
        "model_mode": mode,
        "vision_path": str(observation.resolve()),
        "prompt": json.dumps(window["caption_json"], ensure_ascii=False),
        "resolution": "256",
        "aspect_ratio": get_aspect_ratio(row["width"], row["height"]),
        "num_frames": 25,
        "fps": 10,
    }
    if mode == "video2video":
        request["condition_video_keep"] = "last"
    (directory / f"{mode}.json").write_text(json.dumps(request, indent=2))
PY
```

Run both requests against the same saved weights. The Edge factory override restores the concrete Nemotron configuration used by the training recipe. The library paths below let TorchCodec read video with the FFmpeg libraries in the installed navigation environment. [Edge model construction](cosmos_framework/configs/base/experiment/sft/models/edge_model_config.py)

```bash
job_dir="$OUTPUT_ROOT/cosmos3/sft/$nav_job"
latest=$(cat "$job_dir/checkpoints/latest_checkpoint.txt")
edge_factory=cosmos_framework.model.generator.mot.unified_mot.Nemotron3DenseVLMoTConfig.from_json_file
av_lib=$(dirname "$(readlink -f "$NAV_BUNDLE/bin/ffmpeg-libs/libavutil.so.60")")
LD_LIBRARY_PATH="$NAV_BUNDLE/bin/ffmpeg-libs:$av_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  python -m torch.distributed.run --standalone --nproc-per-node=1 -m cosmos_framework.scripts.inference \
  --checkpoint-path "$job_dir/checkpoints/$latest" --config-file "$job_dir/config.yaml" \
  --experiment-overrides "model.config.vlm_config.model_instance.config.base_config._target_=$edge_factory" \
  --parallelism-preset=throughput --no-guardrails --no-use-ema-weights --seed=42 \
  -i "$rollout_dir/image2video.json" "$rollout_dir/video2video.json" -o "$rollout_dir/predictions"

for mode in image2video video2video; do
  ffprobe -v error -select_streams v:0 -count_frames \
    -show_entries stream=width,height,avg_frame_rate,nb_read_frames \
    -of json "$rollout_dir/predictions/$mode/vision.mp4"
done
```

Both outputs should report `avg_frame_rate=10/1` and `nb_read_frames=25`. Expect 320 × 192 for Coffeen or 320 × 256 for R2R. The video-to-video reader takes consecutive frames from the supplied history file. At deployment, end that file at the latest real observation. Keep `fps=10` in the request to set both model timing and MP4 playback. The released Edge model card lists 12–30 FPS and 50–150 frames. This shorter setting is a navigation fine-tuning target to evaluate on your held-out data. [History frame selection](cosmos_framework/inference/vision.py) · [NVIDIA Edge model card](https://huggingface.co/nvidia/Cosmos3-Edge#inputoutput-specifications)

## Pilot configuration and dataset coverage

Section 5 starts from `examples/toml/sft_config/vision_sft_edge.toml` and then applies the navigation overrides in section 3. The saved `$job_dir/config.yaml` records the settings used by that training launch.

| Setting | Section 5 default |
| --- | --- |
| Training length | 500 optimizer updates, selected by `trainer.max_iter`. `TRAIN_STEPS` overrides this value in section 5. |
| Learning-rate cycle | One 1,000-update cosine cycle, including 50 warmup updates. The LR multipliers are 0 at the start, 1 at the peak, and 0 at the end. The pilot stops halfway through the cycle. |
| Optimizer | AdamW, peak LR `1e-4`, betas `(0.9, 0.95)`, epsilon `1e-6`, weight decay 0. |
| Batch and checkpoints | One crop per GPU per microbatch, two microbatches per optimizer update, BF16, gradient norm cap 0.1. Log every update and save every 100. |
| Navigation conditioning | Each crop independently draws I2V with probability 0.5 or V2V with probability 0.5. Text-to-video (T2V) has probability 0. |

At one GPU, 500 updates use about 1,000 crops from 196,856 prepared rows. The sampler chooses a random start on each visit. A budget of 98,428 updates would allow one crop per row on average. Covering the full timeline requires enumerating windows and consuming them all, including tails. VLN-CE uses stride 3 to sample 30 FPS video at 10 FPS. Covering every original VLN-CE frame at this rate would require sampling each of the three starting offsets. [Sampler](cosmos_framework/data/generator/local_datasets/sft_dataset.py) · [Scheduler and trainer settings](examples/toml/sft_config/vision_sft_edge.toml)

The inspected InternData manifest contains 176,162 rows labeled as full-route instructions and 952 rows with sub-instructions selected for a longer recording's split. The bundle builder prefers `revised_sub_instruction` for those splits. The 10 FPS preparation preserves this wording, and random crops inherit the parent's prompt. For example, Coffeen episode 0 has three annotated intervals, 0–77, 78–98 and 99–145, while its prepared row carries one full-route prompt. [Coffeen annotations](/home/csevolunt/dongzhih/dataset/InternData/gibson_d435i/Coffeen/meta/episodes.jsonl:1) · [Prepared row](outputs/navi_data/train/video_dataset_file.jsonl:64383)

If you extend a run beyond 1,000 optimizer updates, also set `scheduler.cycle_lengths` to cover the chosen budget. Changing `TRAIN_STEPS` alone changes only the stopping point. The optional one-update smoke command in section 4 has its own accumulation, checkpoint, and starting-LR overrides.

## 7. Train one complete 10 FPS epoch

Use `examples/toml/sft_config/vision_sft_edge_navigation_coverage.toml`. Each JSONL row identifies one fixed window of one prepared recording. InternData uses every frame. R2R and RxR train use frame indices 0, 3, 6, … in each 30 FPS recording. A final end-aligned window covers any remainder. This can present some frames twice. The first one or five RGB frames provide history, so a frame can participate solely as an observation. A successful epoch presents every indexed window. [Window construction](data_preparation/data_check.py) · [Sampler and decoder checks](cosmos_framework/data/generator/local_datasets/navigation_coverage.py)

| Current prepared manifest | Recording rows | Distinct frame positions on the 10 FPS timelines | Training windows |
| --- | ---: | ---: | ---: |
| InternData | 177,114 | 34,987,261 | 1,479,958 |
| VLN-CE R2R + RxR train | 19,742 | 768,180 | 42,852 |
| **Total** | **196,856** | **35,755,441** | **1,522,810** |

These counts come from the source manifest's frame counts. Of the expected windows, 1,516,016 contain 25 frames and 6,794 contain 21. The 21-frame windows yield 20 future frames for I2V or 16 for V2V. The 25-frame windows yield 24 or 20, respectively. Frame timestamps are 0.1 seconds apart. The source bundle audit identifies the recordings admitted to this experiment. [Audit](/home_sairpro/csevolunt/dongzhih/cosmos_assets/examples/data/navigation_sft/validation.json:3)

**Caption policy.** InternData uses the original `tasks[].sub_instruction` for each annotated interval intersecting the window. At a boundary it joins the instructions in time order. For a split recording it adds the original episode offset before matching. In Coffeen episode 0, frames 50–74 receive the first instruction, while frames 75–99 touch all three. This makes the immediate motion a better match for a short, instruction-conditioned prediction. A window with a gap uses the available clauses. A window with no matching clause uses the route goal. The JSONL records `instruction_source` per window and `coverage.json` counts each case under `interndata_captions` (an absent key has count zero). VLN-CE retains its matched train route instruction. All prompts use the native `caption_json.temporal_caption` field and the Edge decoder adjusts the media fields to the actual tensor. [Original Coffeen annotations](/home/csevolunt/dongzhih/dataset/InternData/gibson_d435i/Coffeen/meta/episodes.jsonl:1) · [Cosmos JSONL format](docs/dataset_jsonl.md#format)

### 7a. Prepare three recordings and check them before preparing the full manifest

Run section 1 first. This block creates a preview index and a fresh checkpoint directory for the new batch settings. To reuse a full index you already prepared, set `NAV_COVERAGE_DIR` to the dataset directory containing `train/coverage.json` before this block. Keep the four printed paths for resuming.

```bash
export NAV_DATA_ROOT=/home_sairpro/csevolunt/dongzhih/dataset
checkpoint_root=/home_sairpro/csevolunt/dongzhih/checkpoints/cosmos3-edge-navi
mkdir -p "$checkpoint_root" "$CODE_BASE/outputs"
OUTPUT_ROOT=$(mktemp -d "$checkpoint_root/coverage-10fps.XXXXXXXX")
export OUTPUT_ROOT IMAGINAIRE_OUTPUT_ROOT="${OUTPUT_ROOT:?}"
preview_dir=$(mktemp -d "$CODE_BASE/outputs/navigation_preview.XXXXXXXX")
coverage_dir=${NAV_COVERAGE_DIR:-$(mktemp -d "$CODE_BASE/outputs/navigation_coverage.XXXXXXXX")}
coverage_recipe=examples/toml/sft_config/vision_sft_edge_navigation_coverage.toml
prep=(--full-coverage --source-manifest "$source_manifest" --check-media
      --interndata-root "$NAV_BUNDLE/archive_rgb/InternData" --interndata-root "$NAV_DATA_ROOT/InternData")
export DATASET_PATH="${preview_dir:?}"
python data_preparation/data_check.py "${prep[@]}" --output-dir "$DATASET_PATH" \
  --recording InternData/gibson_d435i/Coffeen/episode_000000 \
  --recording r2r/17DRP5sb8fy/episode_000011 --recording rxr/17DRP5sb8fy/episode_000000
printf 'Source=%s\nPreview=%s\nFull dataset=%s\nExternal run root=%s\n' \
  "$source_manifest" "$preview_dir" "$coverage_dir" "$OUTPUT_ROOT"
```

This CPU check decodes all nine preview windows with the Edge data path. It compares every training frame pixel-for-pixel to the indexed frame from a separate chronological decode, checks the 10 FPS timing, and verifies the navigation text passed to the tokenizer. It saves one chronological RGB strip per source and prints the camera motion for the same source-frame indices. Read the strips left to right. Compare the relative translation and rotation under the source’s camera-to-world or world-to-camera convention with the direction visible in the images. The pose matrices are used for this inspection. The training inputs are RGB history and language.

```bash
python data_preparation/data_check.py --inspect-preview --output-dir "$DATASET_PATH" \
  --raw-dataset-root "$NAV_DATA_ROOT" --sft-toml "$coverage_recipe"

python -m pytest -q data_preparation/data_check_test.py \
  cosmos_framework/data/generator/local_datasets/navigation_coverage_test.py \
  cosmos_framework/data/generator/local_datasets/sft_dataset_caption_test.py
```

Set the batch for the preview and the full epoch in the same shell. The defaults use 16 windows per GPU on four H200s. Each GPU runs eight successive forward/backward passes per optimizer update, for a global batch of 512 windows. The per-GPU microbatch controls how many windows share a forward pass. Accumulation reuses memory across passes. To try another batch, set `NPROC_PER_NODE`, `NAV_MICROBATCH` or `NAV_GRAD_ACCUM` before this block.

```bash
gpus=${NPROC_PER_NODE:-4}
microbatch=${NAV_MICROBATCH:-16}
accum=${NAV_GRAD_ACCUM:-8}
nav_job="navigation_edge_10fps_coverage_dp${gpus}_mb${microbatch}_ga${accum}"

set_coverage_args() {
  local job_name=$1 windows global_batch steps warmup
  windows=$(python - "$DATASET_PATH/train/coverage.json" <<PY
import json
import sys

with open(sys.argv[1]) as report:
    print(json.load(report)["total_windows"])
PY
  ) || return 1
  if (( windows < 1 || gpus < 1 || microbatch < 1 || accum < 1 )); then
    echo "Window count, GPU count, microbatch size and accumulation must be positive." >&2
    return 1
  fi
  global_batch=$((gpus * microbatch * accum))
  steps=$(( (windows + global_batch - 1) / global_batch ))
  warmup=$((steps > 50 ? 50 : steps - 1))
  coverage_args=(
    --sft-toml="$coverage_recipe" --
    "job.name=$job_name" "job.wandb_mode=${NAV_WANDB_MODE:-online}"
    "dataloader_train.max_samples_per_batch=$microbatch" "trainer.grad_accum_iter=$accum"
    "trainer.steps_per_epoch=$steps" "trainer.max_iter=$steps"
    "scheduler.cycle_lengths=[$steps]" "scheduler.warm_up_steps=[$warmup]"
  )
  printf "%s windows, %s slots/update, %s updates, %s repeated slots\n" \
    "$windows" "$global_batch" "$steps" "$((steps * global_batch - windows))"
}
```

The nine-window preview repeats 503 slots to exercise a full 512-window update. Each invocation creates a fresh job directory so the trainer performs a forward pass, backward pass and optimizer step even when an earlier preview finished. Compare `DeviceMonitor/max_peak_gpu_mem_gb` across previews for peak tensor memory on the busiest GPU, or `DeviceMonitor/max_peak_gpu_mem_reserved_gb` for peak memory reserved by PyTorch. Both use GiB. W&B’s GPU system chart samples device memory periodically and can miss peaks between samples. If the preview runs out of memory, reduce `NAV_MICROBATCH`, rerun the batch settings block, then repeat the preview. [Device monitor](cosmos_framework/callbacks/device_monitor.py)

```bash
set -o pipefail
export DATASET_PATH="${preview_dir:?}"
mkdir -p "$OUTPUT_ROOT/cosmos3/sft" &&
  preview_path=$(mktemp -d "$OUTPUT_ROOT/cosmos3/sft/${nav_job}_preview_XXXXXXXX") &&
  set_coverage_args "${preview_path##*/}" &&
  coverage_args+=(trainer.callbacks.device_monitor.every_n=1 checkpoint.save_iter=1) &&
  python -m cosmos_framework.scripts.train --dryrun "${coverage_args[@]}" &&
  python -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
    -m cosmos_framework.scripts.train "${coverage_args[@]}" 2>&1 | tee "$preview_path/preview.log" &&
  cat "$preview_path/checkpoints/latest_checkpoint.txt"
```

### 7b. Prepare the full index and launch one epoch

Use the existing full index selected in section 7a, or build the JSONL, its binary byte-offset index and `train/coverage.json` from the source videos. The `interndata_captions` field records how many windows have full, partial or route-goal-only instruction coverage.

```bash
export DATASET_PATH="${coverage_dir:?}"
if [[ -z "${NAV_COVERAGE_DIR:-}" ]]; then
  python data_preparation/data_check.py "${prep[@]}" --output-dir "$DATASET_PATH"
fi
cat "$DATASET_PATH/train/coverage.json"
```

For this data-parallel recipe, one epoch takes `ceil(total_windows / (GPUs × windows_per_GPU_microbatch × grad_accum_iter))` optimizer updates. The launch derives the trainer horizon and cosine cycle from the index. For 1,522,810 windows, a global batch of 64 takes 23,794 updates. At 512, the epoch takes **2,975 updates**, with 390 repeated window slots in the final update. [Coverage recipe](examples/toml/sft_config/vision_sft_edge_navigation_coverage.toml) · [Coverage sampler](cosmos_framework/data/generator/local_datasets/navigation_coverage.py)

| Setting | Four-H200 full epoch |
| --- | --- |
| Conditioning | Each window draws I2V (one RGB history frame) or V2V (five history frames) with equal probability. Text dropout and T2V probability are zero. |
| Effective batch | 16 windows per rank × 4 data-parallel ranks × 8 accumulation steps = 512 window slots per optimizer update. |
| LR cycle | One cosine cycle over 2,975 updates, including 50 warmup updates. Peak LR `1e-4`. |
| Optimizer | AdamW, betas 0.9 and 0.95, epsilon `1e-6`, weight decay 0, gradient norm cap 0.1. |
| Recording | FSDP, BF16, seed 42. W&B records `train/loss` and `optim/lr` every update. |
| Checkpoints | Every 1,250 updates (640,000 window slots) and at the end of the epoch. |

```bash
set -o pipefail
export DATASET_PATH="${coverage_dir:?}" IMAGINAIRE_OUTPUT_ROOT="${OUTPUT_ROOT:?}"
set_coverage_args "$nav_job" &&
  python -m cosmos_framework.scripts.train --dryrun "${coverage_args[@]}" &&
  python -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
    -m cosmos_framework.scripts.train "${coverage_args[@]}" 2>&1 | tee -a "$OUTPUT_ROOT/${nav_job}.log"
```

Rank zero prints the W&B run URL. The full job name includes the GPU count, microbatch and accumulation so a change to any of them gets a separate checkpoint directory and W&B history. Each preview writes its own log under `$preview_path`. The full job directory holds the resolved config, W&B run ID and latest DCP marker. The expected final marker at global batch 512 is `iter_000002975`. [W&B initialization](cosmos_framework/utils/wandb_util.py)

```bash
job_dir="$OUTPUT_ROOT/cosmos3/sft/$nav_job"
cat "$job_dir/wandb_id.txt" "$job_dir/checkpoints/latest_checkpoint.txt"
printf "Resolved recipe: %s/config.yaml\n" "$job_dir"
```

For a fresh experiment, use the original Edge DCP and a new job directory. To **resume** a checkpoint, restore the original dataset and output paths, seed and batch settings, then set `nav_job` to the original job directory’s name before repeating the section 7b launch. For runs made with the older guide, that name is `navigation_edge_10fps_coverage`. The trainer restores the optimizer update, the loader converts it to a window offset, and W&B reuses the ID in `wandb_id.txt`. Section 6 can generate from the saved checkpoint.

### 7c. Benchmark throughput on four H200s

Use the full index from section 7b and the shell variables and `set_coverage_args` function from section 7a. This benchmark samples 6,144 indexed windows once so each configuration runs 12 optimizer updates at global batch 512. The sample includes videos from across the full index, with the same window IDs and sampler seed for all cases.

```bash
bench_dir=$(mktemp -d "$CODE_BASE/outputs/navigation_benchmark.XXXXXXXX") &&
  python - "${coverage_dir:?}/train/video_dataset_file.jsonl" "$bench_dir" <<'PY'
import json
import random
import struct
import sys
from pathlib import Path

import numpy as np

source = Path(sys.argv[1])
target = Path(sys.argv[2]) / "train"
manifest = target / source.name
offsets = np.memmap(source.with_suffix(".idx"), dtype="<u8", mode="r")
rows = sorted(random.Random(42).sample(range(len(offsets) - 1), 6144))

target.mkdir()
with source.open("rb") as src, manifest.open("wb") as dst, manifest.with_suffix(".idx").open("wb") as idx:
    for row in rows:
        start, end = int(offsets[row]), int(offsets[row + 1])
        src.seek(start)
        data = src.read(end - start)
        if len(data) != end - start or not data.endswith(b"\n"):
            raise ValueError(f"Invalid indexed row {row} in {source}")
        idx.write(struct.pack("<Q", dst.tell()))
        dst.write(data)
    idx.write(struct.pack("<Q", dst.tell()))

(target / "coverage.json").write_text(json.dumps({"total_windows": len(rows)}), encoding="utf-8")
PY
```

Define the runner and use the test commands individually. Each writes its console log, W&B run and final DCP into a fresh directory under `$OUTPUT_ROOT/cosmos3/sft`. Use a filesystem with room for one checkpoint per test.

```bash
run_coverage_benchmark() (
  set -o pipefail
  local microbatch=$1 accum=$2 workers=$3 ac_mode=$4 token_limit=$5
  local gpus=4 run_dir
  export DATASET_PATH="${bench_dir:?}" IMAGINAIRE_OUTPUT_ROOT="${OUTPUT_ROOT:?}"
  mkdir -p "$OUTPUT_ROOT/cosmos3/sft" || return 1
  run_dir=$(mktemp -d "$OUTPUT_ROOT/cosmos3/sft/nav_bench_mb${microbatch}_ga${accum}_w${workers}_${ac_mode}.XXXXXXXX") ||
    return 1
  set_coverage_args "${run_dir##*/}" || return 1
  coverage_args+=(
    "dataloader_train.num_workers=$workers"
    "dataloader_train.max_sequence_length=$token_limit"
    "model.config.activation_checkpointing.mode=$ac_mode"
    trainer.callbacks.iter_speed.hit_thres=3
    trainer.callbacks.device_monitor.every_n=12
    trainer.callbacks.device_monitor.log_memory_detail=false
  )
  python -m torch.distributed.run --standalone --nproc-per-node="$gpus" \
    -m cosmos_framework.scripts.train "${coverage_args[@]}" 2>&1 | tee "$run_dir/benchmark.log"
)
```

| Test | Command |
| --- | --- |
| Current settings | `run_coverage_benchmark 16 8 1 full 45056` |
| Two video-loading workers per GPU | `run_coverage_benchmark 16 8 2 full 45056` |
| Save activations and avoid recomputing them | `run_coverage_benchmark 16 8 2 none 45056` |
| Try 32 windows per GPU if the previous test has memory headroom | `run_coverage_benchmark 32 4 2 none 90112` |

If `none` exhausts GPU memory, try `selective` in the same command. If data loading still takes substantial time, test four workers per rank within the job's CPU allocation. The larger per-GPU batch uses a larger packing limit so the loader can fit all 32 windows. [Coverage packer](cosmos_framework/data/generator/local_datasets/navigation_coverage.py) · [Activation checkpointing modes](cosmos_framework/configs/toml_config/sft_config.py)

Compare W&B `timer/iter_speed` over updates 5–11. Divide 512 by the median seconds per update for windows per second across four GPUs. `timer/dataloader_train` measures average data-loading time per microbatch on the logging rank. `DeviceMonitor/max_peak_gpu_mem_reserved_gb` at update 12 reports the highest PyTorch reservation on any rank up to that update. Use the fastest stable configuration with room for larger batches of tokens in the full index and for allocations outside PyTorch. [Throughput logging](cosmos_framework/callbacks/iter_speed.py) · [Training timers](cosmos_framework/callbacks/wandb_log_base.py) · [Peak memory logging](cosmos_framework/callbacks/device_monitor.py)

For the full run, set `microbatch` and `accum` to the winning values. In section 7b, use a fresh `nav_job` and add the winning `dataloader_train.num_workers`, `dataloader_train.max_sequence_length`, and `model.config.activation_checkpointing.mode` overrides to `coverage_args` after `set_coverage_args` and before the dry run. All four tests keep the effective batch at 512, which gives 2,975 updates on the full index.


### 7d. Fine-tune Nano on the indexed navigation data

Use `examples/launch_sft_navi_nano.sh` from section 1’s training environment. The launcher uses the same 10 FPS windows and Wan2.2 VAE, with Nano’s generation-side optimizer settings. The full index defaults to `outputs/navigation_coverage`. Set `DATASET_PATH` to the directory containing `train/coverage.json` if you moved it. [Nano recipe](examples/toml/sft_config/vision_sft_nano_navigation_coverage.toml) · [Launcher](examples/launch_sft_navi_nano.sh)

If you used `hf download nvidia/Cosmos3-Nano` with its default cache, the launcher finds that snapshot and its tokenizer automatically. It converts the weights on CPU into `../cosmos_assets/checkpoints/Cosmos3-Nano-dcp`, alongside Edge. You can also set `BASE_CHECKPOINT_PATH` to a local snapshot or a training DCP containing `model/.metadata`. The empty assignment below clears any Edge path inherited from section 1.

```bash
BASE_CHECKPOINT_PATH= bash examples/launch_sft_navi_nano.sh --prepare-checkpoint

DATASET_PATH=outputs/navigation_preview BASE_CHECKPOINT_PATH= \
  bash examples/launch_sft_navi_nano.sh

DATASET_PATH=outputs/navigation_coverage BASE_CHECKPOINT_PATH= \
  bash examples/launch_sft_navi_nano.sh
```

To keep the camera's full field of view at its recorded pixel size, set `NAV_RESOLUTION=native` on the launch command. The decoder reads InternData at 480 × 272 and R2R/RxR at 640 × 480. Both sizes can share a packed batch. This uses the existing index. The default `256` profile uses the crops in section 3. Use the original resolution setting when resuming a run.

This example starts a new Nano run with 1,024 windows per update on four GPUs. Eight native windows per GPU fit the default packing budget even for 25-frame R2R/RxR clips with maximum-length captions. Use `--dry-run` to inspect the config before allocating GPUs.

```bash
NAV_RESOLUTION=native NAV_MICROBATCH=8 NAV_GRAD_ACCUM=32 NAV_WORKERS=4 \
  DATASET_PATH=outputs/navigation_coverage BASE_CHECKPOINT_PATH= \
  bash examples/launch_sft_navi_nano.sh
```

On four GPUs the defaults are two windows per GPU and eight accumulation passes. The 1,522,810-window index gives 64 window slots per optimizer update and 23,794 updates per epoch. The nine-window preview completes one update and records peak VRAM in W&B. Use `--help` for the batch, worker, learning-rate and W&B options, and `--dry-run` to check the resolved config on CPU.

### 7e. Train Nano to predict future video and camera trajectory together

At every training step the joint world-action model (WAM) sees the navigation instruction and five consecutive RGB observations ending at time `t`. At 10 FPS the observations cover `t−0.4 s … t`. It jointly predicts 24 RGB frames and 24 camera poses at `t+0.1 s … t+2.4 s`. Each 9D pose has three translation coordinates in metres and a 6D rotation, expressed in the camera frame at `t`. The 29 RGB frames form eight causal Wan VAE latents. The first two latents condition generation, the remaining six and all 24 action tokens receive supervision. Expert poses appear only as prediction targets. [Window decoder](cosmos_framework/data/generator/local_datasets/navigation_coverage.py) · [Sequence plan](cosmos_framework/data/generator/action/utils/transforms.py)

The reasoner's text-conditioning layers, generator and camera action head learn from the two flow-matching losses. On the released Nano this selects 14.55 billion parameters for optimization. The text output head and Wan VAE stay frozen. [Model and optimizer](cosmos_framework/configs/base/experiment/sft/vision_sft_nano.py)

The prepared index at `outputs/navigation_trajectory_history5_future24` contains **1,521,478 windows** (1,492,195 InternData, 4,068 R2R and 25,215 RxR). Each full window uses one recording at native resolution, 480 × 272 for InternData and 640 × 480 for VLN-CE. Windows advance by 24 samples, with a final end-aligned window when needed. Preparation excluded 6,895 VLN-CE recordings shorter than 29 sampled frames and 10,947 candidate windows with missing pose files. InternData sub-instructions are matched to the **future** interval in the original episode. VLN-CE uses its train route instruction. [Dataset preparation](data_preparation/prepare_navigation_trajectories.py)

To build the paired index on another machine, use the full recording manifest and raw pose tables. The section 1 variables identify the manifest, annotation roots and raw dataset.

```bash
.venv/bin/python -m data_preparation.prepare_navigation_trajectories \
  --source-manifest "$source_manifest" --raw-root "$NAV_DATA_ROOT" \
  --interndata-root "$NAV_BUNDLE/archive_rgb/InternData" --interndata-root "$NAV_DATA_ROOT/InternData" \
  --output-dir outputs/navigation_trajectory_history5_future24
```

To start a fresh run from the released Nano on one node with eight H200s, use the following command. The launcher resolves the cached Nano model and its action head. W&B records the run in project `cosmos3`, group `navigation_wam`. Eight windows per GPU and four accumulation passes give **256 windows per optimizer update and 5,944 updates per epoch**. The sampler repeats 186 windows to fill the final update. [Recipe](examples/toml/sft_config/navigation_wam_nano.toml) · [Launcher](examples/launch_sft_navi_nano_wam.sh)

```bash
NPROC_PER_NODE=8 NAV_MICROBATCH=8 NAV_GRAD_ACCUM=4 NAV_WORKERS=2 \
  DATASET_PATH=outputs/navigation_trajectory_history5_future24 BASE_CHECKPOINT_PATH= \
  NAV_WANDB_MODE=online bash examples/launch_sft_navi_nano_wam.sh
```

To initialize a new run from your previous video-only fine-tune, set `BASE_CHECKPOINT_PATH` to its `checkpoints/iter_*` directory containing `model/.metadata`. On the first launch the converter combines those backbone weights with the released Nano action head and writes a sibling directory ending in `-wam-dcp`. A DCP that already includes the action head can be used directly. To resume a joint run, set the same `IMAGINAIRE_OUTPUT_ROOT` and `NAV_JOB_NAME` with the original batch geometry. [Conversion](cosmos_framework/scripts/convert_model_to_dcp.py) · [Checkpoint loading](cosmos_framework/checkpoint/dcp.py)

Changing `NPROC_PER_NODE`, `NAV_MICROBATCH` or `NAV_GRAD_ACCUM` on the launch command recomputes the epoch and scheduler lengths. The TOML defaults (8 GPUs × 2 windows × 8 accumulation) give 11,887 updates per epoch. Append `--dry-run` to inspect the resolved settings. The default checkpoint cadence is every 5,000 optimizer updates plus the final update. Set `NAV_SAVE_EVERY` to change it. Use a fresh run name for this dataset. Resuming the old first-frame-only run would restore its optimizer step and sampler position.

Both losses have weight 1 by default, and the peak learning rate is `2e-5` for all trainable parameters. W&B records `train/loss` each update and the two-update averages `train@2_detail/flow_matching_loss_vision` and `train@2_detail/flow_matching_loss_action`. To change their relative weight, append e.g. `-- model.config.rectified_flow_training_config.action_loss_weight=0.5`. For trajectory decoding, use `domain_name=camera_pose`, the `backward_anchored` pose convention and the same `global_asinh` camera normalizer. [Flow-matching objectives](cosmos_framework/model/generator/omni_mot_model.py) · [Camera normalization](cosmos_framework/data/generator/action/utils/action_processing.py)

For windowed evaluation, pass a 10 FPS clip ending at the decision time. In the inference request set `model_mode="wam"`, `domain_name="camera_pose"`, `condition_frame_indexes_vision=[0,1]`, `condition_video_keep="last"`, `num_frames=29`, `action_chunk_size=24` and `fps=10`. Supply the structured navigation caption as `prompt` and set `format_prompt_as_json=false`. The loader takes the last five real observations, preserves their native resolution and decodes the 24 predicted poses with the training normalizer. Output action rows 0 and 23 give the poses at `t+0.1 s` and `t+2.4 s`, respectively. In the returned video, frames 0–4 correspond to the observed prefix and frames 5–28 to the forecast. [WAM input](cosmos_framework/inference/action.py) · [Inference dispatch](cosmos_framework/inference/inference.py)
