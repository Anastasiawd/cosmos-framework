# Cosmos3-Edge navigation fine-tuning

Use `~/codes/cosmos-framework` for code and the training manifest. Store checkpoints under `/home_sairpro/csevolunt/dongzhih/checkpoints/cosmos3-edge-navi/`. The training sources are InternData and the R2R and RxR train splits from VLN-CE. Reserve OmniNavBench for zero-shot evaluation.

For **one complete pass over every frame on the 10 FPS timeline**, run section 1 and then [section 7](#7-train-one-complete-10-fps-epoch) in the same Bash shell. Section 7 includes a three-recording preflight. Sections 2–5 describe the separate 500-update random-crop pilot. Both recipes train one checkpoint for image-to-video and video-to-video. Section 6 generates a 25-frame rollout including the supplied observations.

## 1. Select the workspace and existing assets

The second checkout supplies the installed environment, prepared source manifest, original Cosmos3-Edge DCP, and Wan VAE. Use the original Edge weights for this run. The earlier three-scene pilot included OmniNavBench in its training manifest.

```bash
cd ~/codes/cosmos-framework || cd /home/csevolunt/dongzhih/codes/cosmos-framework
export COSMOS_ASSETS=/home_sairpro/csevolunt/dongzhih/cosmos_assets/
export NAV_BUNDLE="$COSMOS_ASSETS/examples/data/navigation_sft"
source_manifest="$PWD/outputs/navi_data/train/video_dataset_file.jsonl"
if [[ ! -s "$source_manifest" ]]; then
  source_manifest="$NAV_BUNDLE/train/video_dataset_file.jsonl"
fi
export DATASET_PATH="$PWD/outputs/navi_data_10fps"
export BASE_CHECKPOINT_PATH="$COSMOS_ASSETS/checkpoints/Cosmos3-Edge"
export WAN_VAE_PATH="$COSMOS_ASSETS/checkpoints/wan22_vae/Wan2.2_VAE.pth"
export PATH="$NAV_BUNDLE/bin:$COSMOS_ASSETS/.venv/bin:$PATH"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export IMAGINAIRE_HF_CLI_ENVIRONMENT="$COSMOS_ASSETS/checkpoints/.hf-cli"
export HF_HUB_CACHE=/home_sairpro/csevolunt/dongzhih/.cache/huggingface/hub
export HF_HUB_OFFLINE=1 AWS_EC2_METADATA_DISABLED=true TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
```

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
  trainer.callbacks.wandb.log_train_loss_to_console=true
  dataloader_train.max_samples_per_batch=1
  dataloader_train.dataloader.num_workers=1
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
torchrun --standalone --nproc-per-node=1 -m cosmos_framework.scripts.train \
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
torchrun --standalone --nproc-per-node="${NPROC_PER_NODE:-1}" -m cosmos_framework.scripts.train \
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
  torchrun --standalone --nproc-per-node=1 -m cosmos_framework.scripts.inference \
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

Run section 1 first. These commands create a small index and an external run directory. Keep the four printed paths for the later steps and for resuming.

```bash
export NAV_DATA_ROOT=/home_sairpro/csevolunt/dongzhih/dataset
checkpoint_root=/home_sairpro/csevolunt/dongzhih/checkpoints/cosmos3-edge-navi
mkdir -p "$checkpoint_root" "$PWD/outputs"
OUTPUT_ROOT=$(mktemp -d "$checkpoint_root/coverage-10fps.XXXXXXXX")
export OUTPUT_ROOT IMAGINAIRE_OUTPUT_ROOT="${OUTPUT_ROOT:?}"
preview_dir=$(mktemp -d "$PWD/outputs/navigation_preview.XXXXXXXX")
coverage_dir=$(mktemp -d "$PWD/outputs/navigation_coverage.XXXXXXXX")
coverage_recipe=examples/toml/sft_config/vision_sft_edge_navigation_coverage.toml
nav_job=navigation_edge_10fps_coverage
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

To verify the GPU training path on this preview, the nine windows fill five optimizer updates on one GPU with accumulation two. The tenth slot repeats one window. Use a separate job name and a five-update learning-rate cycle for this small run. This block writes its checkpoints under the external run root.

```bash
set -o pipefail
preview_args=(--sft-toml="$coverage_recipe" -- "job.name=${nav_job}_preview"
              trainer.steps_per_epoch=5 trainer.max_iter=5
              'scheduler.cycle_lengths=[5]' 'scheduler.warm_up_steps=[1]' 'scheduler.f_start=[0.02]'
              checkpoint.save_iter=5)
python -m cosmos_framework.scripts.train --dryrun "${preview_args[@]}" &&
  torchrun --standalone --nproc-per-node=1 -m cosmos_framework.scripts.train \
    "${preview_args[@]}" 2>&1 | tee "$OUTPUT_ROOT/preview.log"
cat "$OUTPUT_ROOT/cosmos3/sft/${nav_job}_preview/checkpoints/latest_checkpoint.txt"
```

### 7b. Prepare the full index and launch one epoch

After the preview, generate the full JSONL, its binary byte-offset index, and `train/coverage.json` in the fresh full dataset directory. This references the existing videos. Read `interndata_captions` to see exactly how many windows received full, partial, or route-goal-only instruction coverage.

```bash
export DATASET_PATH="${coverage_dir:?}"
python data_preparation/data_check.py "${prep[@]}" --output-dir "$DATASET_PATH"
cat "$DATASET_PATH/train/coverage.json"
```

The table shows the one-GPU TOML defaults. The launch below calculates steps from the **actual** window count and number of data-parallel GPUs. For this recipe one epoch takes `ceil(windows / (GPUs × accumulation))` updates. With eight GPUs and accumulation two, that gives 95,176 updates and six repeated window slots in the final update. [Navigation TOML](examples/toml/sft_config/vision_sft_edge_navigation_coverage.toml) · [Trainer horizon](cosmos_framework/trainer/__init__.py)

| Setting | One-GPU full epoch |
| --- | --- |
| Conditioning | Independent draw per window, 50% I2V (1 RGB history frame), 50% V2V (5 RGB history frames), 0% T2V. Text dropout 0. |
| Batch | One window per rank per microbatch, two accumulation microbatches per optimizer update. |
| Training length | One epoch, 761,405 optimizer updates. |
| LR cycle | One cosine cycle of 761,405 updates including 50 linear warmup updates. Base LR `1e-4`, multipliers 0 → 1 → 0. |
| Optimizer | AdamW, betas 0.9 and 0.95, epsilon `1e-6`, weight decay 0, gradient norm cap 0.1. |
| Runtime and saves | FSDP, BF16, seed 42, log every update. Save every 10,000 updates and at the end. |

```bash
set -o pipefail
export DATASET_PATH="${coverage_dir:?}" IMAGINAIRE_OUTPUT_ROOT="${OUTPUT_ROOT:?}"
gpus=${NPROC_PER_NODE:-1}    # Single node, one data-parallel rank per allocated GPU
accum=2
steps=$(python - "$DATASET_PATH/train/coverage.json" "$gpus" "$accum" <<'PY'
import json
import sys

with open(sys.argv[1]) as report:
    windows = json.load(report)["total_windows"]
global_batch = int(sys.argv[2]) * int(sys.argv[3])
print((windows + global_batch - 1) // global_batch)
PY
)
full_args=(--sft-toml="$coverage_recipe" -- "job.name=$nav_job" "trainer.grad_accum_iter=$accum"
           "trainer.steps_per_epoch=${steps:?}" "trainer.max_iter=$steps" "scheduler.cycle_lengths=[$steps]")
python -m cosmos_framework.scripts.train --dryrun "${full_args[@]}" &&
  torchrun --standalone --nproc-per-node="$gpus" -m cosmos_framework.scripts.train \
    "${full_args[@]}" 2>&1 | tee -a "$OUTPUT_ROOT/coverage.log"
job_dir="$OUTPUT_ROOT/cosmos3/sft/$nav_job"
cat "$job_dir/checkpoints/latest_checkpoint.txt"
printf 'Resolved recipe: %s/config.yaml\n' "$job_dir"
```

For the audited one-GPU run, the final marker is `iter_000761405`. For eight GPUs it is `iter_000095176`. To resume, restore the printed full dataset and external run directories, the same job name, seed, GPU count and accumulation. Repeat the last block with the same index. The trainer restores the completed update count and the sampler seeks past the corresponding windows before any worker starts prefetching. Section 6 can then generate from this run.
