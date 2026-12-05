"""Prepare the InternData and VLN-CE training manifest for Cosmos3 vision SFT."""

import argparse
import errno
import json
import math
import os
import struct
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

TRAINING_SOURCES = ("InternData", "r2r", "rxr")
MAX_WINDOW_FRAMES = 25
OFFSET = struct.Struct("<Q")


def training_source(row: dict) -> str | None:
    name = row["uuid"].partition("/")[0]
    if name not in TRAINING_SOURCES:
        return None

    provenance = row.get("source", {})
    if provenance.get("dataset", name) != name:
        raise ValueError(f"Conflicting dataset labels for {row['uuid']}")
    if name in ("r2r", "rxr"):
        split = provenance.get("split")
        if split is None:
            if not provenance.get("train_matches"):
                raise ValueError(f"Missing VLN-CE train provenance for {row['uuid']}")
        elif split != "train":
            return None
    return name


def set_window_fps(row: dict, target_fps: int) -> None:
    source_fps = float(row["framerate"])
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError(f"Invalid source framerate {source_fps}")
    stride = round(source_fps / target_fps)
    if stride < 1 or not math.isclose(stride * target_fps, source_fps, rel_tol=1e-6):
        raise ValueError(f"Cannot sample {source_fps:g} FPS at {target_fps} FPS with an integer stride")

    for window in row["t2w_windows"]:
        start, end = window["start_frame"], window["end_frame"]
        if not 0 <= start <= end < row["nb_frames"]:
            raise ValueError(f"Window [{start}, {end}] exceeds the {row['nb_frames']} source frames")
        window["temporal_interval"] = stride
        caption = window.get("caption_json")
        if caption is not None:
            if isinstance(caption, str):
                caption = json.loads(caption)
            if not isinstance(caption, dict):
                raise ValueError("Expected caption_json to be an object")
            sampled_frames = 1 + (end - start) // stride
            caption["fps"] = target_fps
            caption["duration"] = f"{round(sampled_frames / target_fps)}s"
            window["caption_json"] = caption


def training_rows(
    source: Path, check_media: bool, target_fps: int | None, selected: set[str] | None = None
) -> Iterator[tuple[str, dict]]:
    if target_fps is not None and target_fps <= 0:
        raise ValueError("--target-fps must be positive")
    with source.open(encoding="utf-8") as rows:
        for line_number, line in enumerate(rows, start=1):
            try:
                row = json.loads(line)
                if selected and row["uuid"] not in selected:
                    continue
                name = training_source(row)
                if name is None:
                    continue
                if target_fps is not None:
                    set_window_fps(row, target_fps)
                reference = row["vision_path"]
                if not isinstance(reference, str) or not reference.strip():
                    raise ValueError("Expected a nonempty vision_path")
                if "://" not in reference:
                    media = (source.parent / reference).resolve()
                    if check_media and not media.is_file():
                        raise ValueError(f"Missing video for {row['uuid']}: {media}")
                    row["vision_path"] = str(media)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source}:{line_number}: {exc}") from exc
            yield name, row


def require_sources(counts: Counter[str], source: Path) -> None:
    missing = sorted(set(TRAINING_SOURCES) - counts.keys())
    if missing:
        raise ValueError(f"No training rows found for {', '.join(missing)} in {source}")


def prepare_manifest(
    source: Path, output_dir: Path, check_media: bool, target_fps: int | None = None
) -> tuple[Path, Counter[str]]:
    source = source.expanduser().absolute()
    target = output_dir.expanduser().absolute() / "train" / "video_dataset_file.jsonl"
    if source.resolve() == target.resolve():
        raise ValueError("Choose an output directory separate from the source bundle.")
    if (target.parent / "video_dataset_file.idx").exists():
        raise ValueError("Choose a separate directory for the pilot and indexed coverage manifests.")
    counts: Counter[str] = Counter()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        draft = Path(staging) / target.name
        with draft.open("w", encoding="utf-8") as out:
            for name, row in training_rows(source, check_media, target_fps):
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                counts[name] += 1
        require_sources(counts, source)
        draft.replace(target)
    return target, counts


def coverage_windows(n: int, stride: int) -> Iterator[tuple[int, int]]:
    """Tile n sampled observations, ending the final 4k+1 window at the last observation."""
    length = 1 + 4 * ((min(n, MAX_WINDOW_FRAMES) - 1) // 4)
    if length < 9:
        raise ValueError(f"V2V needs five history frames and a future latent. Found only {n} observations")
    for block in range(0, n, length):
        first = min(block, n - length)
        yield first * stride, (first + length - 1) * stride


@lru_cache(maxsize=4)
def scene_episodes(roots: tuple[Path, ...], domain: str, scene: str) -> dict[int, dict]:
    """Match the source builder's root precedence, including its partially recovered archives."""
    episodes = {}
    for root in roots:
        path = root / domain / scene / "meta" / "episodes.jsonl"
        if path.is_file():
            with path.open("rb") as records:
                for line in records:
                    try:
                        episode = json.loads(line)
                        episodes.setdefault(int(episode["episode_index"]), episode)
                    except (ValueError, KeyError):
                        continue  # An intact copy may be in the next root; required IDs are checked below.
    return episodes


def episode_instructions(episode: dict) -> tuple[list[tuple[int, int, str]], str]:
    steps = []
    goal = ""
    for task in episode.get("tasks", []):
        if not isinstance(task, dict):
            continue
        goal = (task.get("sum_instruction") or "").strip() or goal
        text = (task.get("sub_instruction") or "").strip()
        bounds = task.get("sub_indexes")
        if text and bounds:
            first, last = map(int, bounds)
            if first < 0 or first > last:
                raise ValueError(f"Invalid sub_indexes {bounds}")
            steps.append((first, last, text))
    return sorted(steps, key=lambda step: step[0]), goal


def window_instruction(
    steps: list[tuple[int, int, str]], goal: str, start: int, end: int
) -> tuple[str, str, str]:
    clauses = []
    next_frame = start
    gap = False
    for first, last, text in steps:
        if last < start or first > end:
            continue
        gap |= first > next_frame
        next_frame = max(next_frame, last + 1)
        clauses.append(text)
    if not clauses:
        if not goal:
            raise ValueError(f"No instruction for original episode frames [{start}, {end}]")
        return goal, "First-person navigation. The instruction describes the full route.", "route_goal_only"
    kind = "partial_sub_instruction" if gap or next_frame <= end else "sub_instruction"
    return " ".join(clauses), "First-person navigation.", kind


def fixed_windows(
    name: str,
    row: dict,
    roots: tuple[Path, ...],
    *,
    spans: Iterator[tuple[int, int]] | None = None,
    caption_start_offset: int = 0,
) -> Iterator[dict]:
    (parent,) = row["t2w_windows"]
    if (parent["start_frame"], parent["end_frame"]) != (0, row["nb_frames"] - 1):
        raise ValueError("Expected one window covering the entire prepared recording")
    stride = parent["temporal_interval"]
    if stride != (1 if name == "InternData" else 3):
        raise ValueError(f"Unexpected source FPS {row['framerate']} for {name}")
    if "://" in row["vision_path"]:
        raise ValueError("The indexed navigation recipe requires local media")
    source = row["source"]
    offset = source["start_frame"]
    if offset < 0 or source["end_frame"] - offset + 1 != row["nb_frames"]:
        raise ValueError("Provenance span differs from the prepared recording length")
    caption = parent["caption_json"]
    if name == "InternData":
        episodes = scene_episodes(roots, source["domain"], source["scene"])
        episode_id = int(source["local_episode"])
        if episode_id not in episodes:
            raise ValueError(f"Missing raw episode {episode_id} under {source['domain']}/{source['scene']}/meta")
        steps, goal = episode_instructions(episodes[episode_id])
        if not goal:
            # The source builder stores the original goal in context when splitting a long recording.
            goal = caption["context"].partition("Overall route instruction: ")[2] or caption["temporal_caption"]

    if spans is None:
        spans = coverage_windows(1 + (row["nb_frames"] - 1) // stride, stride)
    for start, end in spans:
        text, context, kind = caption["temporal_caption"], caption["context"], "route_goal"
        if name == "InternData":
            text, context, kind = window_instruction(steps, goal, offset + start + caption_start_offset, offset + end)
        length = 1 + (end - start) // stride
        yield {
            "start_frame": start,
            "end_frame": end,
            "temporal_interval": stride,
            "caption": text,
            "caption_json": {
                **caption,
                "temporal_caption": text,
                "context": context,
                "duration": f"{length // 10}s",
                "fps": 10,
            },
            "instruction_source": kind,
        }


def write_coverage_bundle(
    source: Path,
    output_dir: Path,
    check_media: bool,
    roots: tuple[Path, ...],
    selected: set[str] | None = None,
) -> Path:
    """Publish a JSONL, its byte-offset index (including EOF), and the coverage counts together."""
    source = source.expanduser().absolute()
    output_dir = output_dir.expanduser().absolute()
    target = output_dir / "train"
    if target.exists():
        raise ValueError(f"Use a fresh --output-dir for full coverage. {target} already exists")
    roots = tuple(root.expanduser().resolve() for root in roots)
    recordings, frames, windows, captions = (Counter() for _ in range(4))
    seen = set()
    output_dir.mkdir(parents=True, exist_ok=True)
    # NFS can keep entries in a failed staging directory briefly. A cleanup
    # failure must not replace the original write or annotation error.
    with TemporaryDirectory(dir=output_dir, ignore_cleanup_errors=True) as staging:
        draft = Path(staging) / "train"
        draft.mkdir()
        with (
            (draft / "video_dataset_file.jsonl").open("wb") as out,
            (draft / "video_dataset_file.idx").open("wb") as idx,
            (draft / "coverage.json").open("w", encoding="utf-8") as summary,
        ):
            for name, row in training_rows(source, check_media, 10, selected):
                uid = row["uuid"]
                try:
                    if uid in seen:
                        raise ValueError("Duplicate parent UUID")
                    seen.add(uid)
                    row["source"].setdefault("dataset", name)
                    recordings[name] += 1
                    stride = row["t2w_windows"][0]["temporal_interval"]
                    frames[name] += len(range(0, row["nb_frames"], stride))
                    for number, window in enumerate(fixed_windows(name, row, roots)):
                        if name == "InternData":
                            captions[window["instruction_source"]] += 1
                        entry = {**row, "uuid": f"{uid}/w{number:04d}", "t2w_windows": [window]}
                        idx.write(OFFSET.pack(out.tell()))
                        out.write((json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
                        windows[name] += 1
                except (IndexError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{source}, recording {uid}: {exc}") from exc
            idx.write(OFFSET.pack(out.tell()))
            require_sources(recordings, source)
            if selected and selected - seen:
                raise ValueError(f"Training recordings missing from {source}: {sorted(selected - seen)}")
            report = dict(
                recordings=recordings,
                timeline_frames=frames,
                windows=windows,
                total_windows=sum(windows.values()),
                interndata_captions=captions,
                fps=10,
                max_window_frames=MAX_WINDOW_FRAMES,
            )
            json.dump(report, summary, indent=2)
            summary.write("\n")
            # Surface delayed filesystem write errors before publishing the bundle.
            for stream in (out, idx, summary):
                stream.flush()
                os.fsync(stream.fileno())
        draft.rename(target)
    return target / "coverage.json"


def preview_reference_frames(row: dict, height: int, width: int):
    """Decode the parent chronologically without applying any manifest frame selection."""
    import numpy as np

    from cosmos_framework.data.generator.local_datasets.helper import ffmpeg_decode_video

    scale = max(width / row["width"], height / row["height"])
    h, w = round(row["height"] * scale), round(row["width"] * scale)
    y, x = round((h - height) / 2), round((w - width) / 2)
    frames = ffmpeg_decode_video(row["vision_path"], scale_hw=(h, w), num_threads=2)
    return np.stack([frame[y : y + height, x : x + width] for frame in frames])


def preview_camera_motion(raw_root: Path, source: dict, frames: range, times: list[int]) -> None:
    import numpy as np
    import pyarrow.parquet as pq

    name = source["dataset"]
    folder = raw_root / "InternData" / source["domain"] if name == "InternData" else raw_root / "vln_ce" / name
    scene = folder / source["scene"]
    key = "observation.camera_extrinsic" if name == "InternData" else "pose.125cm_0deg"
    episode = source["local_episode"]
    info = json.loads((scene / "meta/info.json").read_text(encoding="utf-8"))
    path = scene / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
    poses = pq.read_table(path, columns=[key]).column(0)
    if source["end_frame"] >= len(poses):
        raise ValueError(f"Pose table is shorter than the recording in {path}")
    first = np.asarray(poses[source["start_frame"] + frames[0]].as_py()).reshape(4, 4)
    for t in times:
        j = source["start_frame"] + frames[t]
        pose = np.asarray(poses[j].as_py()).reshape(4, 4)
        if not np.isfinite(pose).all():
            raise ValueError(f"Nonfinite camera matrix at {path}, frame {j}")
        print(f"{name}, {t / 10:.1f} s, raw frame {j}. Camera motion relative to first observation")
        print("If poses are camera-to-world", np.linalg.solve(first, pose)[:3])
        print("If poses are world-to-camera", (first @ np.linalg.inv(pose))[:3])


def inspect_preview(dataset_dir: Path, raw_root: Path, recipe: Path) -> None:
    """Exercise the real training decoder on a preview with one recording from each source."""
    import numpy as np
    from PIL import Image

    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml
    from cosmos_framework.utils.lazy_config import instantiate

    dataset_dir = dataset_dir.expanduser().resolve()
    report = json.loads((dataset_dir / "train/coverage.json").read_text(encoding="utf-8"))
    if report["recordings"] != dict.fromkeys(TRAINING_SOURCES, 1):
        raise ValueError("--inspect-preview expects one InternData, one R2R and one RxR recording")
    os.environ["DATASET_PATH"] = str(dataset_dir)
    dataset = instantiate(load_experiment_from_toml(str(recipe)).dataloader_train).dataset
    seen = {}
    expected = {}
    reference = {}
    with dataset.manifest.open(encoding="utf-8") as rows:
        for index, row in enumerate(map(json.loads, rows)):
            sample = dataset[index]
            (window,) = row["t2w_windows"]
            source = row["source"]
            name = source["dataset"]
            stride = 1 if name == "InternData" else 3
            ids = range(window["start_frame"], window["end_frame"] + 1, stride)
            pixels = sample["video"].permute(1, 2, 3, 0).numpy()
            if (
                sample["num_frames"] != len(ids)
                or not math.isclose(sample["conditioning_fps"], 10, rel_tol=1e-6)
                or json.loads(sample["ai_caption"])["temporal_caption"] != window["caption_json"]["temporal_caption"]
                or len(sample["text_token_ids"]) == 0
            ):
                raise ValueError(f"Preview timing or training prompt disagrees with {row['uuid']}")
            print(row["uuid"], ids[0], ids[-1], window["instruction_source"], window["caption"])
            if name not in seen:
                seen[name] = set()
                expected[name] = set(range(0, row["nb_frames"], stride))
                reference[name] = preview_reference_frames(row, *pixels.shape[1:3])
                if len(reference[name]) != row["nb_frames"]:
                    raise ValueError(f"Decoded parent length disagrees with {row['uuid']}")
                times = list(range(0, len(ids), 5))
                strip = dataset.manifest.parent / f"{name}-frames.png"
                Image.fromarray(np.concatenate(pixels[times], axis=1)).save(strip)
                print(strip)
                preview_camera_motion(raw_root, source, ids, times)
            if not np.array_equal(pixels, reference[name][list(ids)]):
                raise ValueError(f"Training pixels differ from chronological source frames in {row['uuid']}")
            seen[name].update(ids)
    if seen != expected or {name: len(ids) for name, ids in seen.items()} != report["timeline_frames"]:
        raise ValueError("Preview missed timeline frames")
    print(f"Accepted {len(dataset)} windows at 10 FPS. Observations by source: {report['timeline_frames']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, help="Prepared navigation training JSONL")
    parser.add_argument("--output-dir", type=Path, required=True, help="Dataset root to use as DATASET_PATH")
    parser.add_argument("--check-media", action="store_true", help="Check that each selected local video exists")
    parser.add_argument(
        "--target-fps", type=int, help="Sample all windows at this FPS using an exact source-frame stride"
    )
    parser.add_argument(
        "--full-coverage", action="store_true", help="Index all 10 FPS windows and localize InternData instructions"
    )
    parser.add_argument(
        "--interndata-root", type=Path, action="append", help="InternData annotation root, in lookup order (repeatable)"
    )
    parser.add_argument("--recording", action="append", help="Limit the coverage preflight to these parent UUIDs")
    parser.add_argument("--inspect-preview", action="store_true", help="Decode an existing three-recording coverage preview")
    parser.add_argument("--raw-dataset-root", type=Path, help="Parent of InternData and vln_ce for the pose preview")
    parser.add_argument(
        "--sft-toml",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples/toml/sft_config/vision_sft_edge_navigation_coverage.toml",
        help="Edge coverage recipe for the preview decoder",
    )
    args = parser.parse_args()

    try:
        if args.inspect_preview:
            if args.raw_dataset_root is None:
                parser.error("--inspect-preview requires --raw-dataset-root")
            inspect_preview(args.output_dir, args.raw_dataset_root.expanduser(), args.sft_toml)
            return
        if args.source_manifest is None:
            parser.error("preparation requires --source-manifest")
        if args.full_coverage:
            if args.target_fps not in (None, 10) or not args.interndata_root:
                parser.error("--full-coverage requires --interndata-root and uses 10 FPS")
            report = write_coverage_bundle(
                args.source_manifest,
                args.output_dir,
                args.check_media,
                tuple(args.interndata_root),
                set(args.recording or []),
            )
            print(report)
            print(report.read_text(encoding="utf-8"))
            return
        if args.interndata_root or args.recording:
            parser.error("--interndata-root and --recording are used with --full-coverage")
        target, counts = prepare_manifest(args.source_manifest, args.output_dir, args.check_media, args.target_fps)
    except (OSError, ValueError) as exc:
        if args.full_coverage and isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
            parser.exit(
                1,
                f"{exc}\nCoverage destination: {args.output_dir}\n"
                "Retry with --output-dir on a filesystem with available space and quota.\n",
            )
        parser.exit(1, f"{exc}\n")
    print(target)
    for name in TRAINING_SOURCES:
        print(f"{name}: {counts[name]:,}")
    print(f"Total training clips: {sum(counts.values()):,}")


if __name__ == "__main__":
    main()
