r"""Convert 1126-style ALOHA episode directories to LeRobot v2.1.

Inspect the source without converting it:
uv run --project visual_prompt/data --no-sync python \
  visual_prompt/data/convert_aloha_pick_place.py --input-dir /path/to/1126 --inspect

Render SAM3 prompts for one episode to a side-by-side debug video without
keeping a dataset. Prompt mode detects only on the first frame and tracks the
selected instances afterward. Describe objects visible in that first frame:
uv run --project visual_prompt/data --no-sync python \
  visual_prompt/data/convert_aloha_pick_place.py \
  --input-dir /path/to/1126 --episode-index 0 \
  --task "Pick up the object and place it in the target area" \
  --prompt-profile object_plus_target --selection-mode prompt \
  --object-query "small wooden cube" --goal-query "object" \
  --debug-video /path/to/episode0_before_after.mp4

Convert without visual prompts:
export HF_LEROBOT_HOME=/path/to/lerobot
uv run --project visual_prompt/data --no-sync python \
  visual_prompt/data/convert_aloha_pick_place.py --input-dir /path/to/1126 \
  --repo-id owner/pi05_aloha_pick_place_30_v21 \
  --fps 30 --task "Pick up the object and place it in the target area" \
  --prompt-profile none --preview-video /path/to/preview.mp4

Convert with gripper-event selection and visual prompts:
uv run --project visual_prompt/data --no-sync python \
  visual_prompt/data/convert_aloha_pick_place.py --input-dir /path/to/1126 \
  --repo-id owner/pi05_visualprompt_aloha_pick_place_30_v21 \
  --fps 30 --task "Pick up the object and place it in the target area" \
  --prompt-profile object_plus_target \
  --object-query "object" --goal-query "placement area" --preview-video /path/to/preview.mp4

Use explicit SAM3 descriptions instead of gripper-event selection:
uv run --project visual_prompt/data --no-sync python \
  visual_prompt/data/convert_aloha_pick_place.py --input-dir /path/to/1126 \
  --repo-id owner/pi05_visualprompt_aloha_pick_place_30_v21 \
  --fps 30 --task "Place the red cube in the blue bowl" \
  --selection-mode prompt --object-query "red cube" --goal-query "blue bowl" \
  --prompt-profile object_plus_target

The gripper mode uses open/close events to choose grasp and release frames. SAM3
segments the gripper, object candidates, and goal candidates on those frames;
the candidate nearest the gripper becomes the anchor for per-frame selection.

The 1126 recording stores raw gripper positions. Keep the raw values in the
dataset and set LeRobotAlohaDataConfig(adapt_to_pi=False) when training on it.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

# Direct execution adds only visual_prompt/data to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from PIL import Image
from PIL import ImageDraw
from tqdm.auto import tqdm

from visual_prompt.core import FrameContext
from visual_prompt.core import PickPlacePromptConfig
from visual_prompt.core import Target
from visual_prompt.core import VisualPromptGenerator
from visual_prompt.core.perception import Sam3TargetLocator

EPISODE_NAME = re.compile(r"episode(\d+)")
CAMERA_NAMES = {"front": "cam_high", "left": "cam_left", "right": "cam_right"}
DEFAULT_CAMERAS = tuple(CAMERA_NAMES.values())
ARM_SLICES = {"left": slice(0, 7), "right": slice(7, 14), "both": slice(None)}
GRIPPER_INDICES = {"left": 6, "right": 13}
DEFAULT_SAM3_CHECKPOINT = Path("/inspire/hdd/project/robot-dna/czxs26220295/zehao/tools/foundation_model/sam3")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing episode0/, episode1/, ...")
    parser.add_argument("--inspect", action="store_true", help="Print source schema without writing a dataset")
    parser.add_argument("--output-root", type=Path, help="Parent of owner/dataset; defaults to $HF_LEROBOT_HOME")
    parser.add_argument("--repo-id", help="LeRobot owner/dataset name; count original recordings in its name")
    parser.add_argument("--fps", type=int, help="Capture FPS; 1126 camera timestamps are approximately 30 Hz")
    parser.add_argument("--task", help="Language instruction stored in every output frame")
    parser.add_argument(
        "--arm",
        choices=("both", "right", "left"),
        default="both",
        help="Select 14-D bimanual or 7-D single-arm state/action (left then right)",
    )
    parser.add_argument("--prompt-arm", choices=("right", "left"), default="right")
    parser.add_argument(
        "--prompt-profile",
        choices=("none", "object_only", "object_plus_target", "trajectory"),
        default="none",
    )
    parser.add_argument("--selection-mode", choices=("gripper", "prompt"), default="gripper")
    parser.add_argument("--object-query", help="SAM3 object text; defaults to 'object' in gripper mode")
    parser.add_argument("--goal-query", help="SAM3 placement text; defaults to 'placement area' in gripper mode")
    parser.add_argument(
        "--gripper-query", default="{arm} robot gripper", help="SAM3 query template for active gripper in gripper mode"
    )
    parser.add_argument("--sam3-checkpoint", type=Path, default=DEFAULT_SAM3_CHECKPOINT)
    parser.add_argument("--sam3-device", default="cuda")
    parser.add_argument("--sam3-score-threshold", type=float, default=0.5)
    parser.add_argument("--sam3-mask-threshold", type=float, default=0.5)
    parser.add_argument("--sam3-input-size", type=int, default=448, help="SAM3 image side; must be a multiple of 14")
    parser.add_argument("--prompt-cameras", nargs="+", default=list(DEFAULT_CAMERAS))
    parser.add_argument("--episode-index", type=int, help="Convert only this raw episode index")
    parser.add_argument("--open-is-large", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-gripper-range", type=float, default=0.005)
    parser.add_argument("--event-margin-frames", type=int, default=2)
    parser.add_argument(
        "--lift-px", type=float, default=80.0, help="Image-space lift height for the heuristic trajectory profile"
    )
    parser.add_argument("--max-episodes", type=int, help="Debug limit; naming still uses the raw recording count")
    parser.add_argument("--preview-video", type=Path, help="Original/processed video with one row per camera")
    parser.add_argument(
        "--debug-video", type=Path, help="Render all cameras of one episode to a before/after MP4; retain no dataset"
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def episode_members(input_dir: Path) -> list[tuple[int, Path]]:
    episodes: list[tuple[int, Path]] = []
    directories = (input_dir,) if EPISODE_NAME.fullmatch(input_dir.name) else input_dir.iterdir()
    for directory in directories:
        match = EPISODE_NAME.fullmatch(directory.name)
        if match and directory.is_dir():
            hdf5 = directory / f"{directory.name}.hdf5"
            if not hdf5.is_file():
                raise FileNotFoundError(hdf5)
            episodes.append((int(match.group(1)), hdf5))
    episodes.sort(key=lambda item: item[0])
    if not episodes:
        raise ValueError(f"{input_dir} contains no episodeN/episodeN.hdf5 recordings")
    indices = [number for number, _ in episodes]
    if len(indices) != len(set(indices)):
        raise ValueError("Archive contains duplicate episode indices")
    return episodes


def open_episode(path: Path):
    """Open the HDF5 recording within an episode directory."""
    import h5py

    return h5py.File(path, "r")


def inspect_archive(episodes: list[tuple[int, Path]]) -> None:
    with open_episode(episodes[0][1]) as episode:
        cameras = list(episode["camera/color"])
        details = {
            "raw_episodes": len(episodes),
            "episode_indices": [number for number, _ in episodes],
            "sample_frames": len(episode["timestamp"]),
            "master_left_shape": list(episode["arm/jointStatePosition/masterLeft"].shape),
            "puppet_left_shape": list(episode["arm/jointStatePosition/puppetLeft"].shape),
            "cameras": cameras,
            "image_storage": "relative JPEG paths in camera/color/*",
            "median_fps": round(1 / float(np.median(np.diff(episode["timestamp"][:]))), 3),
        }
        print(json.dumps(details, indent=2, default=str))


def gripper_events(
    state: np.ndarray,
    arm: str,
    *,
    open_is_large: bool,
    min_range: float,
    margin: int,
) -> tuple[str, int, int]:
    """Find the first closed interval followed by release on the selected arm."""
    if arm not in GRIPPER_INDICES or state.ndim != 2 or state.shape[1] <= GRIPPER_INDICES[arm]:
        raise ValueError(f"Selected arm {arm!r} is invalid for state shape {state.shape}")
    values = state[:, GRIPPER_INDICES[arm]]
    signal_range = float(np.ptp(values))
    if signal_range < min_range:
        raise ValueError(f"No {arm} gripper open/close signal: range={signal_range}; use --selection-mode prompt")
    threshold = 0.5 * (float(values.min()) + float(values.max()))
    opened = values >= threshold if open_is_large else values <= threshold
    closes = np.flatnonzero(opened[:-1] & ~opened[1:]) + 1
    if not len(closes):
        raise ValueError("No gripper closing transition; use --selection-mode prompt")
    for close in closes:
        releases = np.flatnonzero(~opened[close:-1] & opened[close + 1 :]) + close + 1
        if len(releases):
            grasp_frame = max(0, int(close) - margin)
            release_frame = min(len(values) - 1, int(releases[0]) + margin)
            return arm, grasp_frame, release_frame
    raise ValueError("No gripper release after closing; use --selection-mode prompt")


def _nearest(candidates: tuple[Target, ...], point: tuple[float, float], label: str) -> Target:
    if not candidates:
        raise ValueError(f"SAM3 found no {label}")
    return min(candidates, key=lambda target: float(np.linalg.norm(np.asarray(target.center_xy) - point)))


def _largest(candidates: tuple[Target, ...], label: str) -> Target:
    if not candidates:
        raise ValueError(f"SAM3 found no {label}")
    return max(candidates, key=lambda target: int(np.count_nonzero(target.mask)))


def _interpolate_targets(anchors: dict[int, Target], count: int, label: str) -> list[Target]:
    if not anchors:
        raise ValueError(f"SAM3 found no {label} in the episode")
    keys = sorted(anchors)
    result = []
    for index in range(count):
        left = max((key for key in keys if key <= index), default=keys[0])
        right = min((key for key in keys if key >= index), default=keys[-1])
        start, end = anchors[left], anchors[right]
        ratio = 0.0 if left == right else (index - left) / (right - left)
        center = tuple(float(a + (b - a) * ratio) for a, b in zip(start.center_xy, end.center_xy, strict=True))
        result.append(
            Target(
                center_xy=center,
                axis_xy=start.axis_xy,
                length_px=start.length_px + (end.length_px - start.length_px) * ratio,
                width_px=start.width_px + (end.width_px - start.width_px) * ratio,
            )
        )
    return result


def _detect_prompt_tracks(
    episode: Any,
    image_root: Path,
    camera: str,
    count: int,
    locator: Sam3TargetLocator,
    object_query: str,
    goal_query: str | None,
) -> tuple[list[Target], list[Target] | None]:
    """Detect on the first frame, then track the selected instances through the episode."""
    images = episode[f"camera/color/{_source_camera(camera)}"]
    frames = [_decode_rgb(images, index, image_root) for index in range(count)]
    object_start = _largest(locator.locate_instances(frames[0], object_query), "object at episode start")
    goal_start = _largest(locator.locate_instances(frames[0], goal_query), "goal at episode start") if goal_query else None
    seeds = (object_start,) if goal_start is None else (object_start, goal_start)
    tracked = locator.track_targets(frames, seeds, description=f"Tracking {camera}")
    object_track = []
    last_object = object_start
    for frame in tracked:
        last_object = frame[0] or last_object
        object_track.append(last_object)
    goal_track = None
    if goal_start is not None:
        goal_track = []
        last_goal = goal_start
        for frame in tracked:
            last_goal = frame[1] or last_goal
            goal_track.append(last_goal)
    return object_track, goal_track


def _source_camera(name: str) -> str:
    return next(source for source, output in CAMERA_NAMES.items() if output == name)


def _decode_rgb(dataset: Any, index: int, image_root: Path) -> np.ndarray:
    value = dataset[index]
    relative = value.decode() if isinstance(value, bytes) else str(value)
    image_path = (image_root / relative).resolve()
    if not image_path.is_relative_to(image_root.resolve()) or not image_path.is_file():
        raise FileNotFoundError(f"Missing image referenced by HDF5: {image_path}")
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"))
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected HWC RGB image, got {image.shape}")
    return image.copy()


def _validate_episode(episode: Any, image_root: Path, cameras: tuple[str, ...], shape: tuple[int, int, int]) -> int:
    required = (
        "timestamp",
        *(f"arm/jointStatePosition/{role}{arm}" for role in ("master", "puppet") for arm in ("Left", "Right")),
        *(f"camera/color/{_source_camera(camera)}" for camera in cameras),
    )
    missing = [key for key in required if key not in episode]
    if missing:
        raise ValueError(f"Missing HDF5 fields: {missing}")
    length = len(episode["timestamp"])
    if length < 2 or any(episode[key].shape != (length, 7) for key in required[1:5]):
        raise ValueError("Expected aligned nonempty (frames, 7) master/puppet joint positions")
    if any(len(episode[f"camera/color/{_source_camera(camera)}"]) != length for camera in cameras):
        raise ValueError("Camera frame count differs from action frame count")
    for camera in cameras:
        if _decode_rgb(episode[f"camera/color/{_source_camera(camera)}"], 0, image_root).shape != shape:
            raise ValueError(f"Camera {camera} shape differs from the first episode")
    return length


def _preview_writer(path: Path, fps: int, width: int, height: int, camera_count: int):
    import av

    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = width * 2
    stream.height = height * camera_count
    stream.pix_fmt = "yuv420p"
    return container, stream


def _write_preview(container: Any, stream: Any, rows: list[tuple[str, np.ndarray, np.ndarray]]) -> None:
    import av

    width = rows[0][1].shape[1]
    image = Image.fromarray(np.concatenate([np.concatenate((before, after), axis=1) for _, before, after in rows]))
    if rows[0][1].shape[0] >= 20:
        draw = ImageDraw.Draw(image)
        row_height = rows[0][1].shape[0]
        for index, (camera, _, _) in enumerate(rows):
            for x, label in ((8, f"{camera} original"), (width + 8, f"{camera} processed")):
                y = index * row_height + 8
                draw.text((x, y), label, fill="white", stroke_width=1, stroke_fill="black")
    frame = av.VideoFrame.from_ndarray(np.asarray(image), format="rgb24")
    for packet in stream.encode(frame):
        container.mux(packet)


def _close_preview(container: Any, stream: Any) -> None:
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _features(cameras: tuple[str, ...], shape: tuple[int, int, int], arm: str) -> dict[str, dict[str, Any]]:
    selected_arms = ("left", "right") if arm == "both" else (arm,)
    motors = [
        name
        for side in selected_arms
        for name in (*(f"{side}_joint_{index:02d}" for index in range(6)), f"{side}_gripper")
    ]
    features: dict[str, dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": (len(motors),), "names": motors},
        "action": {"dtype": "float32", "shape": (len(motors),), "names": motors},
    }
    for camera in cameras:
        features[f"observation.images.{camera}"] = {
            "dtype": "image",
            "shape": shape,
            "names": ["height", "width", "channel"],
        }
    return features


def _validate_args(args: argparse.Namespace, raw_count: int) -> None:
    if args.inspect:
        return
    if (
        (args.output_root is None and not os.environ.get("HF_LEROBOT_HOME"))
        or not args.repo_id
        or args.fps is None
        or not args.task
    ):
        raise ValueError("Conversion requires --repo-id, --fps, --task, and either --output-root or $HF_LEROBOT_HOME")
    if args.fps <= 0 or not re.fullmatch(r"[^/]+/[^/]+", args.repo_id):
        raise ValueError("--fps must be positive and --repo-id must be owner/dataset")
    if args.max_episodes is not None and not 1 <= args.max_episodes <= raw_count:
        raise ValueError(f"--max-episodes must be between 1 and {raw_count}")
    if args.episode_index is not None and args.max_episodes is not None:
        raise ValueError("--episode-index and --max-episodes cannot be combined")
    if args.prompt_profile != "none":
        if not args.sam3_checkpoint.is_dir():
            raise FileNotFoundError(f"SAM3 checkpoint directory not found: {args.sam3_checkpoint}")
        if args.selection_mode == "prompt" and (
            not args.object_query or (args.prompt_profile != "object_only" and not args.goal_query)
        ):
            raise ValueError("Prompt selection requires --object-query and --goal-query")
    if args.min_gripper_range <= 0 or args.event_margin_frames < 0 or args.lift_px <= 0:
        raise ValueError("Gripper range and lift must be positive; event margin must be nonnegative")


def convert(args: argparse.Namespace) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from visual_prompt.data.lerobot_v21 import convert_v3_images_to_v21

    if not args.input_dir.is_dir():
        raise NotADirectoryError(args.input_dir)
    episodes = episode_members(args.input_dir)
    _validate_args(args, len(episodes))
    if args.inspect:
        inspect_archive(episodes)
        return
    selected = (
        [(number, path) for number, path in episodes if number == args.episode_index]
        if args.episode_index is not None
        else episodes[: args.max_episodes]
    )
    if not selected:
        raise ValueError(f"Episode {args.episode_index} is not in {args.input_dir}")
    with open_episode(selected[0][1]) as first:
        cameras = tuple(output for source, output in CAMERA_NAMES.items() if source in first["camera/color"])
        if "cam_high" not in cameras:
            raise ValueError("A front camera is required for pi05 ALOHA training")
        requested = set(args.prompt_cameras)
        if args.prompt_profile != "none" and not requested <= set(cameras):
            raise ValueError(f"Unknown prompt cameras: {sorted(requested - set(cameras))}")
        first_image = _decode_rgb(first["camera/color/front"], 0, selected[0][1].parent)
        shape = first_image.shape
        _validate_episode(first, selected[0][1].parent, cameras, shape)

    output_root = args.output_root if args.output_root is not None else Path(os.environ["HF_LEROBOT_HOME"])
    output = output_root.expanduser().resolve() / args.repo_id
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"{output} exists; pass --overwrite to replace it")
    if args.preview_video and args.preview_video.exists() and not args.overwrite:
        raise FileExistsError(f"{args.preview_video} exists; pass --overwrite to replace it")
    object_query = args.object_query or "object"
    goal_query = args.goal_query or "placement area"
    locator = (
        None
        if args.prompt_profile == "none"
        else Sam3TargetLocator(
            args.sam3_checkpoint,
            device=args.sam3_device,
            score_threshold=args.sam3_score_threshold,
            mask_threshold=args.sam3_mask_threshold,
            model_input_size=args.sam3_input_size,
        )
    )
    generator = VisualPromptGenerator(
        () if args.prompt_profile == "none" else (PickPlacePromptConfig(profile=args.prompt_profile),)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-staging-", dir=output.parent) as staging:
        stage = Path(staging)
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            root=stage / "v3",
            robot_type=f"aloha_{args.arm}",
            fps=args.fps,
            features=_features(cameras, shape, args.arm),
            image_writer_threads=4,
            image_writer_processes=2,
        )
        preview = None
        if args.preview_video:
            preview = _preview_writer(stage / "preview.mp4", args.fps, shape[1], shape[0], len(cameras))
        manifest = []
        try:
            for output_index, (source_index, member) in enumerate(selected):
                with open_episode(member) as episode:
                    image_root = member.parent
                    count = _validate_episode(episode, image_root, cameras, shape)
                    states = np.concatenate(
                        [
                            np.asarray(episode[f"arm/jointStatePosition/puppet{side}"][:], dtype=np.float32)
                            for side in ("Left", "Right")
                        ],
                        axis=1,
                    )
                    actions = np.concatenate(
                        [
                            np.asarray(episode[f"arm/jointStatePosition/master{side}"][:], dtype=np.float32)
                            for side in ("Left", "Right")
                        ],
                        axis=1,
                    )
                    if not np.isfinite(states).all() or not np.isfinite(actions).all():
                        raise ValueError(f"{member}: non-finite state or action")
                    event = None
                    event_source = None
                    if locator is not None and args.selection_mode == "gripper":
                        for source_name, signal in (("puppet", states), ("master", actions)):
                            try:
                                event = gripper_events(
                                    signal,
                                    args.prompt_arm,
                                    open_is_large=args.open_is_large,
                                    min_range=args.min_gripper_range,
                                    margin=args.event_margin_frames,
                                )
                            except ValueError:
                                continue
                            event_source = source_name
                            break
                        if event is None:
                            raise ValueError(
                                f"{member}: no gripper close/release event in puppet or master; "
                                "use --selection-mode prompt"
                            )
                    anchors: dict[str, tuple[Target, Target | None]] = {}
                    if event is not None:
                        arm, grasp_index, release_index = event
                        for camera in requested:
                            image_data = episode[f"camera/color/{_source_camera(camera)}"]
                            grasp = _decode_rgb(image_data, grasp_index, image_root)
                            release = _decode_rgb(image_data, release_index, image_root)
                            gripper_query = args.gripper_query.format(arm=arm)
                            grasp_gripper = _largest(locator.locate_instances(grasp, gripper_query), "gripper")
                            object_target = _nearest(
                                locator.locate_instances(grasp, object_query), grasp_gripper.center_xy, "object"
                            )
                            goal_target = None
                            if args.prompt_profile != "object_only":
                                release_gripper = _largest(
                                    locator.locate_instances(release, gripper_query), "release gripper"
                                )
                                goal_target = _nearest(
                                    locator.locate_instances(release, goal_query),
                                    release_gripper.center_xy,
                                    "placement area",
                                )
                            anchors[camera] = object_target, goal_target
                    prompt_tracks = {}
                    if locator is not None and args.selection_mode == "prompt":
                        for camera in requested:
                            prompt_tracks[camera] = _detect_prompt_tracks(
                                episode,
                                image_root,
                                camera,
                                count,
                                locator,
                                object_query,
                                goal_query if args.prompt_profile != "object_only" else None,
                            )
                    tracked = dict(anchors)
                    for frame_index in tqdm(
                        range(count),
                        desc=f"Writing video episode {source_index}",
                        unit="frame",
                        disable=preview is None or output_index != 0,
                    ):
                        preview_rows: list[tuple[str, np.ndarray, np.ndarray]] = []
                        frame: dict[str, Any] = {
                            "observation.state": states[frame_index, ARM_SLICES[args.arm]],
                            "action": actions[frame_index, ARM_SLICES[args.arm]],
                            "task": args.task,
                        }
                        for camera in cameras:
                            original = _decode_rgb(
                                episode[f"camera/color/{_source_camera(camera)}"], frame_index, image_root
                            )
                            processed = original
                            if locator is not None and camera in requested:
                                if camera in prompt_tracks:
                                    object_target = prompt_tracks[camera][0][frame_index]
                                    goal_track = prompt_tracks[camera][1]
                                    goal_target = None if goal_track is None else goal_track[frame_index]
                                else:
                                    candidates = locator.locate_instances(original, object_query)
                                    if camera in tracked:
                                        object_target = _nearest(candidates, tracked[camera][0].center_xy, "object")
                                    else:
                                        object_target = _largest(candidates, "object")
                                    goal_target = None
                                    if args.prompt_profile != "object_only":
                                        candidates = locator.locate_instances(original, goal_query)
                                        previous_goal = tracked[camera][1] if camera in tracked else None
                                        goal_target = (
                                            _nearest(candidates, previous_goal.center_xy, "placement area")
                                            if previous_goal is not None
                                            else _largest(candidates, "placement area")
                                        )
                                    tracked[camera] = object_target, goal_target
                                context = FrameContext(
                                    goal_xy=None if goal_target is None else goal_target.center_xy,
                                    placement_path_xy=()
                                    if goal_target is None
                                    else (
                                        object_target.center_xy,
                                        (
                                            (object_target.center_xy[0] + goal_target.center_xy[0]) / 2,
                                            min(object_target.center_xy[1], goal_target.center_xy[1]) - args.lift_px,
                                        ),
                                        goal_target.center_xy,
                                    ),
                                )
                                processed = generator.generate(
                                    original, args.task, target=object_target, context=context, camera_name=camera
                                ).image_rgb
                            frame[f"observation.images.{camera}"] = processed
                            if preview is not None and output_index == 0:
                                preview_rows.append((camera, original, processed))
                        if preview_rows:
                            _write_preview(*preview, preview_rows)
                        dataset.add_frame(frame)
                    dataset.save_episode()
                    manifest.append(
                        {
                            "episode_index": output_index,
                            "source_episode_index": source_index,
                            "source_member": str(member),
                            "frames": count,
                            "selection_mode": args.selection_mode if locator else "none",
                            "gripper_event": None
                            if event is None
                            else {
                                "arm": event[0],
                                "grasp_frame": event[1],
                                "release_frame": event[2],
                                "signal": event_source,
                            },
                        }
                    )
        finally:
            if preview is not None:
                _close_preview(*preview)
        dataset.finalize()
        convert_v3_images_to_v21(stage / "v3", stage / "v2.1")
        (stage / "v2.1/pick_place_manifest.json").write_text(
            json.dumps(
                {
                    "source_dir": str(args.input_dir.resolve()),
                    "raw_episode_count": len(episodes),
                    "task": args.task,
                    "prompt_profile": args.prompt_profile,
                    "selection_mode": args.selection_mode,
                    "arm": args.arm,
                    "state_source": "puppet joint positions, left then right",
                    "action_source": "master joint positions, left then right",
                    "object_query": object_query if locator else None,
                    "goal_query": goal_query if locator and args.prompt_profile != "object_only" else None,
                    "prompt_cameras": sorted(requested) if locator else [],
                    "episodes": manifest,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if output.exists():
            shutil.rmtree(output)
        shutil.move(stage / "v2.1", output)
        if args.preview_video:
            args.preview_video.parent.mkdir(parents=True, exist_ok=True)
            if args.preview_video.exists():
                args.preview_video.unlink()
            shutil.move(stage / "preview.mp4", args.preview_video)
    print(f"Wrote {len(selected)} of {len(episodes)} raw episodes to {output}")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.debug_video is None:
        convert(args)
    else:
        render_debug_video(args)


def render_debug_video(args: argparse.Namespace) -> None:
    """Run the normal conversion path for one episode, retaining only its comparison video."""
    if args.inspect or args.preview_video or args.max_episodes is not None:
        raise ValueError("--debug-video cannot be combined with --inspect, --preview-video, or --max-episodes")
    if args.output_root is not None or args.repo_id is not None:
        raise ValueError("--debug-video does not accept --output-root or --repo-id")
    if args.debug_video.suffix.lower() != ".mp4":
        raise ValueError("--debug-video output must be an .mp4 file")
    if args.prompt_profile == "none":
        print(
            "No visual prompt selected: both video halves will look the same. "
            "Set --prompt-profile to enable SAM3.",
            file=sys.stderr,
        )
    if not args.input_dir.is_dir():
        raise NotADirectoryError(args.input_dir)
    episodes = episode_members(args.input_dir)
    if args.episode_index is None:
        if len(episodes) != 1:
            raise ValueError("--episode-index is required when --input-dir contains multiple episodes")
        args.episode_index = episodes[0][0]
    selected = next((path for number, path in episodes if number == args.episode_index), None)
    if selected is None:
        raise ValueError(f"Episode {args.episode_index} is not in {args.input_dir}")
    if args.fps is None:
        with open_episode(selected) as episode:
            args.fps = round(1 / float(np.median(np.diff(episode["timestamp"][:]))))
    if args.task is None:
        args.task = "Debug ALOHA pick and place"

    with tempfile.TemporaryDirectory(prefix="aloha-pick-place-debug-") as temporary_root:
        args.output_root = Path(temporary_root)
        args.repo_id = "local/aloha_pick_place_debug"
        args.preview_video = args.debug_video
        convert(args)
    print(f"Wrote debug video to {args.debug_video}")


if __name__ == "__main__":
    main()
