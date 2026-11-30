"""Focused checks for the ALOHA pick-place archive adapter."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import pytest

from visual_prompt.core import Target
from visual_prompt.data.convert_aloha_pick_place import _decode_rgb
from visual_prompt.data.convert_aloha_pick_place import _detect_prompt_tracks
from visual_prompt.data.convert_aloha_pick_place import _interpolate_targets
from visual_prompt.data.convert_aloha_pick_place import _validate_args
from visual_prompt.data.convert_aloha_pick_place import _validate_episode
from visual_prompt.data.convert_aloha_pick_place import episode_members
from visual_prompt.data.convert_aloha_pick_place import gripper_events
from visual_prompt.data.convert_aloha_pick_place import inspect_archive
from visual_prompt.data.convert_aloha_pick_place import parse_args
from visual_prompt.data.convert_aloha_pick_place import render_debug_video


def test_gripper_events_select_close_then_release_on_requested_arm() -> None:
    state = np.zeros((12, 14), dtype=np.float32)
    state[:, 6] = 0.05
    state[:, 13] = [0.05] * 3 + [0.01] * 5 + [0.05] * 4
    assert gripper_events(state, "right", open_is_large=True, min_range=0.005, margin=1) == ("right", 2, 9)
    with pytest.raises(ValueError, match="left gripper"):
        gripper_events(state, "left", open_is_large=True, min_range=0.005, margin=1)


def test_gripper_events_reject_constant_signal() -> None:
    with pytest.raises(ValueError, match="No right gripper open/close signal"):
        gripper_events(np.zeros((8, 14)), "right", open_is_large=True, min_range=0.005, margin=1)


def test_missing_sam3_frames_interpolate_between_visible_targets() -> None:
    track = _interpolate_targets({0: Target((20.0, 30.0)), 4: Target((40.0, 10.0))}, count=5, label="object")
    assert track[2].center_xy == (30.0, 20.0)


def test_prompt_track_detects_only_first_frame_then_tracks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "visual_prompt.data.convert_aloha_pick_place._decode_rgb",
        lambda images, index, image_root: np.full((2, 2, 3), index, dtype=np.uint8),
    )

    class Locator:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def locate_instances(self, image: np.ndarray, query: str) -> tuple[Target, ...]:
            assert int(image[0, 0, 0]) == 0
            self.calls.append(query)
            return (Target((0.0, 0.0)) if query == "object" else Target((10.0, 0.0)),)

        def track_targets(
            self, frames: list[np.ndarray], seeds: tuple[Target, ...], *, description: str
        ) -> list[tuple[Target | None, ...]]:
            assert len(frames) == 3
            assert len(seeds) == 2
            assert description == "Tracking cam_high"
            return [tuple(seeds), (Target((1.0, 0.0)), Target((11.0, 0.0))), (Target((2.0, 0.0)), None)]

    locator = Locator()
    objects, goals = _detect_prompt_tracks(
        {"camera/color/front": [0, 1, 2]}, Path("/tmp"), "cam_high", 3, locator, "object", "goal"
    )
    assert locator.calls == ["object", "goal"]
    assert [target.center_xy for target in objects] == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    assert goals is not None
    assert [target.center_xy for target in goals] == [(10.0, 0.0), (11.0, 0.0), (11.0, 0.0)]


def test_output_root_uses_explicit_path_or_hf_lerobot_home(monkeypatch: pytest.MonkeyPatch) -> None:
    required = ["--input-dir", "/unused", "--repo-id", "owner/pi05_aloha_30_v21", "--fps", "30", "--task", "move"]
    monkeypatch.delenv("HF_LEROBOT_HOME", raising=False)
    with pytest.raises(ValueError, match="HF_LEROBOT_HOME"):
        _validate_args(parse_args(required), raw_count=30)
    monkeypatch.setenv("HF_LEROBOT_HOME", "/tmp/lerobot")
    _validate_args(parse_args(required), raw_count=30)
    monkeypatch.delenv("HF_LEROBOT_HOME")
    _validate_args(parse_args([*required, "--output-root", "/tmp/lerobot"]), raw_count=30)


def test_prompt_cameras_default_to_all_three() -> None:
    args = parse_args(["--input-dir", "/unused"])
    assert args.prompt_cameras == ["cam_high", "cam_left", "cam_right"]
    explicit = parse_args(["--input-dir", "/unused", "--prompt-cameras", "cam_high"])
    assert explicit.prompt_cameras == ["cam_high"]


def test_inspect_directory_and_render_single_episode_video(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for number in (10, 2):
        directory = tmp_path / f"episode{number}"
        for camera, intensity in (("front", 32), ("left", 128), ("right", 224)):
            image_path = directory / f"camera/color/{camera}/0.jpg"
            image_path.parent.mkdir(parents=True)
            Image.fromarray(np.full((8, 12, 3), intensity, dtype=np.uint8)).save(image_path)
        with h5py.File(directory / f"episode{number}.hdf5", "w") as file:
            file.create_dataset("timestamp", data=[0.0, 0.1])
            for role in ("master", "puppet"):
                for arm in ("Left", "Right"):
                    file.create_dataset(f"arm/jointStatePosition/{role}{arm}", data=np.zeros((2, 7)))
            for camera in ("front", "left", "right"):
                file.create_dataset(f"camera/color/{camera}", data=[f"camera/color/{camera}/0.jpg".encode()] * 2)
    episodes = episode_members(tmp_path)
    assert [index for index, _ in episodes] == [2, 10]
    assert episode_members(tmp_path / "episode2") == [episodes[0]]
    inspect_archive(episodes)
    assert '"raw_episodes": 2' in capsys.readouterr().out
    with h5py.File(episodes[0][1]) as file:
        images = file["camera/color/front"]
        assert _decode_rgb(images, 0, episodes[0][1].parent).shape == (8, 12, 3)
        assert _validate_episode(file, episodes[0][1].parent, ("cam_high", "cam_left", "cam_right"), (8, 12, 3)) == 2

    video = tmp_path / "episode2_before_after.mp4"
    with pytest.raises(ValueError, match="--episode-index is required"):
        render_debug_video(parse_args(["--input-dir", str(tmp_path), "--debug-video", str(video)]))
    render_debug_video(parse_args(["--input-dir", str(tmp_path / "episode2"), "--debug-video", str(video)]))
    assert "Writing video episode 2" in capsys.readouterr().err
    assert video.is_file()
    assert video.stat().st_size > 0
    import av

    with av.open(str(video)) as container:
        image = next(container.decode(video=0)).to_ndarray(format="rgb24")
    assert image.shape == (24, 24, 3)
    means = [float(image[row * 8 : (row + 1) * 8].mean()) for row in range(3)]
    assert means[0] < means[1] < means[2]
    assert not (tmp_path / "local").exists()
