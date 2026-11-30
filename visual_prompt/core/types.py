"""Validated, camera-local inputs to the visual prompt renderers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Point = tuple[float, float]
Color = tuple[int, int, int]

COLORS: dict[str, Color] = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "fluorescent_green": (51, 255, 0),
    "blue": (0, 0, 255),
}


def rgb(value: str | Color) -> Color:
    """Resolve the four vp_rss colors or an explicit RGB tuple."""
    if isinstance(value, str):
        try:
            return COLORS[value.lower().strip()]
        except KeyError as error:
            raise ValueError(f"Unknown prompt color: {value!r}") from error
    if len(value) != 3 or any(int(channel) != channel or not 0 <= channel <= 255 for channel in value):
        raise ValueError("RGB color must contain three integers in [0, 255]")
    return tuple(int(channel) for channel in value)


@dataclass(frozen=True)
class Target:
    """Target location in one camera image; a mask also supports appearance prompts."""

    center_xy: Point
    axis_xy: Point = (1.0, 0.0)
    length_px: float = 24.0
    width_px: float = 12.0
    mask: np.ndarray | None = None
    surface_center_xy: Point | None = None
    panel_center_xy: Point | None = None
    legacy_center_xy: Point | None = None
    normal_xy: Point | None = None

    def __post_init__(self) -> None:
        values = (*self.center_xy, *self.axis_xy, self.length_px, self.width_px)
        if not np.isfinite(values).all() or self.length_px <= 0 or self.width_px <= 0:
            raise ValueError("Target coordinates and dimensions must be finite; dimensions must be positive")
        if np.hypot(*self.axis_xy) < 1e-6:
            raise ValueError("Target axis cannot be zero")


@dataclass(frozen=True)
class FrameContext:
    """Optional geometry supplied by tracking, calibration, or the robot controller."""

    tcp_xy: Point | None = None
    pregrasp_xy: Point | None = None
    pulling_path_xy: tuple[Point, ...] = ()
    goal_xy: Point | None = None
    placement_path_xy: tuple[Point, ...] = ()
    pixels_per_meter: float | None = None
    phase: Literal["approach", "pulling", "placement"] = "approach"
    episode_seed: int = 0

    def __post_init__(self) -> None:
        if self.pixels_per_meter is not None and self.pixels_per_meter <= 0:
            raise ValueError("pixels_per_meter must be positive")


@dataclass(frozen=True)
class HandlePromptConfig:
    """Image projection of vp_rss handle markers and position ablations."""

    shape: Literal["auto", "box", "sphere", "ring"] = "auto"
    render_style: Literal["solid", "overlay"] = "solid"
    color: str | Color = "green"
    size_scale: float = 1.0
    position_mode: Literal[
        "handle_center",
        "surface_handle_center",
        "legacy_drop_down",
        "jitter",
        "handle_edge",
        "segment_center",
        "segment_left",
        "segment_right",
        "axis_offset",
        "tangent_offset",
        "normal_offset",
        "panel",
        "random",
    ] = "handle_center"
    offset_m: float = 0.0
    jitter_m: float = 0.02
    random_min_m: float = 0.12
    random_max_m: float = 0.25
    view_mode: Literal["both", "static_only", "wrist_only", "static_copy"] = "both"
    static_camera: str = "rear_camera"
    wrist_camera: str = "hand_camera"

    def __post_init__(self) -> None:
        rgb(self.color)
        if self.shape not in {"auto", "box", "sphere", "ring"}:
            raise ValueError(f"Unknown handle shape: {self.shape}")
        if self.render_style not in {"solid", "overlay"}:
            raise ValueError(f"Unknown handle render style: {self.render_style}")
        if self.position_mode not in {
            "handle_center",
            "surface_handle_center",
            "legacy_drop_down",
            "jitter",
            "handle_edge",
            "segment_center",
            "segment_left",
            "segment_right",
            "axis_offset",
            "tangent_offset",
            "normal_offset",
            "panel",
            "random",
        }:
            raise ValueError(f"Unknown handle position mode: {self.position_mode}")
        if self.view_mode not in {"both", "static_only", "wrist_only", "static_copy"}:
            raise ValueError(f"Unknown handle view mode: {self.view_mode}")
        if self.size_scale <= 0 or self.jitter_m < 0 or self.random_min_m < 0:
            raise ValueError("Prompt scale must be positive and jitter/radius nonnegative")
        if self.random_max_m < self.random_min_m:
            raise ValueError("random_max_m must be >= random_min_m")


@dataclass(frozen=True)
class TrajectoryPromptConfig:
    """Image projection of vp_rss point guides and pulling arrow."""

    display_mode: Literal["full", "next_waypoint", "pulling_only", "pulling_arrow"] = "full"
    color: str | Color = "green"
    radius_px: int = 4
    num_points: int = 16

    def __post_init__(self) -> None:
        rgb(self.color)
        if self.display_mode not in {"full", "next_waypoint", "pulling_only", "pulling_arrow"}:
            raise ValueError(f"Unknown trajectory display mode: {self.display_mode}")
        if self.radius_px < 1 or self.num_points < 6:
            raise ValueError("radius_px must be positive and num_points must be at least 6")


@dataclass(frozen=True)
class PickPlacePromptConfig:
    """vp_rss object cube with optional target marker or transfer guide."""

    profile: Literal["object_only", "object_plus_target", "trajectory"] = "object_only"
    color: str | Color = "red"
    goal_color: str | Color = "fluorescent_green"
    size_scale: float = 1.0
    guide_radius_px: int = 4
    guide_points: int = 16

    def __post_init__(self) -> None:
        rgb(self.color)
        rgb(self.goal_color)
        if self.profile not in {"object_only", "object_plus_target", "trajectory"}:
            raise ValueError(f"Unknown pick-place profile: {self.profile}")
        if self.profile != "object_only" and rgb(self.color) == rgb(self.goal_color):
            raise ValueError("Object and target area prompt colors must differ")
        if self.size_scale <= 0 or self.guide_radius_px < 1 or self.guide_points < 2:
            raise ValueError("Pick-place marker scale, guide radius, and point count must be positive")


@dataclass(frozen=True)
class AppearancePromptConfig:
    """Image-space versions of vp_rss white/black body and black-box ablations."""

    mode: Literal["white_model", "black_model", "black_box"]

    def __post_init__(self) -> None:
        if self.mode not in {"white_model", "black_model", "black_box"}:
            raise ValueError(f"Unknown appearance mode: {self.mode}")


@dataclass(frozen=True)
class PromptResult:
    image_rgb: np.ndarray
    target: Target | None
    prompt_names: tuple[str, ...]
    instruction: str
