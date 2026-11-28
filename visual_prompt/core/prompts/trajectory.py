"""Point guides and pulling arrow corresponding to vp_rss display modes."""

from __future__ import annotations

import numpy as np
from PIL import Image
from PIL import ImageDraw

from visual_prompt.core.types import FrameContext
from visual_prompt.core.types import Target
from visual_prompt.core.types import TrajectoryPromptConfig
from visual_prompt.core.types import rgb


def resample_path(points: np.ndarray, count: int) -> np.ndarray:
    """Space markers evenly along a camera-projected polyline."""
    path = np.asarray(points, dtype=np.float64)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError("Path must contain at least two finite 2D points")
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if distances[-1] < 1e-6:
        return np.repeat(path[:1], count, axis=0)
    keep = np.r_[True, np.diff(distances) > 1e-6]
    return np.stack(
        [np.interp(np.linspace(0, distances[-1], count), distances[keep], path[keep, axis]) for axis in (0, 1)],
        axis=1,
    )


def _arrow_points(handle: np.ndarray, pulling_path: np.ndarray, count: int, ppm: float | None) -> np.ndarray:
    first = pulling_path[0] - handle
    full = pulling_path[-1] - handle
    direction = (first if np.linalg.norm(first) > 1e-6 else full).copy()
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        raise ValueError("Pulling path has no direction")
    direction /= norm
    max_length = 0.12 * ppm if ppm is not None else max(12.0, np.linalg.norm(full))
    length = np.clip(np.linalg.norm(full), 0.5 * max_length, max_length)
    tip = handle + direction * length
    side = np.array((-direction[1], direction[0]))
    width = 0.05 * ppm if ppm is not None else 0.4 * length
    shaft_count = max(3, count // 2)
    shaft = handle + np.linspace(0.12, 1.0, shaft_count)[:, None] * (tip - handle)
    head_count = count - shaft_count
    head_center = tip - direction * min(0.45 * length, width)
    head = np.stack(
        [
            tip
            + (index // 2 + 1) / ((head_count + 1) // 2) * (head_center + side * width * (-1 if index % 2 else 1) - tip)
            for index in range(head_count)
        ]
    )
    return np.concatenate((shaft, head), axis=0)


def trajectory_points(target: Target, config: TrajectoryPromptConfig, context: FrameContext) -> np.ndarray:
    """Return camera-projected guide centers for one control step."""
    pulling = np.asarray(context.pulling_path_xy, dtype=np.float64)
    if len(pulling) < 2:
        raise ValueError("Trajectory prompt requires context.pulling_path_xy with at least two points")
    if config.display_mode == "pulling_arrow":
        return _arrow_points(np.asarray(target.center_xy), pulling, config.num_points, context.pixels_per_meter)
    if config.display_mode == "pulling_only":
        return resample_path(pulling, config.num_points)
    if config.display_mode == "next_waypoint":
        if context.phase == "pulling":
            return pulling[:1]
        if context.pregrasp_xy is not None:
            return np.asarray([context.pregrasp_xy], dtype=np.float64)
        return np.asarray([target.center_xy], dtype=np.float64)
    if context.tcp_xy is None or context.pregrasp_xy is None:
        raise ValueError("Full trajectory requires context.tcp_xy and context.pregrasp_xy")
    to_pregrasp = max(2, config.num_points // 3)
    to_handle = max(2, config.num_points // 6)
    manipulation = config.num_points - to_pregrasp - to_handle
    approach = np.linspace(context.tcp_xy, context.pregrasp_xy, to_pregrasp)
    grasp = np.linspace(context.pregrasp_xy, target.center_xy, to_handle + 1)[1:]
    return np.concatenate((approach, grasp, resample_path(pulling, manipulation)), axis=0)


def render_trajectory(
    image: Image.Image, target: Target, config: TrajectoryPromptConfig, context: FrameContext
) -> None:
    draw = ImageDraw.Draw(image)
    color = rgb("fluorescent_green" if config.display_mode == "pulling_arrow" else config.color)
    radius = config.radius_px * (1.5 if config.display_mode == "pulling_arrow" else 1.0)
    for point in trajectory_points(target, config, context):
        draw.ellipse((*tuple(point - radius), *tuple(point + radius)), fill=color)
