"""Handle marker shapes and position variants from vp_rss, projected to RGB."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from PIL import ImageDraw

from visual_prompt.core.types import FrameContext
from visual_prompt.core.types import HandlePromptConfig
from visual_prompt.core.types import Target
from visual_prompt.core.types import rgb


def _unit(xy: tuple[float, float]) -> np.ndarray:
    vector = np.asarray(xy, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def _center(target: Target, config: HandlePromptConfig, context: FrameContext) -> np.ndarray:
    axis = _unit(target.axis_xy)
    tangent = np.array((-axis[1], axis[0]))
    center = np.asarray(target.center_xy, dtype=np.float64)
    mode = config.position_mode
    if mode == "surface_handle_center" and target.surface_center_xy is not None:
        return np.asarray(target.surface_center_xy, dtype=np.float64)
    if mode == "legacy_drop_down":
        if target.legacy_center_xy is None:
            raise ValueError("legacy_drop_down requires target.legacy_center_xy")
        return np.asarray(target.legacy_center_xy, dtype=np.float64)
    if mode == "panel":
        if target.panel_center_xy is None:
            raise ValueError("panel requires target.panel_center_xy")
        return np.asarray(target.panel_center_xy, dtype=np.float64)
    if mode in {"handle_center", "surface_handle_center", "segment_center"}:
        return center
    if mode in {"segment_left", "segment_right"}:
        distance = abs(config.offset_m) * _ppm(context) if config.offset_m else 0.25 * target.length_px
        return center + axis * distance * (-1 if mode == "segment_left" else 1)
    if mode == "handle_edge":
        if config.offset_m > 0:
            distance = config.offset_m * _ppm(context)
        elif context.pixels_per_meter is not None:
            elongation = target.length_px / target.width_px
            distance = (0.060 if elongation > 5.0 else 0.036 if elongation > 2.0 else 0.016) * _ppm(context)
        else:
            distance = 0.5 * target.length_px
        return center + axis * distance
    if mode in {"axis_offset", "tangent_offset", "normal_offset", "panel"}:
        direction = axis if mode == "axis_offset" else tangent
        if mode == "normal_offset":
            if target.normal_xy is None:
                raise ValueError("normal_offset requires target.normal_xy from camera projection")
            direction = _unit(target.normal_xy)
        distance = config.offset_m or (0.12 if mode == "panel" else 0.02)
        return center + direction * distance * _ppm(context)
    rng = np.random.default_rng(context.episode_seed)
    if mode == "jitter":
        return (
            center
            + axis * rng.uniform(-config.jitter_m, config.jitter_m) * _ppm(context)
            + tangent * rng.uniform(-config.jitter_m, config.jitter_m) * _ppm(context)
        )
    if mode == "random":
        angle = rng.uniform(0, 2 * math.pi)
        radius = rng.uniform(config.random_min_m, config.random_max_m) * _ppm(context)
        return center + (axis * math.cos(angle) + tangent * math.sin(angle)) * radius
    raise ValueError(f"Unsupported handle position mode: {mode}")


def _ppm(context: FrameContext) -> float:
    if context.pixels_per_meter is None:
        raise ValueError("Metric position modes require context.pixels_per_meter from camera calibration")
    return context.pixels_per_meter


def render_handle(image: Image.Image, target: Target, config: HandlePromptConfig, context: FrameContext) -> None:
    """Draw a sphere, bar, three-size bar segment, or 12-point ring."""
    draw = ImageDraw.Draw(image)
    color = rgb(config.color)
    center = _center(target, config, context)
    axis = _unit(target.axis_xy)
    tangent = np.array((-axis[1], axis[0]))
    elongation = target.length_px / target.width_px
    shape = config.shape
    if shape == "auto":
        shape = "sphere" if elongation <= 2.0 else "box"
    scale = config.size_scale
    if config.render_style == "overlay":
        if shape == "box":
            half_length = (
                (0.065 if elongation > 5.0 else 0.040) * context.pixels_per_meter * scale
                if context.pixels_per_meter
                else 0.5 * target.length_px * scale
            )
            start, end = center - axis * half_length, center + axis * half_length
            draw.line((tuple(start), tuple(end)), fill=color, width=max(1, round(8 * scale)))
            radius = max(1, round(5 * scale))
            draw.ellipse((*tuple(center - radius), *tuple(center + radius)), fill=color)
        elif shape == "ring":
            radius = max(2, round(8 * scale))
            draw.ellipse(
                (*tuple(center - radius), *tuple(center + radius)), outline=color, width=max(1, round(2 * scale))
            )
        else:
            radius = max(1, round(7 * scale))
            draw.ellipse((*tuple(center - radius), *tuple(center + radius)), fill=color)
        return
    if shape == "sphere":
        radius = max(
            2.0, (0.018 * context.pixels_per_meter if context.pixels_per_meter else 0.9 * target.width_px) * scale
        )
        draw.ellipse((*tuple(center - radius), *tuple(center + radius)), fill=color)
    elif shape == "ring":
        radius = max(
            3.0, (0.025 * context.pixels_per_meter if context.pixels_per_meter else 1.25 * target.width_px) * scale
        )
        dot = max(1.0, 0.004 * context.pixels_per_meter * scale if context.pixels_per_meter else 0.20 * radius)
        for index in range(12):
            angle = 2 * math.pi * index / 12
            point = center + np.array((math.cos(angle), math.sin(angle))) * radius
            draw.ellipse((*tuple(point - dot), *tuple(point + dot)), fill=color)
    else:
        segment_mode = config.position_mode.startswith("segment_")
        if segment_mode:
            # vp_rss selects the longest of 6/15/30 mm below 45% of handle length.
            if context.pixels_per_meter is not None:
                available = 0.45 * target.length_px
                candidates = [0.006, 0.015, 0.030]
                lengths = [length * context.pixels_per_meter * scale for length in candidates]
                length = max((value for value in lengths if value <= available), default=lengths[0])
            else:
                length = 0.30 * target.length_px * scale
        elif context.pixels_per_meter is not None:
            length = (0.130 if elongation > 5.0 else 0.080) * context.pixels_per_meter * scale
        else:
            length = target.length_px * scale
        half_length = max(2.0, 0.5 * length)
        thickness = (
            (0.024 if elongation > 5.0 else 0.020) * context.pixels_per_meter
            if context.pixels_per_meter
            else target.width_px
        )
        half_width = max(2.0, 0.5 * thickness * scale)
        corners = [
            center + axis * along * half_length + tangent * across * half_width
            for along, across in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        draw.polygon([tuple(point) for point in corners], fill=color)
