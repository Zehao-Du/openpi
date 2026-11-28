"""Object cube, target marker, and transfer guide from vp_rss pick-place VP."""

from __future__ import annotations

import numpy as np
from PIL import Image
from PIL import ImageDraw

from visual_prompt.core.prompts.trajectory import resample_path
from visual_prompt.core.types import FrameContext
from visual_prompt.core.types import PickPlacePromptConfig
from visual_prompt.core.types import Target
from visual_prompt.core.types import rgb


def render_pick_place(image: Image.Image, target: Target, config: PickPlacePromptConfig, context: FrameContext) -> None:
    draw = ImageDraw.Draw(image)
    color = rgb(config.color)
    center = np.asarray(target.center_xy)
    half = 0.5 * max(target.length_px, target.width_px) * config.size_scale
    draw.rectangle((*tuple(center - half), *tuple(center + half)), fill=color)
    if config.profile == "object_only":
        return
    if context.goal_xy is None:
        raise ValueError(f"{config.profile} requires context.goal_xy")
    goal = np.asarray(context.goal_xy, dtype=np.float64)
    if config.profile == "object_plus_target":
        radius = config.guide_radius_px * 2
        draw.ellipse((*tuple(goal - radius), *tuple(goal + radius)), fill=rgb("fluorescent_green"))
        return
    if len(context.placement_path_xy) < 2:
        raise ValueError("Pick-place trajectory requires context.placement_path_xy")
    points = resample_path(np.asarray(context.placement_path_xy), config.guide_points)
    radius = config.guide_radius_px
    for point in points:
        draw.ellipse((*tuple(point - radius), *tuple(point + radius)), fill=rgb("fluorescent_green"))
