"""Image-space counterparts of vp_rss object appearance ablations."""

from __future__ import annotations

import numpy as np
from PIL import Image
from PIL import ImageDraw

from visual_prompt.core.types import AppearancePromptConfig
from visual_prompt.core.types import Target


def render_appearance(image: Image.Image, target: Target, config: AppearancePromptConfig) -> None:
    if target.mask is None:
        raise ValueError("Appearance prompts require a target segmentation mask")
    mask = np.asarray(target.mask, dtype=bool)
    if mask.shape != (image.height, image.width):
        raise ValueError("Target mask does not match image dimensions")
    if config.mode == "black_box":
        y, x = np.nonzero(mask)
        if len(x):
            ImageDraw.Draw(image).rectangle((int(x.min()), int(y.min()), int(x.max()), int(y.max())), fill=(0, 0, 0))
        return
    color = (255, 255, 255) if config.mode == "white_model" else (0, 0, 0)
    pixels = np.asarray(image).copy()
    pixels[mask] = color
    image.paste(Image.fromarray(pixels, mode="RGB"))
