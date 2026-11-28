"""One image and instruction to an RGB image with vp_rss style prompt markers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np
from PIL import Image

from visual_prompt.core.prompts.appearance import render_appearance
from visual_prompt.core.prompts.handle import render_handle
from visual_prompt.core.prompts.pick_place import render_pick_place
from visual_prompt.core.prompts.trajectory import render_trajectory
from visual_prompt.core.types import AppearancePromptConfig
from visual_prompt.core.types import FrameContext
from visual_prompt.core.types import HandlePromptConfig
from visual_prompt.core.types import PickPlacePromptConfig
from visual_prompt.core.types import PromptResult
from visual_prompt.core.types import Target
from visual_prompt.core.types import TrajectoryPromptConfig

PromptConfig = HandlePromptConfig | TrajectoryPromptConfig | PickPlacePromptConfig | AppearancePromptConfig


class TargetLocator(Protocol):
    def locate(self, image_rgb: np.ndarray, instruction: str) -> Target | None: ...


class VisualPromptGenerator:
    """Compose any number of prompt renderers over a language-located target.

    A SAM3 locator provides image+language localization. Callers with calibrated
    targets can pass ``target`` directly, avoiding another model inference.
    """

    def __init__(self, prompts: tuple[PromptConfig, ...], *, locator: TargetLocator | None = None) -> None:
        self.prompts = prompts
        self.locator = locator

    def generate(
        self,
        image_rgb: np.ndarray,
        instruction: str,
        *,
        target: Target | None = None,
        context: FrameContext | None = None,
        camera_name: str | None = None,
        target_query: str | None = None,
    ) -> PromptResult:
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("image_rgb must be an HWC RGB uint8 array")
        if not instruction.strip():
            raise ValueError("instruction must be nonempty")
        active = tuple(
            config
            for config in self.prompts
            if not isinstance(config, HandlePromptConfig) or _camera_uses_handle(camera_name, config)
        )
        if not active:
            return PromptResult(image.copy(), target, (), instruction)
        if target is None and self.locator is not None:
            target = self.locator.locate(image, target_query or instruction)
        elif target is None:
            raise ValueError("A target or target locator is required when prompts are configured")
        if target is None:
            return PromptResult(image.copy(), None, (), instruction)
        if target.mask is not None and target.mask.shape != image.shape[:2]:
            raise ValueError("Target mask does not match image dimensions")
        frame = Image.fromarray(image, mode="RGB")
        context = context or FrameContext()
        names: list[str] = []
        # In vp_rss the body appearance is prepared before separate prompt actors are shown.
        ordered = sorted(active, key=lambda config: not isinstance(config, AppearancePromptConfig))
        for config in ordered:
            if isinstance(config, HandlePromptConfig):
                render_handle(frame, target, config, context)
                names.append("handle")
            elif isinstance(config, TrajectoryPromptConfig):
                render_trajectory(frame, target, config, context)
                names.append("trajectory")
            elif isinstance(config, PickPlacePromptConfig):
                render_pick_place(frame, target, config, context)
                names.append("pick_place")
            elif isinstance(config, AppearancePromptConfig):
                render_appearance(frame, target, config)
                names.append(config.mode)
            else:
                raise TypeError(f"Unsupported prompt config: {type(config).__name__}")
        return PromptResult(np.asarray(frame).copy(), target, tuple(names), instruction)

    def generate_views(
        self,
        images_rgb: Mapping[str, np.ndarray],
        instruction: str,
        *,
        targets: Mapping[str, Target] | None = None,
        contexts: Mapping[str, FrameContext] | None = None,
        target_query: str | None = None,
    ) -> dict[str, PromptResult]:
        """Render named camera images with the same prompt definitions."""
        results = {
            name: self.generate(
                image,
                instruction,
                target=None if targets is None else targets.get(name),
                context=None if contexts is None else contexts.get(name),
                camera_name=name,
                target_query=target_query,
            )
            for name, image in images_rgb.items()
        }
        for config in self.prompts:
            if not isinstance(config, HandlePromptConfig) or config.view_mode != "static_copy":
                continue
            source = results.get(config.static_camera)
            if source is not None and config.wrist_camera in results:
                results[config.wrist_camera] = PromptResult(
                    source.image_rgb.copy(), source.target, source.prompt_names, instruction
                )
        return results


def _camera_uses_handle(camera_name: str | None, config: HandlePromptConfig) -> bool:
    if camera_name is None or config.view_mode == "both":
        return True
    if config.view_mode in {"static_only", "static_copy"}:
        return camera_name == config.static_camera
    return camera_name == config.wrist_camera
