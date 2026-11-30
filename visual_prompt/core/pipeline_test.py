"""Changed-path checks for image-space vp_rss prompts."""

from __future__ import annotations

import numpy as np
import pytest

from visual_prompt.core import AppearancePromptConfig
from visual_prompt.core import FrameContext
from visual_prompt.core import HandlePromptConfig
from visual_prompt.core import PickPlacePromptConfig
from visual_prompt.core import Target
from visual_prompt.core import TrajectoryPromptConfig
from visual_prompt.core import VisualPromptGenerator
from visual_prompt.core.perception import target_from_mask
from visual_prompt.core.prompts.trajectory import trajectory_points


def _image() -> np.ndarray:
    return np.full((120, 160, 3), 80, dtype=np.uint8)


def test_sam_mask_gives_major_axis_and_color_prompt() -> None:
    mask = np.zeros((120, 160), dtype=bool)
    mask[50:58, 35:105] = True
    target = target_from_mask(mask)
    assert target is not None
    assert target.length_px > target.width_px * 5
    image = _image()
    result = VisualPromptGenerator((HandlePromptConfig(),)).generate(image, "drawer handle", target=target)
    assert result.prompt_names == ("handle",)
    assert tuple(result.image_rgb[54, 70]) == (0, 255, 0)
    assert tuple(image[54, 70]) == (80, 80, 80)


def test_shape_position_and_camera_modes() -> None:
    image = _image()
    target = Target((80, 60), length_px=50, width_px=10)
    config = HandlePromptConfig(shape="ring", position_mode="segment_left", view_mode="static_only")
    generator = VisualPromptGenerator((config,))
    untouched = generator.generate(image, "handle", target=target, camera_name="hand_camera")
    assert np.array_equal(untouched.image_rgb, image)
    assert untouched.prompt_names == ()
    rendered = generator.generate(image, "handle", target=target, camera_name="rear_camera")
    assert np.any(rendered.image_rgb != image)
    assert np.array_equal(rendered.image_rgb[60, 120], image[60, 120])


def test_rgb_overlay_and_static_copy_match_vp_rss_view_behavior() -> None:
    static = _image()
    wrist = np.full((120, 160, 3), 20, dtype=np.uint8)
    config = HandlePromptConfig(shape="box", render_style="overlay", view_mode="static_copy")
    results = VisualPromptGenerator((config,)).generate_views(
        {"rear_camera": static, "hand_camera": wrist},
        "handle",
        targets={"rear_camera": Target((80, 60), length_px=50, width_px=10)},
    )
    assert np.array_equal(results["rear_camera"].image_rgb, results["hand_camera"].image_rgb)
    assert np.any(results["rear_camera"].image_rgb != static)


@pytest.mark.parametrize("mode", ["full", "next_waypoint", "pulling_only", "pulling_arrow"])
def test_all_trajectory_display_modes_draw(mode: str) -> None:
    image = _image()
    target = Target((70, 60))
    context = FrameContext(
        tcp_xy=(20, 60),
        pregrasp_xy=(50, 60),
        pulling_path_xy=((70, 60), (100, 45)),
    )
    result = VisualPromptGenerator((TrajectoryPromptConfig(display_mode=mode),)).generate(
        image, "open drawer", target=target, context=context
    )
    assert np.any(result.image_rgb != image)


def test_metric_offset_requires_calibration() -> None:
    generator = VisualPromptGenerator((HandlePromptConfig(position_mode="normal_offset"),))
    with pytest.raises(ValueError, match="normal_xy"):
        generator.generate(_image(), "handle", target=Target((80, 60)))


def test_pulling_arrow_reaches_projected_path_end() -> None:
    points = trajectory_points(
        Target((40, 60)),
        TrajectoryPromptConfig(display_mode="pulling_arrow"),
        FrameContext(pulling_path_xy=((40, 60), (100, 60))),
    )
    assert points[:, 0].max() >= 95


def test_pick_place_profiles_and_appearance() -> None:
    image = _image()
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[50:70, 70:90] = True
    target = Target((80, 60), mask=mask)
    context = FrameContext(goal_xy=(120, 60), placement_path_xy=((80, 60), (100, 30), (120, 60)))
    for profile in ("object_only", "object_plus_target", "trajectory"):
        result = VisualPromptGenerator((PickPlacePromptConfig(profile=profile),)).generate(
            image, "place cube", target=target, context=context
        )
        assert np.any(result.image_rgb != image)
        assert tuple(result.image_rgb[50, 80]) == (255, 0, 0)
        if profile != "object_only":
            assert tuple(result.image_rgb[60, 120]) == (51, 255, 0)
    with pytest.raises(ValueError, match="colors must differ"):
        PickPlacePromptConfig(profile="object_plus_target", color="green", goal_color="green")
    for mode, expected in (("white_model", (255, 255, 255)), ("black_model", (0, 0, 0))):
        result = VisualPromptGenerator((AppearancePromptConfig(mode),)).generate(image, "object", target=target)
        assert tuple(result.image_rgb[60, 80]) == expected
        assert tuple(result.image_rgb[10, 10]) == (80, 80, 80)


def test_locator_receives_instruction_and_missing_target_preserves_image() -> None:
    class Locator:
        def locate(self, image_rgb: np.ndarray, instruction: str) -> Target | None:
            assert instruction == "open the drawer"
            return None

    image = _image()
    result = VisualPromptGenerator((HandlePromptConfig(),), locator=Locator()).generate(image, "open the drawer")
    assert np.array_equal(result.image_rgb, image)
    assert result.target is None
