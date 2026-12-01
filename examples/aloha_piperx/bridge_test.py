"""Data boundary checks for the pi05 Piper-X client."""

import numpy as np
import pytest

from examples.aloha_piperx.bridge import checked_action
from examples.aloha_piperx.bridge import limit_command_speed
from examples.aloha_piperx.bridge import make_observation
from examples.aloha_piperx.bridge import ros_rgb_image


def test_observation_uses_front_rgb_and_left_then_right_state():
    rgb = np.full((480, 640, 3), [10, 20, 30], dtype=np.uint8)
    left = np.arange(7, dtype=np.float32) / 100
    right = np.arange(7, 14, dtype=np.float32) / 100
    observation = make_observation(rgb, left, right, "pick", "both")

    assert observation["images"]["cam_high"].shape == (3, 224, 224)
    np.testing.assert_array_equal(observation["state"], np.r_[left, right])
    assert observation["prompt"] == "pick"


def test_right_only_observation_zero_pads_left_arm():
    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    right_rgb = np.full((224, 224, 3), 17, dtype=np.uint8)
    observation = make_observation(rgb, np.ones(7), np.ones(7) * 2, "pick", "right", right_rgb=right_rgb)
    np.testing.assert_array_equal(observation["state"][:7], np.zeros(7))
    np.testing.assert_array_equal(observation["state"][7:], np.ones(7) * 2)
    assert set(observation["images"]) == {"cam_high", "cam_right_wrist"}
    np.testing.assert_array_equal(observation["images"]["cam_right_wrist"], 17)


def test_right_only_observation_requires_right_camera():
    with pytest.raises(ValueError, match="right wrist camera"):
        make_observation(np.zeros((224, 224, 3), dtype=np.uint8), np.zeros(7), np.zeros(7), "pick", "right")


def test_checked_action_selects_right_arm_and_rejects_large_motion():
    state = np.zeros(14)
    action = state.copy()
    action[:7] = 100.0  # A right-only policy must never command the left arm.
    action[7] = 0.04
    action[13] = 0.01

    commands = checked_action(action, state, "right", max_joint_step=0.1, max_gripper_step=0.02)
    assert list(commands) == ["right"]
    np.testing.assert_array_equal(commands["right"], action[7:])

    action[7] = 0.2
    with pytest.raises(ValueError, match="joint command exceeds"):
        checked_action(action, state, "right", max_joint_step=0.1, max_gripper_step=0.02)


def test_ros_image_decodes_bgr_with_row_padding():
    class Image:
        encoding = "bgr8"
        height = 1
        width = 2
        step = 8
        data = bytes([3, 2, 1, 6, 5, 4, 0, 0])

    np.testing.assert_array_equal(ros_rgb_image(Image()), [[[1, 2, 3], [4, 5, 6]]])


def test_checked_action_clips_small_gripper_overshoot():
    state = np.zeros(14)
    action = state.copy()
    action[13] = 0.1024
    commands = checked_action(action, state, "right", max_joint_step=0.1, max_gripper_step=0.11)
    assert commands["right"][6] == 0.1
    assert action[13] == 0.1024


def test_checked_action_rejects_large_gripper_overshoot():
    state = np.zeros(14)
    action = state.copy()
    action[13] = 0.12
    with pytest.raises(ValueError, match="gripper prediction"):
        checked_action(action, state, "right", max_joint_step=0.1, max_gripper_step=0.11)


def test_limit_command_speed_caps_joints_and_gripper_per_control_period():
    previous = np.zeros(7)
    desired = np.array([1.0, -1.0, 0.001, 0.0, 0.0, 0.0, 0.1])
    limited = limit_command_speed(previous, desired, hz=25, max_joint_speed=0.25, max_gripper_speed=0.05)
    np.testing.assert_allclose(limited, [0.01, -0.01, 0.001, 0.0, 0.0, 0.0, 0.002])
