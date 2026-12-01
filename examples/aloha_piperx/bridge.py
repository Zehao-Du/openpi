"""Pure data conversion for the Piper-X ROS 2 pi05 client."""

import numpy as np

from openpi_client import image_tools


ARM_SLICES = {"left": slice(0, 7), "right": slice(7, 14)}


def ros_rgb_image(message: object) -> np.ndarray:
    """Decode a raw ROS Image without cv_bridge, including row padding and BGR input."""
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"Expected rgb8 or bgr8 ROS image, got {message.encoding!r}")
    if message.height < 1 or message.width < 1 or message.step < message.width * 3:
        raise ValueError("Invalid ROS image dimensions or row stride")
    pixels = np.frombuffer(message.data, dtype=np.uint8)
    if pixels.size != message.height * message.step:
        raise ValueError("ROS image byte count does not match dimensions")
    rows = pixels.reshape(message.height, message.step)
    image = rows[:, : message.width * 3].reshape(message.height, message.width, 3)
    if message.encoding == "bgr8":
        image = image[:, :, ::-1]
    return np.ascontiguousarray(image)


def _policy_image(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected HWC uint8 RGB image, got {rgb.shape} {rgb.dtype}")
    return np.moveaxis(image_tools.resize_with_pad(rgb, 224, 224), -1, 0)


def make_observation(
    rgb: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    prompt: str,
    model_arm: str,
    *,
    right_rgb: np.ndarray | None = None,
) -> dict:
    """Build the ALOHA input with the right-arm checkpoint's state and camera mapping."""
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    if left.shape != (7,) or right.shape != (7,):
        raise ValueError(f"Expected 7 positions per arm, got {left.shape} and {right.shape}")
    state = np.concatenate((left, right))
    if not np.isfinite(state).all():
        raise ValueError("Joint feedback contains non-finite values")
    images = {"cam_high": _policy_image(rgb)}
    if model_arm == "right":
        if right_rgb is None:
            raise ValueError("Right-arm checkpoint requires the right wrist camera")
        state[:7] = 0.0
        images["cam_right_wrist"] = _policy_image(right_rgb)
    elif model_arm != "both":
        raise ValueError(f"Unknown model arm: {model_arm}")
    return {"images": images, "state": state, "prompt": prompt}


def checked_action(
    action: np.ndarray,
    state: np.ndarray,
    control_arm: str,
    *,
    max_joint_step: float,
    max_gripper_step: float,
) -> dict[str, np.ndarray]:
    """Check an absolute 14-D model action before publishing selected arm commands."""
    action = np.asarray(action, dtype=np.float64)
    state = np.asarray(state, dtype=np.float64)
    if action.shape != (14,) or state.shape != (14,):
        raise ValueError(f"Expected 14-D action and state, got {action.shape} and {state.shape}")
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError("Action or feedback contains non-finite values")
    if control_arm not in ("left", "right", "both"):
        raise ValueError(f"Unknown control arm: {control_arm}")

    arms = ("left", "right") if control_arm == "both" else (control_arm,)
    commands = {}
    for arm in arms:
        segment = ARM_SLICES[arm]
        desired = action[segment].copy()
        measured = state[segment]
        if not -0.01 <= desired[6] <= 0.11:
            raise ValueError(f"{arm} gripper prediction is outside the supported 0 to 0.1 m range: {desired[6]:.4f}")
        desired[6] = np.clip(desired[6], 0.0, 0.1)
        if np.max(np.abs(desired[:6] - measured[:6])) > max_joint_step:
            raise ValueError(f"{arm} joint command exceeds {max_joint_step:g} rad from measured feedback")
        if abs(desired[6] - measured[6]) > max_gripper_step:
            raise ValueError(f"{arm} gripper command exceeds {max_gripper_step:g} m from measured feedback")
        commands[arm] = desired
    return commands


def limit_command_speed(
    previous: np.ndarray,
    desired: np.ndarray,
    *,
    hz: float,
    max_joint_speed: float,
    max_gripper_speed: float,
) -> np.ndarray:
    """Limit one seven-position command's change during a control period."""
    previous = np.asarray(previous, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    if previous.shape != (7,) or desired.shape != (7,):
        raise ValueError(f"Expected 7-D Piper commands, got {previous.shape} and {desired.shape}")
    if not np.isfinite(previous).all() or not np.isfinite(desired).all():
        raise ValueError("Piper command contains non-finite values")
    if hz <= 0 or max_joint_speed <= 0 or max_gripper_speed <= 0:
        raise ValueError("Control frequency and speed limits must be positive")
    per_step_limit = np.array([max_joint_speed / hz] * 6 + [max_gripper_speed / hz])
    return previous + np.clip(desired - previous, -per_step_limit, per_step_limit)
