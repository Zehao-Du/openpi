"""Run pi05 on the AgileX ALOHA Piper-X ROS 2 robot.

On the GPU host:
VIRTUAL_ENV=/home/agilex/miniforge3/envs/openpi PYTHONPATH="$PWD/src" \
uv run --project . --no-sync --active python scripts/serve_policy.py \
  --default-prompt "Pick up the object and place it in the target area" \
  policy:checkpoint --policy.config pi05_aloha_pick_place_30_v21_right_arm \
  --policy.dir /home/agilex/users/zehao/openpi/checkpoints/pi05_aloha_pick_place_30_v21_right_arm_20261129_165152/19999

On the robot, after starting cameras and Piper nodes (see README.md):
source /opt/ros/humble/setup.bash
source /home/agilex/miniforge3/etc/profile.d/conda.sh
conda activate aloha
python examples/aloha_piperx/run_inference.py \
  --host GPU_HOST --model-arm right --steps 90 --action-repeat 3 \
  --max-joint-speed 0.2 --max-gripper-speed 0.02
Add --execute after checking dry-run output and the command topic subscribers.
"""

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np

# Direct execution places only this example directory on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packages" / "openpi-client" / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bridge import checked_action
from bridge import limit_command_speed
from bridge import make_observation
from bridge import ros_rgb_image


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="pi05 ALOHA Piper-X ROS 2 inference")
    parser.add_argument("--host", required=True, help="GPU policy server IP or hostname")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", default="Pick up the object and place it in the target area")
    parser.add_argument("--steps", type=int, default=300, help="Maximum control periods in this run")
    parser.add_argument("--hz", type=float, default=30.0)
    parser.add_argument(
        "--action-repeat", type=int, default=2, help="Control periods per model action; larger is slower"
    )
    parser.add_argument("--max-joint-speed", type=float, default=0.25, help="Maximum joint target speed, rad/s")
    parser.add_argument("--max-gripper-speed", type=float, default=0.03, help="Maximum gripper target speed, m/s")
    parser.add_argument(
        "--action-horizon", type=int, default=25, help="Actions to execute per policy request; pi05 has 50"
    )
    parser.add_argument("--model-arm", choices=("right",), default="right")
    parser.add_argument("--camera-topic", default="/camera_f/color/image_raw")
    parser.add_argument("--right-camera-topic", default="/camera_r/color/image_raw")
    parser.add_argument("--left-feedback-topic", default="/puppet/joint_left")
    parser.add_argument("--right-feedback-topic", default="/puppet/joint_right")
    parser.add_argument("--left-command-topic", default="/joint_left_states")
    parser.add_argument("--right-command-topic", default="/joint_right_states")
    parser.add_argument(
        "--max-state-age", type=float, default=0.5, help="Maximum age of any required ROS input, seconds"
    )
    parser.add_argument(
        "--input-timeout", type=float, default=15.0, help="Time to wait for the first ROS inputs, seconds"
    )
    parser.add_argument(
        "--max-joint-step", type=float, default=0.15, help="Largest command deviation from feedback, rad"
    )
    parser.add_argument(
        "--max-gripper-step", type=float, default=0.11, help="Largest gripper deviation from feedback, m"
    )
    parser.add_argument(
        "--execute", action="store_true", help="Publish model actions; without this only log predictions"
    )
    args = parser.parse_args(argv)
    if args.steps < 1 or args.hz <= 0 or args.action_repeat < 1 or not 1 <= args.action_horizon <= 50:
        parser.error("steps, hz, and action-repeat must be positive; action-horizon must be 1..50")
    if min(
        args.max_state_age,
        args.input_timeout,
        args.max_joint_step,
        args.max_gripper_step,
        args.max_joint_speed,
        args.max_gripper_speed,
    ) <= 0:
        parser.error("input timeout, state age, action limits, and speed limits must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        from openpi_client import action_chunk_broker
        from openpi_client import websocket_client_policy
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image, JointState
    except ImportError as exc:
        raise SystemExit(
            "The client needs ROS 2 Python 3.10 and openpi-client dependencies in the same environment"
        ) from exc

    class PiperNode(Node):
        def __init__(self) -> None:
            super().__init__("openpi_piperx_inference")
            self.lock = threading.Lock()
            self.latest: dict[str, tuple[object, float]] = {}
            self._input_subscriptions = [
                self.create_subscription(
                    Image, args.camera_topic, lambda msg: self.receive("camera", msg), qos_profile_sensor_data
                ),
                self.create_subscription(
                    JointState, args.left_feedback_topic, lambda msg: self.receive("left", msg), qos_profile_sensor_data
                ),
                self.create_subscription(
                    JointState,
                    args.right_feedback_topic,
                    lambda msg: self.receive("right", msg),
                    qos_profile_sensor_data,
                ),
            ]
            if args.model_arm == "right":
                self._input_subscriptions.append(
                    self.create_subscription(
                        Image,
                        args.right_camera_topic,
                        lambda msg: self.receive("right_camera", msg),
                        qos_profile_sensor_data,
                    )
                )
            self._command_publishers = {
                "left": self.create_publisher(JointState, args.left_command_topic, 10),
                "right": self.create_publisher(JointState, args.right_command_topic, 10),
            }

        def receive(self, key: str, message: object) -> None:
            with self.lock:
                self.latest[key] = message, time.monotonic()

        def snapshot(self) -> dict | None:
            with self.lock:
                messages = self.latest.copy()
            required = {"camera", "left", "right"}
            if args.model_arm == "right":
                required.add("right_camera")
            if not required <= messages.keys():
                return None
            now = time.monotonic()
            stale = [key for key in required if now - messages[key][1] > args.max_state_age]
            if stale:
                raise RuntimeError(f"Stale ROS inputs: {', '.join(stale)}")
            image_msg = messages["camera"][0]
            rgb = ros_rgb_image(image_msg)
            left = np.asarray(messages["left"][0].position, dtype=np.float32)
            right = np.asarray(messages["right"][0].position, dtype=np.float32)
            if len(left) < 7 or len(right) < 7:
                raise ValueError("Piper feedback must contain six joint angles and one gripper opening per arm")
            right_rgb = ros_rgb_image(messages["right_camera"][0]) if args.model_arm == "right" else None
            return make_observation(rgb, left[:7], right[:7], args.prompt, args.model_arm, right_rgb=right_rgb)

        def publish(self, commands: dict[str, np.ndarray]) -> None:
            for arm in commands:
                if self._command_publishers[arm].get_subscription_count() < 1:
                    raise RuntimeError(f"No subscriber on {self._command_publishers[arm].topic_name}")
            for arm, positions in commands.items():
                message = JointState()
                message.header.stamp = self.get_clock().now().to_msg()
                message.name = [f"joint{i}" for i in range(7)]
                message.position = [float(value) for value in positions]
                self._command_publishers[arm].publish(message)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port)
    policy = action_chunk_broker.ActionChunkBroker(client, action_horizon=args.action_horizon)
    logging.info("Server metadata: %s", client.get_server_metadata())
    rclpy.init()
    node = PiperNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        logging.info("Waiting for required camera images and both puppet joint states")
        input_deadline = time.monotonic() + args.input_timeout
        while node.snapshot() is None:
            if time.monotonic() >= input_deadline:
                raise TimeoutError("Missing required camera image or puppet joint feedback")
            time.sleep(0.1)
        logging.info(
            "Inference started: model_arm=%s, execute=%s, action_repeat=%d, joint_speed=%.3f rad/s, "
            "gripper_speed=%.3f m/s",
            args.model_arm,
            args.execute,
            args.action_repeat,
            args.max_joint_speed,
            args.max_gripper_speed,
        )
        dry_run_limit_violations = 0
        predicted_action = None
        previous_command = None
        for index in range(args.steps):
            step_started = time.monotonic()
            observation = node.snapshot()
            if observation is None:
                raise RuntimeError("Lost ROS inputs")
            if index % args.action_repeat == 0:
                prediction = policy.infer(observation)
                predicted_action = np.asarray(prediction["actions"])
                if predicted_action.shape != (14,) or not np.isfinite(predicted_action).all():
                    raise ValueError(f"Invalid policy action at step {index}: shape={predicted_action.shape}")
            # Re-check feedback after a possibly slow network/model inference.
            latest = node.snapshot()
            if latest is None:
                raise RuntimeError("Lost ROS inputs")
            try:
                commands = checked_action(
                    predicted_action,
                    latest["state"],
                    args.model_arm,
                    max_joint_step=args.max_joint_step,
                    max_gripper_step=args.max_gripper_step,
                )
            except ValueError as exc:
                if args.execute:
                    raise
                dry_run_limit_violations += 1
                if dry_run_limit_violations == 1:
                    logging.warning("Dry run action limit first exceeded at step %d: %s", index, exc)
                commands = {"right": predicted_action[7:14]}
            if args.execute:
                measured = latest["state"][7:14]
                limited = limit_command_speed(
                    measured if previous_command is None else previous_command,
                    commands["right"],
                    hz=args.hz,
                    max_joint_speed=args.max_joint_speed,
                    max_gripper_speed=args.max_gripper_speed,
                )
                # Keep the existing feedback jump limit even after the speed limit.
                limited_action = latest["state"].copy()
                limited_action[7:14] = limited
                checked_action(
                    limited_action,
                    latest["state"],
                    args.model_arm,
                    max_joint_step=args.max_joint_step,
                    max_gripper_step=args.max_gripper_step,
                )
                node.publish({"right": limited})
                previous_command = limited
            elif index % 30 == 0:
                logging.info(
                    "Dry run step %d: %s", index, {arm: np.round(value, 4).tolist() for arm, value in commands.items()}
                )
            time.sleep(max(0.0, 1.0 / args.hz - (time.monotonic() - step_started)))
        if not args.execute:
            logging.info("Dry run complete: %d steps, %d action limit violations", args.steps, dry_run_limit_violations)
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=2)


if __name__ == "__main__":
    main()
