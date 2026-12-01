# pi05 on AgileX ALOHA Piper-X (ROS 2)

This example uses the ROS 2 Piper-X hardware flow from `aloha_readme.md`. The GPU host runs the existing openpi WebSocket policy server. With `--model-arm right`, the robot client subscribes to the front and right RGB cameras and both puppet arms, then publishes absolute joint targets only for the right arm. The ACT and LeRobot inference scripts in the hardware manual cannot load pi05 checkpoints.

## Data and controls

The `pi05_aloha_pick_place_30_v21_right_arm` policy uses 14 values in this order: six left joint angles, left gripper opening, six right joint angles, right gripper opening. Angles are radians and gripper openings are metres. The right-arm checkpoint's normalization statistics show **zero padding in all seven left-arm dimensions**. By default the client sends zeros for those dimensions and controls only the right arm. The front RGB image maps to `cam_high`; the right RGB image maps to `cam_right_wrist`, matching the right-arm training config. The ROS 2 topics default to `/camera_f/color/image_raw`, `/camera_r/color/image_raw`, `/puppet/joint_left`, and `/puppet/joint_right`. Command topics default to `/joint_left_states` and `/joint_right_states`, matching the local Piper `simple_controller.py`; override them if your installation differs.

This entry point accepts `--model-arm right` for the downloaded right-arm checkpoint. The code does not reset or home the robot. Without `--execute`, it logs predictions and counts action limit violations; the robot does not follow predicted actions during this check. With `--execute`, it stops on stale inputs, missing command subscribers, invalid outputs, or large jumps.

At the default `--hz 30`, each control period is about 33 ms. `--action-repeat` holds each model action for multiple periods, slowing playback; `--max-joint-speed` and `--max-gripper-speed` cap how far each published target can move per period. The defaults are 2 periods per action, 0.25 rad/s per joint, and 0.03 m/s for the gripper. Speed caps apply when `--execute` publishes commands; the read-only run logs the policy targets. `--steps` counts control periods, so 90 steps at 30 Hz last about 3 seconds. Increase `--steps` for a full task when using more repeats. A lower `--hz` alone reduces the publication rate but does not cap target jumps.

## Start

On the robot, power off the master arms as required by the hardware manual. Start the cameras and Piper nodes using that manual's commands, or the local `data_collect/start_devices.sh`. Check that the required input topics publish continuously and that the command topic has a subscriber:

```bash
source /opt/ros/humble/setup.bash
ros2 topic hz /camera_f/color/image_raw
ros2 topic hz /camera_r/color/image_raw
ros2 topic hz /puppet/joint_left
ros2 topic hz /puppet/joint_right
ros2 topic info /joint_right_states
```

Press `Ctrl+C` after each `ros2 topic hz` check before running the next command.

On the GPU host, use the extracted checkpoint's **step directory** containing `params/` and `assets/`. From the openpi repository root:

```bash
VIRTUAL_ENV=/home/agilex/miniforge3/envs/openpi PYTHONPATH="$PWD/src" \
  uv run --project . --no-sync --active python scripts/serve_policy.py \
  --default-prompt 'Pick up the object and place it in the target area' \
  policy:checkpoint \
  --policy.config pi05_aloha_pick_place_30_v21_right_arm \
  --policy.dir /home/agilex/users/zehao/openpi/checkpoints/pi05_aloha_pick_place_30_v21_right_arm_20261129_165152/19999
```

On the robot, source ROS 2 and use the local `aloha` Python 3.10 conda environment. The client decodes raw `rgb8` or `bgr8` ROS images without `cv_bridge`. This machine already has `openpi-client` installed into `aloha`; on another machine, install it once:

```bash
source /home/agilex/miniforge3/etc/profile.d/conda.sh
conda activate aloha
python -m pip install -e packages/openpi-client
```

From the openpi repository root, start with a read-only run. Replace `GPU_HOST` with the server IP, or use `127.0.0.1` when both processes run on this machine:

```bash
source /opt/ros/humble/setup.bash
source /home/agilex/miniforge3/etc/profile.d/conda.sh
conda activate aloha
python examples/aloha_piperx/run_inference.py \
  --host GPU_HOST --model-arm right --steps 90 --action-repeat 3 \
  --max-joint-speed 0.2 --max-gripper-speed 0.02
```

Once the observed predictions, topic mapping, and action units are checked, run a short, slower motion trial:

```bash
python examples/aloha_piperx/run_inference.py \
  --host GPU_HOST --model-arm right --steps 90 --action-repeat 3 \
  --max-joint-speed 0.2 --max-gripper-speed 0.02 --execute
```

If the arm still moves too fast, reduce the speed limits. The client stops if the model target or published command exceeds the feedback jump limit; this can happen when a slow command falls behind the predicted trajectory.

The GPU host uses uv; the robot client uses its local conda and ROS 2 environment. The GPU host command sets `PYTHONPATH` so it imports this checkout's training config even when another copy of openpi is installed. The right-arm checkpoint was loaded on a 4090 with the right-arm config; front and right camera test images returned a finite `(50, 14)` action chunk.


## for short

terminal 1
```bash
# running at /home/agilex/users/zehao/openpi
VIRTUAL_ENV=/home/agilex/miniforge3/envs/openpi PYTHONPATH="$PWD/src" \
  uv run --project . --no-sync --active python scripts/serve_policy.py \
  --default-prompt 'Pick up the object and place it in the target area' \
  policy:checkpoint \
  --policy.config pi05_aloha_pick_place_30_v21_right_arm \
  --policy.dir /home/agilex/users/zehao/openpi/checkpoints/pi05_aloha_pick_place_30_v21_right_arm_20261129_165152/19999
```

terminal 2
```bash
python examples/aloha_piperx/run_inference.py \
  --host 127.0.0.1 --model-arm right \
  --steps 30
```
