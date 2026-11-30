# 数据转换方式

本文记录仓库现有的数据转换入口。当前目录的主入口是 `convert_aloha_pick_place.py`，用于把 1126 ALOHA 原始 recording 转成 **LeRobot v2.1 image 数据集**。Pika 任务的转换入口在 `examples/realman_pika` 下，见文末索引。

## 1126 ALOHA：输入、输出与检查

输入目录包含 `episode0/episode0.hdf5`、`episode1/episode1.hdf5` 等 recording。HDF5 中的 `arm/jointStatePosition/puppetLeft|puppetRight` 组成 `observation.state`，`masterLeft|masterRight` 组成 `action`；原始夹爪值不改单位。`camera/color/front|left|right` 对应输出的 `observation.images.cam_high|cam_left|cam_right`。输出图像保留原始分辨率（现有数据集为 480×640×3），训练时才缩放为 224×224。

先检查原始目录，不写数据：

```bash
uv run --project visual_prompt/data --no-sync python visual_prompt/data/convert_aloha_pick_place.py \
  --input-dir /path/to/1126 --inspect
```

只输入一个 episode，并用 SAM3 输出原图/处理后对比视频，不保留 LeRobot 数据集。脚本默认从 `/inspire/hdd/project/robot-dna/czxs26220295/zehao/tools/foundation_model/sam3` 加载 checkpoint；把物体、目标描述替换为实际值：

```bash
uv run --project visual_prompt/data --no-sync python visual_prompt/data/convert_aloha_pick_place.py \
  --input-dir /path/to/1126 --episode-index 0 \
  --task "Pick up the object and place it in the target area" \
  --prompt-profile object_plus_target --selection-mode prompt \
  --object-query "small wooden cube" --goal-query "object" \
  --debug-video /path/to/preview/episode0_before_after.mp4
```

`--input-dir` 也可以直接指向 `episode0/`，此时可省略 `--episode-index`。父目录包含多条 episode 时必须指定 `--episode-index`。调试视频按 `cam_high`、`cam_left`、`cam_right` 各占一行，左侧原图、右侧处理后图；实际行数取决于 recording 中存在的相机。`--prompt-profile` 默认是 `none`；不启用 SAM3 时每行左右画面相同。SAM3 默认使用 CUDA；需要其他设备或 checkpoint 时分别传 `--sam3-device` 或 `--sam3-checkpoint`。目标文件已存在时须显式加 `--overwrite`。未指定 `--fps` 时从该 episode 的时间戳估算。

生成带视觉提示的视频时，终端会分别显示各相机的 SAM3 跟踪进度和视频逐帧写入进度。

转换脚本先在独立的 LeRobot v3 staging 目录写数据，再用 `lerobot_v21.py` 写出真正的 v2.1 metadata 和逐 episode Parquet；不能仅把 `meta/info.json` 的版本号改为 v2.1。输出包含 `meta/info.json`、`meta/tasks.jsonl`、`data/chunk-*/episode_*.parquet` 和 `pick_place_manifest.json`。manifest 记录原始 recording、所选机械臂和视觉提示参数。现有 `Zehao123/aloha_pick_place_30_v21` 的 manifest 记录 `raw_episode_count=30`、`arm=both`、`prompt_profile=none`。

## ALOHA 类型与命令

以下命令中的 `--output-root` 是 LeRobot 数据集根目录；`--repo-id` 需按实际输出命名。示例均写到新 repo id，避免覆盖已有数据。完整转换可能较久，应在 `tmux` 会话中运行，随后用 `tmux capture-pane` 或日志检查完成状态。首次开发或修改图像处理时，先用 `--episode-index 0` 处理一条，并用 `--preview-video` 保存原图/处理后对比视频。

| 类型 | 参数 | 结果 |
| --- | --- | --- |
| 无视觉提示，双臂 | `--arm both --prompt-profile none`（两者也是默认值） | 14 维 state/action：左臂 7 维后接右臂 7 维；相机图像不加提示。现有双臂配置和“遮罩左臂、只训练右臂”配置都使用这种数据。 |
| 无视觉提示，仅右臂或仅左臂 | `--arm right` 或 `--arm left`，并设 `--prompt-profile none` | 只输出所选臂的 7 维 state/action。**当前** `pi05_aloha_pick_place_30_v21_right_arm` 仍期望 14 维双臂数据并在训练/推理时遮罩左臂，不能直接接这个 7 维输出。 |
| 物体标记提示 | `--prompt-profile object_only` | SAM3 定位物体，在指定相机图像上以红色填充方框标记物体。 |
| 物体与目标提示 | `--prompt-profile object_plus_target` | 在红色物体方框之外，再用荧光绿色圆点标记放置目标。 |
| 轨迹提示 | `--prompt-profile trajectory` | 在物体方框之外，用绿色点列标记放置路径。 |

无提示双臂转换示例：

```bash
uv run --project visual_prompt/data --no-sync python visual_prompt/data/convert_aloha_pick_place.py \
  --input-dir /path/to/1126 \
  --output-root /path/to/lerobot \
  --repo-id Zehao123/pi05_aloha_pick_place_30_v21_example \
  --fps 30 --task "Pick up the object and place it in the target area" \
  --arm both --prompt-profile none \
  --preview-video /path/to/preview/aloha_episode0.mp4
```

物体与目标提示示例（先跑一条）：

```bash
uv run --project visual_prompt/data --no-sync python visual_prompt/data/convert_aloha_pick_place.py \
  --input-dir /path/to/1126 \
  --output-root /path/to/lerobot \
  --repo-id Zehao123/pi05_visualprompt_aloha_pick_place_30_v21_debug \
  --fps 30 --task "Pick up the object and place it in the target area" \
  --arm both --episode-index 0 \
  --prompt-profile object_plus_target \
  --object-query "object" --goal-query "placement area" \
  --preview-video /path/to/preview/aloha_visualprompt_episode0.mp4
```

视觉提示默认处理 `cam_high`、`cam_left`、`cam_right` 三路相机，对比视频也显示所有可用相机；如只需部分相机，可传 `--prompt-cameras cam_high cam_right`。`--selection-mode gripper` 根据开合事件选抓取/释放帧；`--selection-mode prompt` 只在第一帧根据 `--object-query` 和 `--goal-query` 用 SAM3 选中物体与目标，之后用 SAM3 Tracker 跟踪它们。两个描述必须能在每个相机的第一帧检出对应物体；例如先用 `object_only` 跑通物体，再为目标填写具体外观描述。`--prompt-profile none` 不加载 SAM3。覆盖已有数据集或预览视频须显式传 `--overwrite`。

输出数据集名称中的 episode 数应按**转换前的原始 recording 数**填写。只转换一条作调试时，仍保留原始总数 `30`，可在名称后加 `debug`；不能把筛选、切分后的输出 episode 数当作命名数量。

## Pika 任务的其他入口

| 数据类型 | 入口脚本 | 转换要点 |
| --- | --- | --- |
| collect blocks，无视觉提示 | `examples/realman_pika/collect_block/convert_pika_three_grasps_to_lerobot.py` | 从连续 recording 中按夹爪开合切出抓取 episode，并按颜色生成任务文本。 |
| collect blocks，recolor | `examples/realman_pika/collect_block/visualprompt_convert_pika_data_to_lerobot.py` | SAM3 分割目标并重着色相机图像，写入 LeRobot 数据。 |
| pull stick，无视觉提示 | `examples/realman_pika/pull_stick/convert_pika_data_to_lerobot.py` | 按稳定夹爪闭合和 TCP 轨迹切分 pull 事件。 |
| pull stick，keypoint | `examples/realman_pika/pull_stick/visualprompt_convert_all_pika_data_to_lerobot.py` | 按目录选择切分器，在木棍端点绘制关键点，输出 v2.1。 |
| pull stick，recolor | `examples/realman_pika/pull_stick/recolor_convert_all_pika_data_to_lerobot.py` | SAM3 跟踪木棍区域并重着色，输出 v2.1。 |

Pika 脚本的独立运行命令写在各脚本开头。处理前应以 `uv run --project examples/realman_pika --no-sync python <脚本> --help` 验证入口；新图像处理脚本还需选一条 episode 实跑、保存并检查前后对比视频。向已有 v2.1 image 数据集追加新数据时，先独立生成 v3 staging、转换为 v2.1，再用 `examples/realman_pika/merge_lerobot_v21_shards.py` 合并；不要用 LeRobot v3 loader 直接打开 v2.1 源数据。合并前核对 fps、robot type、features、tasks 和数据路径一致性，并保留 keypoint/recolor manifest。
