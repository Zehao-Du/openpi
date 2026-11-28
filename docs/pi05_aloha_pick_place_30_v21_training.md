# pi05 base 全量微调：1126 ALOHA pick-place

## 数据与模型

- 训练数据：`$HF_LEROBOT_HOME/Zehao123/aloha_pick_place_30_v21`，LeRobot v2.1，30 条原始 recording、16,700 帧、30 FPS。
- 本地预训练权重：`model/pi05_base/params`。
- `observation.state` 为 puppet 左臂 7 维加右臂 7 维；`action` 为 master 左臂 7 维加右臂 7 维。夹爪值保留原始单位，因此数据配置使用 `adapt_to_pi=False`。
- 模型输入使用 `observation.images.cam_high`，图像来自原始 front 相机。任务文本来自数据集的 `meta/tasks.jsonl`。

## 需要修改的文件

| 文件 | 修改内容 | 原因 |
| --- | --- | --- |
| `src/openpi/training/config.py` | 增加 `pi05_aloha_pick_place_30_v21` 与单 episode 调试配置；使用 `Pi0Config(pi05=True)`、本地 `pi05_base/params`、14 维 ALOHA 数据和 `adapt_to_pi=False`。 | 从 pi05 base 初始化全部参数，并保持原始夹爪单位。正式配置保留 AdamW 和 EMA，不设置冻结参数。 |
| `src/openpi/training/config.py` | 显式映射 `cam_high`、`state`、`action` 和 `prompt`；启用 `prompt_from_task=True`。 | ALOHA 默认图像键 `observation.images.top` 与数据集不符；Repack 必须保留任务文本，否则 tokenization 报 `Prompt is required`。 |
| `src/openpi/training/config.py`、`scripts/train.py` | 调试配置用 8 帧动作预测、64 个 token、无动量 SGD、bfloat16 可训练参数；训练日志把 bfloat16 指标转成 Python float。 | 单张 4090 无法容纳原始 float32 全参数 AdamW 一步训练；NumPy bfloat16 标量不能直接用 `:.4f` 格式化。正式配置保持原始序列长度、float32 参数、AdamW。 |
| `scripts/job_on_qz/aloha_pick_place/pi05_aloha_pick_place_30_v21/train.sh` | 按 `scripts/job_on_qz/collect_block` 的格式设置工作目录、conda、`OPENPI_ROOT`、`PATH`、`HF_LEROBOT_HOME`、`WANDB_MODE`、`ConfigName` 和 `LogName`，再依次计算 norm stats 与启动训练。 | 交 job 时直接运行脚本，`Logs/train` 保存完整日志；训练命令显式传 `--overwrite`，时间戳实验名避免覆盖旧实验。 |

数据集由 `visual_prompt/data/convert_aloha_pick_place.py` 生成。它先写入 v3 staging，再输出真正的 v2.1 格式；不要用 LeRobot v3 loader 读取这个 v2.1 数据集。

## 4090 调试

单 episode 调试集：`/tmp/openpi_1126_vp_project/local/pi05_aloha_pick_place_30_v21`，631 帧。`pi05_aloha_pick_place_30_v21_debug_h8` 读取同一 pi05 base 权重、训练全部模型参数、batch size 1、训练 1 步，不使用 EMA。原始长度的 AdamW 和无动量 SGD 都在这张 4090 上显存不足；仅缩短序列后，float32 参数仍显存不足。最终调试配置使用 8 帧动作预测、64 个 token 和 bfloat16 可训练参数。正式配置仍使用动作预测长度 50、token 长度 200、float32 参数、AdamW 和 EMA。

本机验证时使用以下调试命令：

```bash
export CUDA_VISIBLE_DEVICES=1
export HF_LEROBOT_HOME=/tmp/openpi_1126_vp_project
uv run --project . --no-sync python scripts/compute_norm_stats.py \
  --config-name pi05_aloha_pick_place_30_v21_debug_h8
uv run --project . --no-sync python scripts/train.py pi05_aloha_pick_place_30_v21_debug_h8 \
  --exp-name=one_episode_4090_h8 --overwrite
```

调试用 norm stats 写到 `assets/pi05_aloha_pick_place_30_v21_debug_h8/local/pi05_aloha_pick_place_30_v21/norm_stats.json`。调试 checkpoint 写到 `checkpoints/pi05_aloha_pick_place_30_v21_debug_h8/one_episode_4090_h8`。该 norm stats 已计算完成，重复调试时可直接运行训练命令。

本机 4090 验证结果（2026-11-27）：使用第二张卡，第 0 步 `loss=0.3065`、`grad_norm=8.0625`，`checkpoints/pi05_aloha_pick_place_30_v21_debug_h8/one_episode_4090_h8/0` 成功写入约 9 GB 的参数和训练状态。日志保存在 `scripts/job_on_qz/aloha_pick_place/pi05_aloha_pick_place_30_v21/logs/pi05_aloha_20261127_083217.log`。这验证了单 episode 的读取、任务文本、norm stats、pi05 base 权重加载、全参数前后向、指标记录和 checkpoint 保存。单步 bfloat16 SGD 仅用于验证路径，不用于正式收敛判断。

## H100/H200 正式运行

在 4 卡或 8 卡交互式 job 内直接运行以下命令。脚本在前台执行，实时输出并保存到 `Logs/train/<时间戳实验名>.log`。

```bash
cd /inspire/hdd/project/robot-dna/czxs26220295/zehao/openpi
bash scripts/job_on_qz/aloha_pick_place/pi05_aloha_pick_place_30_v21/train.sh
```

全局 batch size 为 32，FSDP 分片数自动取可见 GPU 数（4 或 8），训练 20,000 步。脚本内固定 `HF_LEROBOT_HOME` 为当前数据集根目录；首次运行会计算完整数据集的 norm stats，再次运行如果统计文件已存在则跳过。训练检查点写到 `checkpoints/pi05_aloha_pick_place_30_v21/<时间戳实验名>`。如需改变路径、实验名、batch size 或训练步数，按 `collect_block` job 文件的用法直接编辑此脚本。脚本的训练命令显式包含 `--overwrite`。

4/8 卡 H100/H200 的实际训练尚需在对应机器上执行并检查首步 loss 与 checkpoint；本机 4090 验证只覆盖单 episode 调试路径，不能证明正式配置的吞吐、显存和收敛情况。

当前 2 卡机器上的正式脚本预检已验证数据路径和日志写入；设备数检查输出 `Expected 4 or 8 visible H100/H200 GPUs; found 2`，因此在计算正式 norm stats 和启动正式训练前退出。
