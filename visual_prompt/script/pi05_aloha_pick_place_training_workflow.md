# 1126 ALOHA 数据集的 pi05 训练脚本开发流程

本文记录 `scripts/job_on_qz/aloha_pick_place/pi05_aloha_pick_place_30_v21/train.sh` 从数据检查、单卡调试到正式 job 脚本的开发过程。正式训练脚本按 `scripts/job_on_qz/collect_block` 的格式编写，直接在交 job 的交互式终端运行，不启动或依赖 tmux。

## 1. 确认输入和训练目标

| 项目 | 开发时确认的值 |
| --- | --- |
| LeRobot 数据集 | `$HF_LEROBOT_HOME/Zehao123/aloha_pick_place_30_v21`，v2.1，30 条原始 recording，16,700 帧，30 FPS |
| 状态与动作 | 14 维；state 为 puppet 左臂、右臂关节位置，action 为 master 左臂、右臂关节位置 |
| 图像与文本 | `observation.images.cam_high` 来自 front 相机；任务文本在 `meta/tasks.jsonl` |
| 预训练权重 | `model/pi05_base/params` |
| 正式目标 | pi05 base 全参数微调，AdamW、EMA、全局 batch size 32、20,000 步，4 或 8 张 H100/H200 上使用 FSDP |

夹爪值在转换时保留了原始单位，因此配置使用 `adapt_to_pi=False`，并为这份数据集计算自己的 norm stats。正式配置没有设置冻结过滤器，默认训练全部模型参数。

## 2. 编写训练配置

在 `src/openpi/training/config.py` 增加两个 `TrainConfig`：

- `pi05_aloha_pick_place_30_v21`：完整数据集、`Pi0Config(pi05=True)`、本地 pi05 base 权重、AdamW 和 EMA，用于 4/8 卡正式训练。
- `pi05_aloha_pick_place_30_v21_debug_h8`：单 episode 调试集、batch size 1、训练 1 步，用于 4090 跑通数据到 checkpoint 的路径。

两者均使用 `LeRobotAlohaDataConfig(adapt_to_pi=False)`、`DataConfig(prompt_from_task=True)`，并显式将以下字段送入模型：

```text
images.cam_high <- observation.images.cam_high
state           <- observation.state
actions         <- action
prompt          <- prompt
```

必须显式映射图像键，因为 ALOHA 默认配置读取 `observation.images.top`。`prompt_from_task=True` 会从 LeRobot task 生成 `prompt`；`RepackTransform` 也必须保留它，否则 tokenization 会报 `Prompt is required`。

## 3. 在 4090 上验证一条 episode

调试输入是独立的单 episode v2.1 数据集：`/tmp/openpi_1126_vp_project/local/pi05_aloha_pick_place_30_v21`，包含 631 帧。开发时先运行 `scripts/compute_norm_stats.py --config-name pi05_aloha_pick_place_30_v21_debug_h8`，再运行 `scripts/train.py pi05_aloha_pick_place_30_v21_debug_h8 --exp-name=one_episode_4090_h8 --overwrite`。`HF_LEROBOT_HOME` 指向 `/tmp/openpi_1126_vp_project`，`CUDA_VISIBLE_DEVICES=1` 选择当时空闲的 4090。

调试中遇到的问题与修改：

| 现象 | 原因 | 修改 |
| --- | --- | --- |
| `KeyError: observation.images.top` | 默认 ALOHA 图像键与数据集不一致 | 在两个配置里映射 `cam_high` |
| `ValueError: Prompt is required` | Repack 丢掉了从任务生成的 prompt | 在两个配置里加入 `"prompt": "prompt"` |
| `RESOURCE_EXHAUSTED` | 单张 4090 无法容纳原始 float32 全参数 AdamW 步；无动量 SGD 和仅缩短序列也仍不足 | 仅调试配置改为 8 帧 action horizon、64 个 token、无动量 SGD、bfloat16 可训练参数，并关闭 EMA |
| `Unknown format code 'f' for object of type 'str'` | NumPy bfloat16 标量不能直接使用 `:.4f` 格式化 | 在 `scripts/train.py` 中把汇总指标转成 Python `float` 再打印 |

最后一次单步调试在 2026-11-27 产生 `loss=0.3065`、`grad_norm=8.0625`，并观察到约 9 GB 的 checkpoint 成功保存，包含参数、训练状态和 norm stats。该次运行产生的 checkpoint 和成功日志目前不在工作区；这些数值是开发时记录，不代表当前可直接读取的产物。bfloat16 SGD 只验证完整训练路径，不用于判断正式 AdamW 训练的收敛效果。

## 4. 写正式 job 脚本

`train.sh` 按 `collect_block` 的 job 文件组织：

1. 使用 `/bin/bash -lc`，进入仓库，加载 conda，并设置 `OPENPI_ROOT`、`PATH`、`HF_LEROBOT_HOME`、`WANDB_MODE=offline`。
2. 指定 `ConfigName=pi05_aloha_pick_place_30_v21`、数据集 `RepoId` 和带时间戳的 `LogName`，把完整输出保存到 `Logs/train/${LogName}.log`。
3. 检查数据集元数据和本地 pi05 base 权重；用 JAX 统计可见 GPU，要求恰好 4 或 8 张，并把该数量传给 `--fsdp-devices` 和 `--num-workers`。脚本检查卡数，不检查 GPU 型号；需在分配了 H100/H200 的 job 中运行。
4. 如果完整数据集的 norm stats 不存在，先运行 `uv run --project . --no-sync python scripts/compute_norm_stats.py --config-name=${ConfigName}`；已有统计文件时跳过，避免覆盖。
5. 运行 `uv run --project . --no-sync python scripts/train.py ${ConfigName}`，传入 `--exp-name=${LogName}`、GPU 参数和显式的 `--overwrite`。时间戳实验名避免复用旧实验目录。

脚本直接在前台运行。若需修改路径、训练步数或 batch size，按 `collect_block` job 文件的用法直接编辑 `train.sh`。

## 5. 验证与正式运行

`bash -n train.sh` 和训练 Python 文件的 Ruff 检查通过。在当前只有 2 张可见 GPU 的机器上直接运行正式脚本，数据路径与日志写入正常，并在预处理和训练前按预期退出：`Expected 4 or 8 visible H100/H200 GPUs; found 2`。

在分配了 4 或 8 张 H100/H200 的交互式 job 中执行：

```bash
cd /inspire/hdd/project/robot-dna/czxs26220295/zehao/openpi
bash scripts/job_on_qz/aloha_pick_place/pi05_aloha_pick_place_30_v21/train.sh
```

4/8 卡正式训练尚未在对应机器上实测。提交 job 后应检查 `Logs/train/<时间戳实验名>.log` 中的首步 loss、显存状态和首次 checkpoint；4090 单 episode 调试不等同于正式配置的吞吐、显存或收敛验证。

## 文件清单

- `visual_prompt/data/convert_aloha_pick_place.py`：从原始 1126 episode 目录生成 LeRobot v2.1 数据集。
- `src/openpi/training/config.py`：正式和单 episode 调试配置，以及调试用参数 dtype 选项。
- `scripts/train.py`：调试时的 bfloat16 参数存储和指标格式处理。
- `scripts/job_on_qz/aloha_pick_place/pi05_aloha_pick_place_30_v21/train.sh`：直接运行的 4/8 卡正式训练脚本。
- `docs/pi05_aloha_pick_place_30_v21_training.md`：数据、配置和运行命令的操作说明。
