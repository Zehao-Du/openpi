# π₀.₅ 推理伪代码

本文对应仓库的 JAX `Pi0.sample_actions`，以及 `pi05_aloha` 策略的输入、输出处理。`num_steps` 是**每帧动作生成的去噪步数**，默认值为 10；它不是 episode 的帧数。

```text
函数 infer(原始观测, num_steps=10):
    # Policy.infer：将机器人观测变为模型输入
    图像、状态、文本 = 读取当前帧的相机图像、qpos 和任务提示词
    图像 = 调整大小并变换到模型使用的数值范围
    状态 = 按当前机器人配置归一化
    文本 token = tokenize(提示词, 状态)  # π₀.₅ 可将状态编码进离散 token
    obs = {图像, 图像 mask, 状态, 文本 token, 文本 mask}

    # Pi0.sample_actions：每次推理只执行一次的前缀计算
    obs = preprocess_observation(obs)
    x = 标准正态噪声，形状为 [batch, action_horizon, action_dim]
    dt = -1 / num_steps

    图像 token = []
    对 obs 中的每路图像:
        图像 token += SigLIP 图像编码器(图像)
    文本嵌入 = Gemma.embed(文本 token)
    前缀 token = concat(图像 token, 文本嵌入)
    前缀 mask、位置 = 根据图像 mask 和文本 mask 构造
    _, 前缀 KV 缓存 = Gemma(前缀 token, 前缀 mask, 位置)

    # 流匹配采样：从 t=1 的噪声逐步走到 t=0 的动作
    t = 1
    重复 num_steps 次:
        动作 token = action_in_proj(x)
        时间嵌入 = sincos(t)
        adaRMS 条件 = swish(time_mlp_out(swish(time_mlp_in(时间嵌入))))
        后缀 token = 动作 token

        后缀 mask、位置 = 构造后缀内部注意力及前缀注意力
        后缀输出 = Gemma 动作专家(
            后缀 token,
            后缀 mask、位置,
            前缀 KV 缓存,
            adaRMS 条件,
        )
        速度 v = action_out_proj(后缀输出)
        x = x + dt * v
        t = t + dt

    归一化动作序列 = x
    动作序列 = 反归一化并转换回机器人动作格式(归一化动作序列)
    返回 动作序列
```

前缀 KV 缓存只计算一次，并在每个去噪步复用。代码中的采样循环由 `jax.lax.while_loop` 实现；上面的“重复”用于表达其逻辑。模型预测的是速度 `v`，每步按 `dt = -1 / num_steps` 更新动作，而不是直接输出最终动作。

## 与计时 JSON 的对应关系

| JSON 字段 | 计时范围 |
| --- | --- |
| `frame_load_ms` | 从 HDF5 读取当前帧并解码 JPEG；位于模型推理之外。 |
| `input_prepare_ms` | 策略输入变换、分词、归一化和构造模型观测。 |
| `stages_ms.image_encoder` | 所有相机图像的 SigLIP 编码。 |
| `stages_ms.text_embedding` | 文本 token 的 Gemma 嵌入。 |
| `stages_ms.prefix_transformer` | 前缀 Transformer 计算及 KV 缓存构建。 |
| `stages_ms.action_time_embedding` | 全部去噪步的动作投影、时间嵌入与 adaRMS 条件构建之和。 |
| `stages_ms.action_expert` | 全部去噪步的后缀 Transformer、速度投影与动作更新之和。 |
| `steps_ms` | 每个去噪步的上述两个后缀阶段耗时。 |
| `standard_policy_infer_ms` | 一次完整 `Policy.infer` 的耗时，包含输入和输出变换；不包含 HDF5 读取与 JPEG 解码。 |

分阶段计时会在每个阶段后同步 GPU，因此 `staged_total_ms` 与 `standard_policy_infer_ms` 不必相等。当前 `episode_0` 基准测试使用 `pi05_aloha` 配置、三路图像、14 维 `qpos` 和脚本指定的提示词；这份伪代码描述的是该配置下的推理路径。
