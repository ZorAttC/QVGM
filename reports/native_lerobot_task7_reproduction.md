# SmolVLA 原生接口复现 LIBERO-Spatial Task 7

## 目标

使用 LeRobot 原生 `lerobot-train`、原生 `LeRobotDataset`、原生
`SmolVLAPolicy` 和 processor pipeline 复现
`reports/libero_smolvla_task7_guide.md` 中的单任务 SFT 与 50-state 闭环结果。

目标任务：

```text
LIBERO-Spatial task 7
pick up the black bowl on the stove and place it on the plate
```

## 固定环境

```text
LeRobot: 0.4.1 (a5b29d4)
PyTorch: 2.8.0+rocm6.4
GPU target: AMD gfx1100
Python: 3.11.15
dtype / mixed precision: BF16
```

原生隔离环境：

```text
/workspace/QVGM/.venv-lerobot-native
```

LeRobot checkout：

```text
/workspace/lerobot-native
```

## 数据

官方原始 HDF5：

```text
/workspace/libero_raw/libero_spatial/
pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5
```

校验结果：

```text
SHA256: 1fcb3990cf9fd6185f56531cc9f6dec0a77a59bfa0c7f39dff95b7e43cf6aeaa
episodes: 50
frames: 7111
```

通过 LeRobot 原生 writer 转换后的 v3.0 数据集：

```text
/workspace/libero_task7_lerobot_v3
repo_id: local/libero_spatial_task7_stove_50
```

转换入口：

```bash
.venv-lerobot-native/bin/python \
  scripts/convert_libero_task7_hdf5_to_lerobot.py \
  --input /workspace/libero_raw/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5 \
  --output /workspace/libero_task7_lerobot_v3
```

逐帧抽样校验：

```text
dataset episodes / frames: 50 / 7111
agentview image max error: 0
state max error: 0
action max error: 8.5e-10
action horizon: 50
```

## 原生 SFT 配置

```text
steps: 20000
batch size: 64
seed: 1000
trainable parameters: 99,880,992
total parameters reported by native LeRobot: 450,046,176
optimizer: AdamW
peak LR: 1e-4
betas: (0.9, 0.95)
weight decay: 1e-10
gradient clip: 10
warmup: 1000
cosine endpoint: 30000
minimum LR: 2.5e-6
action chunk: 50
flow steps: 10
freeze vision/VLM: yes
train expert and state projection: yes
```

指南中的旧适配器记录为 450,046,220，总数比 LeRobot 原生
`get_num_parameters()` 日志多 44，但可训练参数数目完全一致。当前原生配置按 LIBERO
实际 schema 使用两路相机、8D state 和 7D action，内部投影上限仍为
`max_state_dim=max_action_dim=32`；没有为对齐计数而改动网络。最终复现身份以原生
checkpoint 的完整 state dict、配置与 SHA256 为准，而不把这 44 个非可训练计数差异
解释成训练结构变化。

LeRobot 0.4.1 默认会在 `steps < scheduler_decay_steps` 时自动缩短 warmup 和
decay。为了保留报告中的 1000/30000 schedule，本地 checkout 给 scheduler 增加了
`auto_scale=false` 与 `decay_after_warmup=true` 两个显式配置项。训练循环、模型、
optimizer、processor、checkpoint 和 training state 仍全部由原生 `lerobot-train`
执行。

可复用 patch：

```bash
git -C /workspace/lerobot-native apply \
  /workspace/QVGM/patches/lerobot-0.4.1-smolvla-task7-schedule.patch
```

启动命令：

```bash
./scripts/run_native_lerobot_task7_sft.sh
```

输出：

```text
outputs/native_lerobot_smolvla_task7_50ep_20k/
outputs/logs/native_lerobot_smolvla_task7_50ep_20k.log
```

### 当前训练进度

```text
step 200: loss 0.375, grad norm 1.321, LR 1.0e-5, update 1.492 s
step 400: loss 0.151, grad norm 0.462, LR 3.0e-5, update 1.416 s
step 600: loss 0.123, grad norm 0.524, LR 5.0e-5, update 1.431 s
step 800: loss 0.111, grad norm 0.554, LR 7.0e-5, update 1.412 s
step 1000: loss 0.101, grad norm 0.545, LR 9.0e-5, update 1.417 s
step 1200: loss 0.091, grad norm 0.527, LR 1.0e-4, update 1.407 s
step 1400: loss 0.077, grad norm 0.462, LR 1.0e-4, update 1.414 s
step 1600: loss 0.066, grad norm 0.440, LR 1.0e-4, update 1.411 s
step 1800: loss 0.057, grad norm 0.423, LR 1.0e-4, update 1.413 s
step 2000: loss 0.051, grad norm 0.399, LR 1.0e-4, update 1.420 s
step 2200: loss 0.047, grad norm 0.391, LR 1.0e-4, update 1.407 s
step 2400: loss 0.043, grad norm 0.367, LR 1.0e-4, update 1.414 s
```

正式 checkpoint 计划：5000、10000、15000、20000。

## 原生 checkpoint 的 rollout 兼容

LeRobot 0.4 将 normalization stats 保存在
`policy_preprocessor_step_*_normalizer_processor.safetensors` 和 postprocessor
state 中，而旧 RLinf adapter 将 normalization 放在 policy module 内。兼容 loader
现在会自动读取原生 processor 的 state/action mean/std，并在 BF16 模型外保留 FP32
统计量。

验证结果：

```text
native checkpoint model weights: load passed
state mean max error after adapter load: 0
action std max error after adapter load: 0
task newline/tokenization behavior: aligned
image orientation: aligned
LIBERO state construction: aligned
```

## 闭环评估协议

训练结束后运行：

```bash
./scripts/run_native_lerobot_task7_eval.sh
```

固定协议：

```text
suite: libero_spatial
task id: 7
local reset states: 0-49
seed: 0
maximum episode length: 240
action execution: 1 action / replan
critic: none
```

评估结果与 `37/50 = 74%` 的最终对比将在 step-20000 checkpoint 完成后填写。
最终 `summary.json` 会同时记录成功数、成功率、Wilson 95% 置信区间、成功
episode 的平均/中位步数、失败 state 列表和动作有限性检查，避免仅凭逐 episode
日志人工汇总。

当前运行还配置了严格的 train→eval watcher：它只在训练日志包含 `End of training`
且 step-20000 的模型与原生 processor state 都完整存在时启动评估；训练异常退出时不会
拿半成品 checkpoint 评估。

```bash
./scripts/watch_native_lerobot_task7_train_and_eval.sh <training-pid>
```
