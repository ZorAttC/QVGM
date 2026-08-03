# LIBERO-Spatial Task 7：10 Demonstrations SFT 与 3-types Q 实验

## 1. 实验目标

从同一个 `lerobot/smolvla_base` 出发，只使用 LIBERO-Spatial task 7 的 10 条
专家 demonstration 做原生 LeRobot SFT，然后复用 50D 实验的完整协议：

1. 采集 50 条闭环 rollout；
2. 训练共享 Monte-Carlo + TD/Cal-QL critic；
3. 测试 Q selection；
4. 测试 Q guidance；
5. 训练并测试 QVGM residual；
6. 在同一 seed、同一 50 reset states 下与 10D-SFT Base 做 paired 对比。

任务：

```text
suite: LIBERO-Spatial
task id: 7
instruction: pick up the black bowl on the stove and place it on the plate
```

本文档仅记录本次 10D 实验的实际命令、产物和结果；全部阶段现已完成。50D 数值只
在最终对照章节中引用，不用于替代本次结果。

## 2. 10D 数据定义

数据来自经过 SHA256 校验的官方 task7 HDF5，固定选择按 HDF5 demo 编号排序后的
episodes 0–9。选择规则在训练前声明，不依据 episode 长度或任务表现筛选。

```text
source:
/workspace/libero_raw/libero_spatial/
pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5

source SHA256:
1fcb3990cf9fd6185f56531cc9f6dec0a77a59bfa0c7f39dff95b7e43cf6aeaa

selected episodes: 0-9
output: /workspace/libero_task7_10d_lerobot_v3
repo_id: local/libero_spatial_task7_stove_10d
```

转换命令：

```bash
cd /workspace/QVGM

.venv-lerobot-native/bin/python \
  scripts/convert_libero_task7_hdf5_to_lerobot.py \
  --input \
    /workspace/libero_raw/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5 \
  --output /workspace/libero_task7_10d_lerobot_v3 \
  --repo-id local/libero_spatial_task7_stove_10d \
  --episode-indices 0-9
```

## 3. 原生 SmolVLA SFT 协议

除 demonstration 数量外，与 50D-SFT 保持一致：

```text
base: /workspace/QVGM/checkpoints/smolvla_base_libero_native
LeRobot: 0.4.1
steps: 20000
batch size: 64
seed: 1000
BF16 AMP
optimizer: AdamW
peak LR: 1e-4
betas: 0.9, 0.95
weight decay: 1e-10
gradient clip: 10
warmup: 1000
cosine endpoint: 30000
minimum LR: 2.5e-6
action chunk: 50
flow steps: 10
freeze vision/VLM: true
train action expert + state projection: true
```

训练命令：

```bash
./scripts/run_native_lerobot_task7_10d_sft.sh
```

输出：

```text
outputs/native_lerobot_smolvla_task7_10d_20k
outputs/logs/native_lerobot_smolvla_task7_10d_20k.log
```

## 4. 后续 3-types 固定协议

SFT 完成后使用 step-20000 checkpoint：

```text
collection states: 0-49
collection seed: 3000
collection action/replan: 5
collection max steps: 240
rollouts: 50

critic train states: 0-39
critic validation states: 40-49
MC steps: 5000
TD/Cal-QL steps: 2000

final eval states: 0-49
paired eval seed: 2001
action/replan: 5
max steps: 240
attention: PyTorch SDPA / SDPBackend.MATH
```

所有产物将使用独立的 `10d` 路径，不覆盖
`task7_3type_Q.md` 对应的 50D 实验。

## 5. 当前运行状态

10D LeRobot v3.0 数据集已完成并通过验证：

```text
episodes: 10
frames: 1416
episode lengths: 155, 125, 124, 191, 136, 138, 133, 130, 139, 145
task instruction: exact match
state/action boundary audit: 20/20 samples passed
```

原生 SFT 已于 2026-07-28 09:06 UTC 启动：

```text
training PID/PGID: 2053197
log: outputs/logs/native_lerobot_smolvla_task7_10d_20k.log
dataset reported by lerobot-train: 10 episodes / 1416 frames
effective batch size: 64
trainable parameters: 99,880,992
total parameters: 450,046,176
```

完整 train→rollout→critic→QVGM→四路评测 watcher 已启动：

```text
PID/PGID: 2054323
script: scripts/run_task7_native10d20k_q3_full_pipeline.sh
log: outputs/logs/task7_native10d20k_q3_full_pipeline.log
```

watcher 只有在 SFT 日志包含 `End of training` 且 step-20000 模型、config 和
training state 完整时才进入 rollout 阶段；异常退出不会使用半成品 checkpoint。

### 2026-07-28 14:14 UTC 更新

```text
step: 12,400 / 20,000（62%）
loss: 0.007
gradient norm: 0.190
learning rate: 6.8e-5
update time: 1.376 s
data time: 0.126 s
effective epochs over 10D data: 560.45
```

step-5000 和 step-10000 checkpoint 的 `pretrained_model` 与 `training_state` 均已
落盘。GPU 保持 100%、约 223 W，总显存 52%；无 OOM、NaN 或进程异常。按当前吞吐，
预计剩余约 3.2 小时，之后 watcher 自动进入 50-rollout 采集。

### 2026-07-29 gate 审计

10D-SFT、50-rollout、feature cache、MC critic、TD/Cal-QL critic、12 组 guidance
grid 和 500-step QVGM residual 均已完成。采集集结果为：

```text
successes/failures: 14/36
success rate: 28%
transitions: 10996
all actions finite: true
dataset identity:
95967c1e34bbb4231a35973f85314655364879c1e687ea024b8c4cf151b16126
```

critic 的 success/failure、dataset/random、Q range 和 action-gradient gate 均通过，
但 held-out states 40–49 的 TD loss 为 `0.0246862`，高于预注册阈值 `0.01`。
因此 grid 严格结果为 `0/12 eligible`。本实验不事后放宽阈值；后续在线测试标记为
diagnostic，并使用预先声明且 guidance 自身 gate 通过的最保守配置：

```text
steps: 5
step size: 0.005
max delta: 0.02
guidance Q improvement mean: 0.0111721
saturation increase: 0.07495%
```

这一处理保留 critic gate-fail 的事实，同时完成用户要求的 Base、Q selection、
Q guidance 和 QVGM residual 四路闭环测试。

### 2026-07-29 流水线恢复

10D 原生 SFT 于 2026-07-28 17:23:15 UTC 正常结束：

```text
steps: 20000/20000
final loss: 0.003
final gradient norm: 0.118
final LR: 2.9e-5
effective epochs: 903.95
log terminator: End of training
```

step-20000 的 model、processor、optimizer、scheduler、RNG 和 training-step state
均已落盘。QVGM residual 也已完成：

```text
steps: 500/500
transitions: 10996
elapsed: 999.35 s
peak process VRAM: 7272.37 MiB
final loss: 0.000496171
final Q improvement: 0.00919513
final action delta mean: 0.000840422
final gradient norm: 0.043213
```

原 watcher 因严格 grid 无 eligible 配置而按设计退出。保留原始 gate 结果后，流水线
从评测阶段恢复，并已完成全部四路 50-state 评测。

## 6. 四路统一闭环评测结果

流水线于 2026-07-29 04:14:24 UTC 正常结束。四种方法均完成 states 0–49、seed
2001、action/replan=5、max steps=240 的 50 条 paired rollout，全部 action 有限。

| 方法 | 成功 | 成功率 | Wilson 95% CI | 成功平均步数 | 成功中位步数 |
|---|---:|---:|---:|---:|---:|
| 10D-SFT Base | 17/50 | 34% | 22.44%–47.85% | 166.88 | 164.0 |
| Q selection, N=4 | 19/50 | 38% | 25.86%–51.85% | 170.32 | 167.0 |
| Q guidance（diagnostic） | 20/50 | 40% | 27.61%–53.82% | 175.65 | 169.5 |
| QVGM residual（diagnostic） | 21/50 | 42% | 29.38%–55.77% | 168.67 | 168.0 |

失败 states：

```text
Base:
1, 2, 4, 5, 7, 8, 9, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22,
23, 25, 28, 32, 33, 34, 35, 36, 37, 38, 39, 40, 45, 47, 48, 49

Q selection:
1, 2, 4, 5, 7, 8, 9, 12, 14, 15, 16, 17, 18, 19, 22, 23, 25,
28, 32, 33, 34, 35, 36, 37, 38, 39, 40, 45, 47, 48, 49

Q guidance:
1, 2, 4, 5, 7, 8, 10, 12, 14, 15, 16, 17, 18, 19, 21, 22, 23,
25, 28, 32, 33, 34, 35, 36, 37, 40, 45, 47, 48, 49

QVGM residual:
0, 1, 2, 4, 5, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 25, 27,
28, 32, 33, 35, 36, 37, 38, 39, 40, 45, 48, 49
```

### 6.1 相对 Base 的 paired state 转换

| 方法 | failure→success | success→failure | 净成功数 |
|---|---|---|---:|
| Q selection | 20, 21 | 无 | +2 |
| Q guidance | 9, 20, 38, 39 | 10 | +3 |
| QVGM residual | 9, 20, 21, 22, 23, 34, 47 | 0, 13, 27 | +4 |

对应成功率变化：

```text
Q selection: 34% → 38%（+4 percentage points）
Q guidance:  34% → 40%（+6 percentage points）
QVGM:        34% → 42%（+8 percentage points）
```

paired discordant 数仍然很少；exact McNemar 双侧 p 值分别约为 0.50、0.375 和
0.344，均未达到常用显著性阈值。故这些结果是单 seed 下的正向信号，不是统计上
确定的总体提升。

### 6.2 在线 Q 诊断

Q selection：

```text
mean Q improvement over first candidate: 0.00125068
mean candidate Q std: 0.000938875
mean selected ensemble disagreement: 0.0230523
selected histogram [0,1,2,3]: [495,524,541,580]
```

candidate 选择没有坍缩，且没有让任何 Base-success state 变成失败；新增成功 states
20、21。

Q guidance：

```text
steps: 5
step size: 0.005
max delta: 0.02
mean online predicted Q improvement: 0.00855812
mean absolute action delta: 0.00108402
```

它净增加 3 个成功 state，但成功 episode 的平均/中位步数都比 Base 更高，说明本次
改善主要来自完成更多困难状态，而不是加速已有成功轨迹。

QVGM residual 净增加 4 个成功 state，成功平均步数只比 Base高约 1.78；部署时不
需要 critic。但由于训练 target 使用的 critic 未通过严格 held-out TD gate，这一结果
仍标为 diagnostic。

## 7. 10D 与 50D 对照

两套 Base 使用同一个 SmolVLA base、20k updates、batch size 64、seed 1000、同一
最终评测 states/seed/action-replan；主要控制变量是 SFT demonstrations 数量。

| SFT 数据 | Base 成功率 | Q selection | Q guidance | QVGM residual |
|---|---:|---:|---:|---:|
| 10 demonstrations | 34% | 38% | 40% | 42% |
| 50 demonstrations | 86% | 84% | 82% | 86% |

10D Base 相比 50D Base 下降 52 percentage points；两者 Wilson 95% CI
`22.44%–47.85%` 与 `73.81%–93.05%` 不重叠。10D 的 20k SFT 达到约 904 个
effective epochs、training loss 0.003，却远低于 50D Base 的闭环泛化，说明极低
training loss 不能补偿 demonstration state coverage 不足。

Q 方法在较弱的 10D policy 上表现出正向净变化，而在强 50D policy 上没有提升成功
率。这与“低基线有更多可修复失败状态”一致，但不能据单 seed 断言 Q 方法只适合弱
policy；需要更多 inference seeds 验证。

## 8. 产物哈希

```text
10D-SFT model:
dec4426b7936673013fcd0023b886fc3733ae575bf6b5ed07e37763c44355499

rollout manifest:
be6d99e4f0b587e5648a7157b9aac99d77a3253e9c07d64ff25d4b281caca9dd

rollout dataset identity:
95967c1e34bbb4231a35973f85314655364879c1e687ea024b8c4cf151b16126

feature cache:
f32f16178e2d1a7dea578c7f16d8cd714e3fdb8fc1642b2ee7bc9f19f8703d1a

MC critic:
ab9eda03b10f4ab97769d6c24b59714649c579c83a183c6c4c0d65c4a8ee7c65

TD/Cal-QL critic:
7d9b397daf7c1942d772659889dd937c4187957e184b10a219ecb74d7334a30d

QVGM residual:
2d2c27a617ef59dfaf1776185311e992b149f975abe3cc416d0886187aa23b36
```

## 9. 最终结论

1. 10 条 demonstration、20k-step SFT 的 Base 为 17/50，明显弱于相同协议的 50D
   Base 43/50。
2. 10D rollout critic 能区分 success/failure 并产生有限 action gradient，但
   held-out TD loss 未通过严格 gate；不能宣称 critic 被严格验证。
3. 在保留这一限制的 diagnostic 测试中，Q selection、Q guidance、QVGM residual
   分别获得 +2、+3、+4 个净成功 state。
4. QVGM residual 达到本组最高的 21/50，但相对 Base 的单-seed paired 改善不显著。
5. 下一步若继续研究，最有价值的是增加独立评测 seeds，并为 10D policy 在每个 state
   采集多个 noise/repeat rollout，以降低 critic 的 held-out TD error。
