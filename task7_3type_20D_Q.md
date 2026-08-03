# Task 7：20D SmolVLA SFT + 3-type Q / QVGM 实验记录

> 状态：**实验与完成审计均已结束（2026-07-29 18:05 UTC）**。  
> 启动时间：2026-07-29 07:36 UTC  
> 任务：`LIBERO-Spatial task 7`  
> 指令：`pick up the black bowl on the stove and place it on the plate`

## 1. 实验目的与可比性

本实验固定使用官方 task7 演示的前 20 条（episode 0–19），从同一个
`smolvla_base` 重新进行原生 LeRobot SFT，然后完整执行：

1. 50-state rollout 数据采集；
2. Monte-Carlo Q 初始化；
3. TD + CalQL critic 训练与严格 gate 审计；
4. Q selection；
5. Q guidance；
6. QVGM residual policy 训练；
7. Base / Q selection / Q guidance / QVGM 的同状态、同 seed 配对评测。

除演示条数外，SFT、rollout、critic、QVGM 和最终评测协议均与已完成的
10D/50D 实验保持一致。因此最终结果可以直接判断增加到 20 条演示后，
性能改善来自 demonstration coverage，还是仅来自采样噪声。

## 2. 数据来源、选择与审计

官方源文件：

```text
/workspace/libero_raw/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5
SHA256: 1fcb3990cf9fd6185f56531cc9f6dec0a77a59bfa0c7f39dff95b7e43cf6aeaa
```

选择规则在实验启动前固定为 episode `0-19`，没有按训练或评测结果挑选。
转换后的原生 LeRobot v3.0 数据集：

```text
/workspace/libero_task7_20d_lerobot_v3
repo_id: local/libero_spatial_task7_stove_20d
episodes: 20
frames: 2797
fps: 10
```

20 条轨迹长度：

```text
[155, 125, 124, 191, 136, 138, 133, 130, 139, 145,
 140, 164, 124, 138, 120, 137, 141, 152, 137, 128]
```

转换命令：

```bash
cd /workspace/QVGM
.venv-lerobot-native/bin/python \
  scripts/convert_libero_task7_hdf5_to_lerobot.py \
  --input /workspace/libero_raw/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5 \
  --output /workspace/libero_task7_20d_lerobot_v3 \
  --repo-id local/libero_spatial_task7_stove_20d \
  --episode-indices 0-19
```

审计结论：

- 元数据为 20 episodes / 2797 frames，且只有预期的 task7 instruction；
- episode 0、9、10、19 的首尾帧均与 HDF5 原始 `state`、`action`
  做了逐元素核对；
- 8 个抽检点的 state/action 最大绝对误差均为 `0.0`；
- 图像沿用已验证的 180° dataset-orientation 转换；
- observation state 为 8D，action 为 7D，两路相机均为 128×128 RGB。

## 3. 存储布局

`/workspace` 启动时仅余约 11 GB，而一次完整实验的 rollout、observation
cache、checkpoint 合计明显超过该容量。为保留已有 10D/50D 产物且不做
任何删除，本实验的大型文件写到 `/tmp/qvgm_task7_20d`（同机 2.9 TB
可用盘），并在 QVGM 的标准输出路径建立符号链接。脚本、日志和本文档仍
直接保存在 `/workspace/QVGM`。

## 4. 20D 原生 LeRobot SFT

入口脚本：

```text
/workspace/QVGM/scripts/run_native_lerobot_task7_20d_sft.sh
```

启动命令：

```bash
cd /workspace/QVGM
export TOKENIZERS_PARALLELISM=false
nohup setsid bash scripts/run_native_lerobot_task7_20d_sft.sh \
  > outputs/logs/native_lerobot_smolvla_task7_20d_20k.log 2>&1 &
echo $! > outputs/logs/native_lerobot_smolvla_task7_20d_20k.pid
```

固定配置：

```text
framework: LeRobot 0.4.1 native lerobot-train
base: checkpoints/smolvla_base_libero_native
steps: 20000
batch size: 64
seed: 1000
precision: BF16
optimizer: AdamW
peak LR: 1e-4
betas: (0.9, 0.95)
weight decay: 1e-10
gradient clipping: 10
warmup: 1000 steps
cosine endpoint: 30000 steps
minimum LR: 2.5e-6
action chunk: 50
flow steps: 10
save frequency: 20000
```

这里只保留最终 20k checkpoint；这是存储优化，不改变训练轨迹、优化器或
最终参数。LeRobot scheduler 的兼容开关保持：

```text
scheduler_auto_scale=false
scheduler_decay_after_warmup=true
```

正式训练：

```text
PID/PGID: 2663851
log: outputs/logs/native_lerobot_smolvla_task7_20d_20k.log
output: outputs/native_lerobot_smolvla_task7_20d_20k
final checkpoint: checkpoints/020000/pretrained_model
```

训练于 2026-07-29 15:50:44 UTC 正常结束，日志明确包含
`Checkpoint policy after step 20000` 和 `End of training`。最终指标：

```text
step: 20000
loss: 0.004
grad norm: 0.120
LR: 2.9e-5
effective epochs: 457.63
```

最终 checkpoint 的 model、config、pre/postprocessor、normalization
state、optimizer、scheduler、RNG 和 training step 均已落盘。模型：

```text
outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model/model.safetensors
size: 1,197,789,224 bytes
SHA256: acf814d7ef86e64b425adcd2770a3f66690fb3144a73fdd9a68a638e4016300d
```

## 5. 自动完整流水线

入口：

```text
/workspace/QVGM/scripts/run_task7_native20d20k_q3_full_pipeline.sh
```

启动命令：

```bash
cd /workspace/QVGM
nohup setsid bash scripts/run_task7_native20d20k_q3_full_pipeline.sh \
  > outputs/logs/task7_native20d20k_q3_full_pipeline.launch.log 2>&1 &
echo $! > outputs/logs/task7_native20d20k_q3_full_pipeline.pid
```

流水线只在训练日志出现 `End of training`，且最终 model/config/training
state 均存在时继续；训练异常退出时不会评测半成品。

### 5.1 50 条 rollout

```bash
.venv-rocm/bin/python scripts/collect_libero_suite_critic_rollouts.py \
  --suite libero_spatial --task-ids 7 --states 0-49 \
  --repeats 1 --expected-total 50 \
  --model-path outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model \
  --output-dir data/collected_pickle/task7_native20d20k_rollouts50_q3_v1 \
  --action-steps 5 --max-steps 240 --seed 3000
```

协议：task7 local reset states 0–49、每个 state 1 条、seed 3000、
action/replan 5、max steps 240。采集后由
`scripts/validate_task7_rollouts50.py` 校验恰好 50 条、state 无重复、
transition 数、成功率及所有 action 有限性。

本阶段已于 2026-07-29 16:09 UTC 完成：

```text
rollouts: 50
successes: 20
failures: 30
success rate: 40%
transitions: 10082
mean steps: 201.64
all actions finite: true
dataset identity: 8be5ec462d93be46b45eef5f59e60f5f33585b7931cab55c9310a8e3be198350
manifest SHA256: b9194d53d44e8c67e9dc9638af35f3cbfb6833d41899bbea719dc2951007e7cd
```

这里的 40% 是 seed 3000 的 critic-data collection 成功率，不是最终
seed 2001 的 Base 测试结果；两者不得混为一谈。

### 5.2 特征缓存、MC Q 与 TD/CalQL Q

```bash
.venv-rocm/bin/python scripts/cache_qvgm_features.py \
  --pickle-dir data/collected_pickle/task7_native20d20k_rollouts50_q3_v1 \
  --output-dir data/qvgm_buffers/task7_native20d20k_q3_v1 \
  --model-path outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model \
  --horizon 5 --gamma 0.99 --feature-dim 512 \
  --projection-seed 1000 --batch-size 8

.venv-rocm/bin/python scripts/cache_qvgm_policy_observations.py \
  --feature-cache data/qvgm_buffers/task7_native20d20k_q3_v1/feature_cache.pt \
  --feature-manifest data/qvgm_buffers/task7_native20d20k_q3_v1/feature_cache_manifest.json \
  --output-dir data/qvgm_buffers/task7_native20d20k_q3_v1

.venv-rocm/bin/python scripts/train_qvgm_critic_mc.py \
  --cache data/qvgm_buffers/task7_native20d20k_q3_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_native20d20k_q3_v1/feature_cache_manifest.json \
  --output-dir checkpoints/qvgm_critic/task7_native20d20k_q3_mc_v1 \
  --steps 5000 --batch-size 256 --learning-rate 3e-4 \
  --weight-decay 1e-4 --hidden-dim 512 --first-hidden-dim 1024 \
  --proprio-feature-dim 256 --ensemble-size 5 \
  --validation-states 40,41,42,43,44,45,46,47,48,49 --seed 1000

.venv-rocm/bin/python scripts/train_qvgm_critic_td.py \
  --cache data/qvgm_buffers/task7_native20d20k_q3_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_native20d20k_q3_v1/feature_cache_manifest.json \
  --init-checkpoint checkpoints/qvgm_critic/task7_native20d20k_q3_mc_v1/checkpoint-final.pt \
  --output-dir checkpoints/qvgm_critic/task7_native20d20k_q3_calql_v1 \
  --next-action-source dataset --steps 2000 --batch-size 256 \
  --learning-rate 1e-4 --tau 0.005 --cql-alpha 0.05 \
  --cql-random-actions 10 --cql-reference-noise-std 0.05 --calql \
  --validation-states 40,41,42,43,44,45,46,47,48,49 --seed 1000
```

严格 critic gate 与 10D/50D 相同，尤其 held-out TD loss 必须小于
`0.01`。如果没有 guidance grid 配置通过 gate，流水线不会篡改阈值；
只会用预注册的保守配置 `steps=5, lr=0.005, max_delta=0.02` 完成诊断性
online sweep，并在最终结论明确标为 diagnostic。

### 5.3 QVGM residual

配置：

```text
configs/experiments/task7_native20d20k_q3_residual.yaml
```

训练命令：

```bash
SMOLVLA_ATTENTION_BACKEND=sdpa \
  .venv-rocm/bin/python scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/task7_native20d20k_q3_residual.yaml
```

与已完成实验相同，使用 PyTorch SDPA math backend；冻结 critic 在 CPU
构造 residual target，避免 AMD gfx1100 上的 fused SDPA backward 问题。

## 6. 最终四路配对评测协议

四路统一使用：

```text
suite/task: libero_spatial / task 7
states: 0-49
seed: 2001
max steps: 240
action/replan: 5
attention: PyTorch SDPA math
```

Base 命令模板：

```bash
SMOLVLA_ATTENTION_BACKEND=sdpa \
  .venv-rocm/bin/python scripts/run_smolvla_libero_sweep.py \
  --states 0-49 --seeds 2001 --task-id 7 \
  --task-suite libero_spatial --max-steps 240 --action-steps 5 \
  --model-path outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model \
  --output-dir outputs/task7_q3_native20d20k/base_seed2001_action5
```

Q selection 使用 4 candidates；Q guidance 使用 gate 选择的配置（若 gate
失败则只作上述保守诊断）；QVGM 直接加载 residual policy，推理时不依赖
critic。最终报告必须给出：

- 每路 successes/50、成功率和 Wilson 95% CI；
- 成功轨迹 mean/median steps；
- 每路失败 state；
- 相对 Base 的 `failure→success` 与 `success→failure` state；
- exact McNemar 双侧 p 值；
- online Q improvement、action delta、candidate disagreement；
- 10D / 20D / 50D 的同协议横向比较。

## 7. 当前状态

截至 2026-07-29 18:05 UTC：

- 20D 转换和数值审计完成；
- 原生 20k SFT 已正常完成，最终 loss 为 0.004；
- 最终 checkpoint 及训练状态完整；
- 50 条 rollout 已采集和审计，成功率 20/50，所有 action 有限；
- 10,082 条 transition 的 feature/policy observation cache 均已完成；
- MC Q、TD/CalQL Q、guidance grid 和 QVGM residual 均已完成；
- Base、Q selection、Q guidance、QVGM 四路各 50-state 评测均已完成；
- 200/200 episode 的 state、seed、global-state mapping、action/replan、
  max steps 和 action finite 审计全部通过；
- 旧的自定义 20ep/30k 训练仍保持 SIGSTOP，未被终止；
- 自动流水线于 2026-07-29 18:04:29 UTC 正常输出
  `20D q3 full pipeline complete` 并退出。

## 8. Cache 与 critic 最终结果

Feature cache 和 policy observation cache 都包含精确的 10,082
transitions：

```text
feature_cache.pt: 46 MB
policy_observations.pt: 3.7 GB
feature cache SHA256:
8e55d885b7e97da01cdeabedc84ee3bc4af2c9e6616b67ab3198827337f96b9a
feature manifest SHA256:
9f557c531f7404b68dec29d9f03fcf6e13130b882f939e5d767164ac67598a27
policy observation manifest SHA256:
09e2bcdf5ac5980d8eef5c48a9cf84a313f5fb8e0094192c2a7fbf9aba7bdf3a
```

Feature manifest 内记录的 SFT model SHA256 与第 4 节相同，processor、
normalization、512D fixed projection、horizon 5 和 gamma 0.99 均完整。

### 8.1 MC critic

```text
checkpoint:
checkpoints/qvgm_critic/task7_native20d20k_q3_mc_v1/checkpoint-final.pt
SHA256:
aef1ad64cbc416df168c83ee5062ba883008c079370553f71717c62ba1b19041

final train MSE:          0.006741
held-out validation MSE:  0.058687
validation Q(success):    0.308948
validation Q(failure):    0.096929
validation disagreement:  0.048499
action gradient norm:     0.014327
action gradient finite:   true
```

MC critic 能区分 success/failure，但此时 `Q(random)=0.3556` 高于
`Q(dataset)=0.1724`，因此必须继续进行 conservative TD/CalQL，而不能
直接把 MC critic 用于在线指导。

### 8.2 TD/CalQL critic 与严格 gate

```text
checkpoint:
checkpoints/qvgm_critic/task7_native20d20k_q3_calql_v1/checkpoint-final.pt
SHA256:
2bb801500bbbe69203952247fea1347089131d76134f8b53f33a2281db428aa5

train TD loss:            0.001534
held-out TD loss:         0.020187
registered gate:          < 0.010000
gate result:              FAIL
validation Q(success):    0.433239
validation Q(failure):    0.197879
validation Q(dataset):    0.281638
validation Q(random):    -0.432784
action gradient norm:     0.006173
action gradient finite:   true
```

CalQL 成功修正了随机动作偏高的问题，并保持 success/failure 排序方向，
但 held-out TD loss 约为 gate 阈值的 2.02 倍。因此本实验的 selection
和 guidance 在线结果只能称为 **diagnostic**。实验没有降低阈值，也没有
将 gate failure 改写成 pass。

Guidance grid 的 12 组配置中严格 eligible 数为 0：

```text
outputs/task7_q3_native20d20k/guidance_grid/grid_summary.json
SHA256:
c068e18757ef0306d75a1bb488017ea32096b001de6c91cad9913796653f27a0
```

为完成预注册的诊断 sweep，使用保守配置：

```text
steps=5, step_size=0.005, max_delta=0.02
```

## 9. QVGM residual 最终训练结果

```text
steps:                  500
transitions:            10082
elapsed seconds:        1019.48
peak VRAM:              7272 MiB
final loss:             0.000786391
final Q improvement:    0.00574180
final action delta:     0.00122749
final target norm:      0.860740
final gradient norm:    0.162109
critic required online: false
```

Final checkpoint：

```text
checkpoints/qvgm_policy/task7_native20d20k_q3_residual_v1/
  checkpoint-final/
    pretrained_model/
      config.json
      model.safetensors
    trainer_state.pt

model SHA256:
93ddf43811f0c41b80dc2705a65b15e7847625f1f4cdb435e6304edf150e4037
```

模型已由实际 50-state evaluator 独立加载并完成推理，验证了推理时不需要
critic。Residual 训练及最终评测均使用用户指定的 PyTorch SDPA math
backend。

## 10. 最终四路 50-state 结果

所有方法均使用完全相同的 task7 states 0–49、seed 2001、max steps 240、
action/replan 5。结果如下：

| 方法 | 成功数 | 成功率 | Wilson 95% CI | 成功 mean steps | 成功 median steps |
|---|---:|---:|---:|---:|---:|
| Base | 21/50 | 42% | 29.38%–55.77% | 138.81 | 131.0 |
| Q selection（diagnostic） | 20/50 | 40% | 27.61%–53.82% | 135.70 | 129.5 |
| Q guidance（diagnostic） | 27/50 | 54% | 40.40%–67.03% | 136.15 | 131.0 |
| QVGM residual | 18/50 | 36% | 24.14%–49.86% | 141.06 | 130.5 |

失败 state：

```text
Base:
[1,2,4,5,6,7,11,12,13,14,16,18,19,21,22,25,26,27,28,29,
 32,34,35,38,40,42,45,46,47]

Q selection:
[1,2,4,5,6,7,11,12,13,14,16,17,18,19,21,22,25,26,27,28,
 29,31,32,35,38,40,41,45,46,47]

Q guidance:
[1,2,4,5,6,8,11,12,14,16,17,19,21,22,25,26,32,37,38,40,
 42,46,47]

QVGM residual:
[1,2,4,5,6,7,11,12,13,14,16,18,19,21,22,25,26,27,28,29,
 31,32,34,35,38,40,41,42,43,45,46,47]
```

### 10.1 相对 Base 的 paired changes

| 方法 | failure→success | success→failure | 净变化 | exact McNemar p |
|---|---|---|---:|---:|
| Q selection | `[34,42]` | `[17,31,41]` | -1 | 1.000 |
| Q guidance | `[7,13,18,27,28,29,34,35,45]` | `[8,17,37]` | +6 | 0.146 |
| QVGM residual | `[]` | `[31,41,43]` | -3 | 0.250 |

单 seed 下三种方法相对 Base 的 paired 改变均未达到常用的 0.05 显著性
水平。Q guidance 的 +12 percentage points 是最好的诊断信号，但由于
critic gate failure 和 `p≈0.146`，不能把它表述为已证实的提升。

在线诊断：

```text
Q selection:
  mean Q improvement over first = 0.001934
  mean candidate Q std          = 0.001613
  mean ensemble disagreement    = 0.021113
  selected candidate histogram  = [500, 476, 539, 477]

Q guidance:
  mean Q improvement            = 0.011716
  mean action delta abs          = 0.001316
```

全部 200/200 episode 的 action 都是 finite。逐 episode 审计还确认：

```text
local states:            each method exactly 0-49
seed:                    always 2001
global state mapping:    global = 350 + local
max steps:               always 240
action/replan:           always 5
```

## 11. 10D / 20D / 50D 同协议对比

| demos | Base | Q selection | Q guidance | QVGM residual |
|---:|---:|---:|---:|---:|
| 10D | 17/50 (34%) | 19/50 (38%) | 20/50 (40%) | 21/50 (42%) |
| 20D | 21/50 (42%) | 20/50 (40%) | 27/50 (54%) | 18/50 (36%) |
| 50D | 43/50 (86%) | 42/50 (84%) | 41/50 (82%) | 43/50 (86%) |

20D Base 比 10D Base 高 8 percentage points，但仍比 50D Base 低 44
points。20D guidance 比 20D Base 高 12 points，却仍比 50D Base 低
32 points。结果再次表明 demonstration coverage 的影响远大于当前这套
单 seed、未通过严格 gate 的 Q 后处理。

20D residual 没有复现 10D residual 的正向净变化，反而从 Base 的 42%
降到 36%。结合它没有任何 failure→success、却有三个
success→failure state，这说明当前 residual target 的小正向 offline
Q improvement 并不保证闭环成功率提升；critic 的 held-out gate failure
与这种 online/offline 不一致相互吻合。

## 12. 最终结论

1. 20D 原生 LeRobot SFT、50 rollout、三类 Q、QVGM residual 和四路
   50-state 测试均真实完成，所有产物和关键哈希已记录。
2. 20D Base 为 42%，高于 10D Base 的 34%，但显著弱于 50D Base 的
   86%；20 条演示仍不足以覆盖 task7 的 reset-state 多样性。
3. Q selection 为 40%，没有改善 Base。
4. Q guidance 为 54%，产生 +6 个净 paired successes，但 exact McNemar
   `p≈0.146`，而且 critic gate 失败；它是值得多 seed 复验的诊断信号，
   不是已确认的算法增益。
5. QVGM residual 为 36%，比 Base 低 6 points；当前 residual 版本不应
   用作 20D 的默认部署策略。
6. 下一步最有信息量的实验不是继续报告单 seed 百分比，而是增加独立
   critic rollout/repeats、让 held-out TD loss 真正通过 `<0.01` gate，
   然后使用 seeds 2001–2005 复验 guidance；在此之前应保留 20D Base
   作为可靠基线。

## 13. QVGM residual 500 → 1000 steps 消融

为检验 20D QVGM residual 的 500 步是否不足，在不改变数据、critic、
优化器配置和评测协议的前提下，从原 500-step checkpoint 精确续训到
1000 步。续训保留了 optimizer、scheduler 和 step state，并非重新初始化
后再训练 1000 步。

### 13.1 续训命令

```bash
cd /workspace/QVGM

TOKENIZERS_PARALLELISM=false \
SMOLVLA_ATTENTION_BACKEND=sdpa \
.venv-rocm/bin/python scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/task7_native20d20k_q3_residual.yaml \
  --resume-from checkpoints/qvgm_policy/task7_native20d20k_q3_residual_v1/checkpoint-final \
  --steps 1000 \
  --output-dir checkpoints/qvgm_policy/task7_native20d20k_q3_residual_1000_v1
```

续训结果：

```text
start step:             500
final step:             1000
transitions:            10082
resume phase elapsed:   1000.70 s（约 16 分 41 秒）
final loss:             0.0003529934
final Q improvement:    0.0036705045
final action delta abs: 0.0007770684
final target norm:      0.48228255
final gradient norm:    0.03393555
final learning rate:    9.45763188e-6
peak VRAM:              7263.05 MiB
```

训练产物：

```text
checkpoints/qvgm_policy/task7_native20d20k_q3_residual_1000_v1/
  checkpoint-000750/
  checkpoint-final/
  metrics.json
  train.jsonl
  trainable_parameters.json
```

`checkpoint-final/pretrained_model/model.safetensors` 的 SHA256：

```text
3d469ad4fef6548daa0cf4af095033f514ec9a30a1b607d7f7d685a425f5772a
```

### 13.2 1000-step 评测协议与结果

使用与 Base 和 500-step QVGM 完全相同的 paired 50-state 协议：

```text
suite:                  libero_spatial
task:                   7
local reset states:     0-49
global reset states:    350-399
seed:                   2001
max steps:              240
action steps/replan:    5
attention backend:      SDPA math
critic at inference:    none
```

评测命令由 watcher 在 checkpoint 完整性检查通过后自动启动；其核心等价
配置为：

```bash
cd /workspace/QVGM

TOKENIZERS_PARALLELISM=false \
SMOLVLA_ATTENTION_BACKEND=sdpa \
.venv-rocm/bin/python scripts/run_smolvla_libero_sweep.py \
  --task-suite libero_spatial \
  --task-id 7 \
  --model-path checkpoints/qvgm_policy/task7_native20d20k_q3_residual_1000_v1/checkpoint-final/pretrained_model \
  --states 0-49 \
  --seeds 2001 \
  --max-steps 240 \
  --action-steps 5 \
  --output-dir outputs/task7_q3_native20d20k/qvgm_residual_1000_seed2001
```

实际完成 50/50 个 episode，审计确认 state 恰为 `0-49`、seed 均为
`2001`、global state 均满足 `350 + local state`，且全部 action finite。

| 模型 | successes | success rate | Wilson 95% CI | 成功轨迹平均步数 |
|---|---:|---:|---:|---:|
| 20D Base | 21/50 | 42% | — | — |
| QVGM residual 500 | 18/50 | 36% | — | — |
| QVGM residual 1000 | **20/50** | **40%** | 27.61%–53.82% | 140.65 |

1000-step 版本的全部轨迹平均步数为 `200.26`，成功轨迹中位步数为
`131.0`。失败 local states：

```text
[1,2,4,5,6,7,11,12,13,14,16,18,21,22,25,26,27,28,29,31,
 32,34,35,38,40,41,42,45,46,47]
```

结果文件：

```text
outputs/task7_q3_native20d20k/qvgm_residual_1000_seed2001/summary.json
```

其 SHA256：

```text
e49631b992eca5a6f77242d36adf164d39168f42966c7a183487769266178e94
```

### 13.3 Paired 状态变化

1000-step QVGM 相对 500-step QVGM：

```text
failure→success: [19,43]
success→failure: []
net change:      +2
exact McNemar p: 0.5
```

1000-step QVGM 相对 Base：

```text
failure→success: [19]
success→failure: [31,41]
net change:      -1
exact McNemar p: 1.0
```

因此，500 → 1000 步确实恢复了两个 paired states，成功率从 36% 提升到
40%，说明“500 步有一定程度的欠训练”这一判断成立。但 1000 步仍未超过
Base 的 42%，且相对 Base 净少一个成功 state；两个 paired 比较也都没有
统计显著性。更长训练只解决了部分优化不足，尚未解决 critic 离线目标与
闭环成功率不一致、residual 扰动 Base 成功轨迹等更根本的问题。

本次消融后的部署结论不变：20D 条件下仍应把原始 SFT Base 作为可靠
默认策略；1000-step QVGM 可作为后续 residual bound、base-anchor 或
多 seed 实验的起点，但不能宣称已经优于 Base。

## 14. Conservative QVGM：confidence gate + Base-anchor

### 14.1 改进动机和实现

针对旧 QVGM-1000 仍会破坏 Base 成功状态的问题，实现了一版 conservative
residual loss。它从原始 20D SFT Base 重新初始化，而不是从旧 QVGM
checkpoint 续训，避免继承旧 residual。

新目标为：

```text
L = gate(t) * [
      confidence(advantage, disagreement) * MSE(residual, target)
      + base_anchor_weight * mean(residual^2)
    ]
```

其中：

```text
advantage gate:
  clamp((Q_improvement - advantage_threshold) / advantage_soft_scale, 0, 1)

uncertainty gate:
  exp(-uncertainty_scale * ensemble_disagreement)

confidence:
  advantage_gate * uncertainty_gate
```

配置：

```yaml
advantage_threshold:       0.002
advantage_soft_scale:      0.008
uncertainty_scale:         25.0
minimum_confidence:        0.05
base_anchor_weight:        0.25
target_residual_max_norm:  1.0
guidance_max_delta:        0.02
```

每个样本的 target residual 还会保持方向不变地裁剪到最大 L2 norm `1.0`。
实现位于：

```text
src/smolvla_qvgm_rlinf/models/qvgm_residual.py
```

新增测试覆盖：

```text
low-advantage target rejection
ensemble uncertainty penalty
minimum confidence
per-sample target residual norm bound
```

相关 residual/guidance 测试结果：

```text
9 passed
```

### 14.2 训练命令与完整性

训练配置：

```text
configs/experiments/task7_native20d20k_q3_residual_conservative.yaml
```

命令：

```bash
cd /workspace/QVGM

TOKENIZERS_PARALLELISM=false \
SMOLVLA_ATTENTION_BACKEND=sdpa \
.venv-rocm/bin/python scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/task7_native20d20k_q3_residual_conservative.yaml
```

仍采用与旧 QVGM 相同的 action-expert-only 参数范围：

```text
trainable parameters:  99,849,312
total parameters:     450,046,220
trainable fraction:         22.19%
```

训练完成情况：

```text
start step:               0
final step:            1000
transitions:          10082
elapsed:            2110.90 s（约 35 分 11 秒）
peak VRAM:           7272.73 MiB
```

final step 指标：

```text
loss:                  3.0264933e-05
Q improvement:         0.00380088
action delta abs:      0.00079031
target residual norm:  0.35696951
target confidence:     0.08498071
critic disagreement:   0.01113662
Base-anchor loss:      6.7284316e-05
gradient norm:         0.00619507
learning rate:         9.4576319e-06
```

1000 步总体均值：

```text
loss:                  4.0500415e-05
Q improvement:         0.00564704
action delta abs:      0.00099451
target residual norm:  0.47591041
target confidence:     0.13256376
critic disagreement:   0.01619690
Base-anchor loss:      6.7695075e-05
gradient norm:         0.00965475
zero-confidence steps: 5/1000
```

step 250、500、750 和 final checkpoint 均完整保存。final model SHA256：

```text
5754667a987734fcf182d0cb5f808010e7df09398b09f26a268223ec885d0104
```

### 14.3 同协议评测命令

训练 watcher 在 final checkpoint 的模型、trainer state 和所有有限值检查
通过后，于 `2026-07-30T13:44:35Z` 启动评测，并于
`2026-07-30T13:59:49Z` 完成：

```bash
cd /workspace/QVGM

TOKENIZERS_PARALLELISM=false \
SMOLVLA_ATTENTION_BACKEND=sdpa \
PYTHONPATH=/workspace/LIBERO-sim \
LIBERO_CONFIG_PATH=/workspace/QVGM/configs/libero \
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
.venv-rocm/bin/python scripts/run_smolvla_libero_sweep.py \
  --states 0-49 \
  --seeds 2001 \
  --task-id 7 \
  --task-suite libero_spatial \
  --max-steps 240 \
  --action-steps 5 \
  --model-path checkpoints/qvgm_policy/task7_native20d20k_q3_residual_conservative_v1/checkpoint-final/pretrained_model \
  --output-dir outputs/task7_q3_native20d20k/qvgm_residual_conservative_1000_seed2001
```

逐 episode 审计确认：

```text
episodes:                exactly 50
local states:            exactly 0-49
seed:                    always 2001
global mapping:          global = 350 + local
max steps:               always 240
action/replan:           always 5
critic at inference:     none
online guidance:         disabled
Q selection:             disabled
all actions finite:      true
```

### 14.4 结果

| 模型 | successes | success rate | Wilson 95% CI |
|---|---:|---:|---:|
| 20D Base | 21/50 | 42% | — |
| QVGM residual 500 | 18/50 | 36% | — |
| QVGM residual 1000 | 20/50 | 40% | 27.61%–53.82% |
| Conservative QVGM 1000 | **14/50** | **28%** | **17.47%–41.67%** |

Conservative QVGM 的成功 states：

```text
[0,3,8,9,15,19,20,30,36,37,39,44,48,49]
```

失败 states：

```text
[1,2,4,5,6,7,10,11,12,13,14,16,17,18,21,22,23,24,25,26,
 27,28,29,31,32,33,34,35,38,40,41,42,43,45,46,47]
```

其他指标：

```text
mean steps overall:       212.16
mean successful steps:    140.57
median successful steps:  132
all actions finite:       true
```

summary SHA256：

```text
170a0dfce3db1da495d216742f33ecac3c3f0db6df6503d669a8d98459427fa3
```

### 14.5 Paired 分析

相对 20D Base：

```text
Base failure → Conservative success: [19]
Base success → Conservative failure: [10,17,23,24,31,33,41,43]
net change:                         -7
exact McNemar p:                    0.0390625
```

相对旧 QVGM-500：

```text
QVGM500 failure → Conservative success: [19]
QVGM500 success → Conservative failure: [10,17,23,24,33]
net change:                            -4
exact McNemar p:                       0.21875
```

相对旧 QVGM-1000：

```text
QVGM1000 failure → Conservative success: []
QVGM1000 success → Conservative failure: [10,17,23,24,33,43]
net change:                             -6
exact McNemar p:                        0.03125
```

### 14.6 结论与失败分析

这版 conservative loss **没有改善** 20D QVGM；它从旧 QVGM-1000 的
40% 降至 28%，也显著低于 Base 的 42%。相对 Base 和旧 QVGM-1000 的
paired 退化在本 seed 下分别达到 exact McNemar `p=0.0391` 和 `p=0.03125`，
不能解释为简单的一个 state 随机波动。

结果排除了以下执行层问题：

```text
不是 reset-state/seed 不一致
不是 action/replan 不一致
不是在线 critic 或 guidance 意外启用
不是 NaN/Inf
不是 checkpoint 未完成
```

更可能的原因是当前 Base-anchor 只约束离线训练噪声点上的
`velocity residual MSE`，并不直接约束完整 10-step ODE rollout 后的
最终动作，也不保证闭环轨迹与 Base 一致。即使每步 residual 很小，它在
多次 denoising 和环境闭环中仍可累积。与此同时，confidence gate 改变了
不同状态和不同 flow time 上 target 的采样权重；1000 步总体平均
confidence 只有 `0.133`，模型得到的是稀疏且分布不均的 Q target 与全局
anchor 的折中，并没有学到可靠的“只在 Base 失败状态修正”判别器。

因此不能把“加入 anchor/gate”本身视为保守策略已经成立。后续若继续，应
优先采用**推理时显式回退**或**最终动作空间蒸馏**：

```text
1. 对完整 denoised action 添加与 Base action 的直接 anchor；
2. 用独立 held-out gate 决定是否采用 residual，否则执行 Base；
3. 先在 Base-success / Base-failure 分层验证集上选择阈值；
4. 在通过 paired non-regression gate 前，不继续盲目增加训练步数。
```

当前 20D 的部署结论进一步加强：保留原始 SFT Base；旧 QVGM-1000 和
本 conservative QVGM 都不应替代 Base。

## 15. 简单 QVGM + 300 条扰动 rollout

### 15.1 实验目的

上一节表明，在原始 50-rollout 数据上修改 residual loss 不但没有改善，
反而使成功率下降。本实验回到旧的简单 QVGM：

```text
不使用 confidence gate
不使用 Base-anchor
不裁剪 target residual norm
保持原 critic 结构和 MC → Cal-QL/TD 训练参数
保持 action-expert-only residual policy
```

唯一主要变量是把 critic/policy 训练 rollout 从 50 条增加到 300 条，并
加入受控动作扰动。

为避免后来加入的 conservative 逻辑影响旧配置，residual config 增加了
显式开关：

```yaml
use_confidence_gate: false
base_anchor_weight: 0.0
target_residual_max_norm: 0.0
```

单元测试确认 gate 关闭时 confidence 恒为 1，即恢复旧版 full-weight
residual velocity matching。相关 residual、guidance 和 collection-plan
测试结果：

```text
12 passed
```

### 15.2 300-rollout 采集计划

对 task7 的 50 个 reset states 各采 6 条：

| repeat | sigma | 类型 |
|---:|---:|---|
| 0 | 0.00 | 纯 Base |
| 1 | 0.01 | 小扰动 |
| 2 | 0.03 | 中扰动 |
| 3 | 0.03 | 中扰动 |
| 4 | 0.05 | 较大扰动 |
| 5 | 0.05 | 较大扰动 |

总计：

```text
50 states × 6 repeats = 300 rollouts
```

扰动规则：

```text
Base policy:              20D native LeRobot SFT checkpoint-020000
collection seed:          3300
action/replan:            5
max steps:                240
nonzero-sigma replan:     50% 概率施加扰动
perturbed action dims:    前 6 维
gripper perturbation:     0
executed action:          clip(Base action + perturbation, -1, 1)
workers:                  2 个互斥 deterministic shards
```

完整流水线命令：

```bash
cd /workspace/QVGM
setsid scripts/run_task7_native20d_qvgm_rollouts300.sh \
  >/dev/null 2>&1 &
```

流水线内的核心采集命令为：

```bash
TOKENIZERS_PARALLELISM=false \
SMOLVLA_ATTENTION_BACKEND=eager \
PYTHONPATH=/workspace/LIBERO-sim \
LIBERO_CONFIG_PATH=/workspace/QVGM/configs/libero \
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
.venv-rocm/bin/python scripts/collect_task7_critic_diverse.py \
  --model-path outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model \
  --output-dir data/collected_pickle/task7_native20d20k_rollouts300_perturbed_v1 \
  --states 0-49 \
  --failure-states 0-49 \
  --perturb-probability 0.5 \
  --action-steps 5 \
  --max-steps 240 \
  --seed 3300 \
  --worker-id WORKER_ID \
  --num-workers 2
```

采集开始于 `2026-07-30T15:21:13Z`。两个 worker 分别完成 150 条：

```text
worker 0: 56 successes / 94 failures, 4251.98 s
worker 1: 67 successes / 83 failures, 4185.74 s
```

严格校验命令：

```bash
.venv-rocm/bin/python scripts/summarize_diverse_collection.py \
  --pickle-dir data/collected_pickle/task7_native20d20k_rollouts300_perturbed_v1 \
  --output data/collected_pickle/task7_native20d20k_rollouts300_perturbed_v1/rollout_manifest.json \
  --states 0-49 \
  --failure-states 0-49
```

校验结果：

```text
episodes:                   300
states:                     exactly 0-49
episodes per state:         exactly 6
transitions:                60,505
successes:                  123
failures:                   177
unique flow query seeds:    12,155
perturbed action steps:     25,047
collection plan complete:   true
gripper perturbation:       always 0
executed action rebuild:    passed
all actions finite:         true
```

按 sigma 分布：

| sigma | episodes | successes | failures | transitions |
|---:|---:|---:|---:|---:|
| 0.00 | 50 | 18 | 32 | 10,377 |
| 0.01 | 50 | 25 | 25 | 9,585 |
| 0.03 | 100 | 39 | 61 | 20,279 |
| 0.05 | 100 | 41 | 59 | 20,264 |

有 36 个 reset states 在六条 rollout 之间同时出现成功和失败结果：

```text
[1,2,3,4,5,7,8,9,10,13,15,17,18,19,23,24,25,26,27,28,31,
 32,33,34,35,37,38,39,40,41,42,43,44,45,48,49]
```

这说明扰动数据实际提供了同 reset state 下的 outcome diversity，而不是
简单复制确定性 Base 轨迹。

rollout manifest SHA256：

```text
376063a993af481de40e40aae6c956dda7b43dfb0e7836b80ac572d646514eed
```

### 15.3 新 cache

feature cache 命令：

```bash
.venv-rocm/bin/python scripts/cache_qvgm_features.py \
  --pickle-dir data/collected_pickle/task7_native20d20k_rollouts300_perturbed_v1 \
  --output-dir data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1 \
  --model-path outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model \
  --horizon 5 \
  --gamma 0.99 \
  --feature-dim 512 \
  --projection-seed 1000 \
  --batch-size 8
```

policy observation cache：

```bash
.venv-rocm/bin/python scripts/cache_qvgm_policy_observations.py \
  --feature-cache data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache.pt \
  --feature-manifest data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache_manifest.json \
  --output-dir data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1
```

产物：

```text
feature_cache.pt:                 288,070,400 bytes
feature_cache_manifest.json:          157,169 bytes
feature_extractor.pt:                1,967,919 bytes
policy_observations.pt:         23,794,199,929 bytes
policy_observations_manifest:          99,476 bytes
```

feature cache SHA256：

```text
8ab7f2691a21121e63b766a489ea6e9f06964ec493046ca09f5d6358d7873ccf
```

### 15.4 Critic 训练

为了保持与旧简单 20D 实验可比，仍使用 states `40-49` 做 held-out
validation。

MC critic：

```bash
.venv-rocm/bin/python scripts/train_qvgm_critic_mc.py \
  --cache data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache_manifest.json \
  --output-dir checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts300_mc_v1 \
  --steps 5000 \
  --batch-size 256 \
  --learning-rate 3e-4 \
  --weight-decay 1e-4 \
  --hidden-dim 512 \
  --first-hidden-dim 1024 \
  --proprio-feature-dim 256 \
  --ensemble-size 5 \
  --validation-states 40,41,42,43,44,45,46,47,48,49 \
  --seed 1000
```

MC validation：

```text
MSE:                    0.0537325
Q success:              0.254179
Q failure:              0.087948
success-failure margin: +0.166231
ensemble disagreement:  0.027389
action gradient norm:   0.009064
action gradient finite: true
```

Cal-QL/TD critic：

```bash
.venv-rocm/bin/python scripts/train_qvgm_critic_td.py \
  --cache data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache_manifest.json \
  --init-checkpoint checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts300_mc_v1/checkpoint-final.pt \
  --output-dir checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts300_calql_v1 \
  --next-action-source dataset \
  --steps 2000 \
  --batch-size 256 \
  --learning-rate 1e-4 \
  --tau 0.005 \
  --cql-alpha 0.05 \
  --cql-random-actions 10 \
  --cql-reference-noise-std 0.05 \
  --calql \
  --validation-states 40,41,42,43,44,45,46,47,48,49 \
  --seed 1000
```

TD critic 最终 held-out 指标：

```text
TD loss:                0.00627385
Q success:              0.421292
Q failure:              0.234153
success-failure margin: +0.187139
Q dataset:              0.287930
Q random:              -0.361172
dataset-random margin:  +0.649103
ensemble disagreement:  0.014425
action gradient norm:   0.007519
action gradient finite: true
```

这是本系列 20D 实验中关键变化之一：held-out TD loss 首次低于预先使用的
`0.01` gate，同时 Q success 高于 Q failure、Q dataset 高于 Q random，
且 action gradient 有限非零。

critic checkpoint SHA256：

```text
80266a387bccee0d6eeb5daa60177a94afe15aaec86c5135265b4ab2979ddda3
```

### 15.5 原版 residual policy 训练

配置：

```text
configs/experiments/task7_native20d20k_q3_rollouts300_residual.yaml
```

训练命令：

```bash
TOKENIZERS_PARALLELISM=false \
SMOLVLA_ATTENTION_BACKEND=sdpa \
.venv-rocm/bin/python scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/task7_native20d20k_q3_rollouts300_residual.yaml
```

配置保持：

```text
initialization:             20D SFT Base
trainable:                  action expert only
trainable parameters:       99,849,312
steps:                      1000
batch size:                 8
learning rate:              1e-5
warmup:                     250
scheduler decay endpoint:   5000
denoising steps:            10
guidance steps:             5
guidance step size:         0.005
guidance max delta:         0.02
confidence gate:            disabled
Base-anchor:                disabled
target norm bound:          disabled
```

训练结果：

```text
transitions:            60,505
elapsed:              2115.29 s（约 35 分 15 秒）
final loss:             0.000188908
Q improvement:          0.00579131
action delta abs:       0.00115952
target residual norm:   0.722224
target confidence:      1.0
gradient norm:          0.0174561
learning rate:          9.45763e-6
peak VRAM:              7272.73 MiB
```

step 250、500、750 和 final checkpoint 均完整保存。final model SHA256：

```text
88f8e864281e827e4a9911b35eed888614bf6d5f3064b786d4bc0135470cd931
```

### 15.6 50-state eval

评测命令：

```bash
TOKENIZERS_PARALLELISM=false \
SMOLVLA_ATTENTION_BACKEND=sdpa \
PYTHONPATH=/workspace/LIBERO-sim \
LIBERO_CONFIG_PATH=/workspace/QVGM/configs/libero \
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
.venv-rocm/bin/python scripts/run_smolvla_libero_sweep.py \
  --states 0-49 \
  --seeds 2001 \
  --task-id 7 \
  --task-suite libero_spatial \
  --max-steps 240 \
  --action-steps 5 \
  --model-path checkpoints/qvgm_policy/task7_native20d20k_q3_rollouts300_residual_v1/checkpoint-final/pretrained_model \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/qvgm_residual_1000_seed2001
```

逐 episode 审计：

```text
episodes:                exactly 50
local states:            exactly 0-49
global states:           exactly 350-399
seed:                    always 2001
collection/eval seeds:   disjoint（3300 vs 2001）
max steps:               always 240
action/replan:           always 5
critic at inference:     none
online guidance:         disabled
Q selection:             disabled
all actions finite:      true
```

结果：

```text
successes:               32/50
success rate:            64%
Wilson 95% CI:           50.14%–75.86%
mean steps overall:      176.58
mean successful steps:   140.91
median successful steps: 131
```

成功 states：

```text
[0,1,3,8,9,10,11,13,15,17,19,20,23,24,27,28,29,30,31,33,
 34,35,36,37,38,39,40,41,43,44,48,49]
```

失败 states：

```text
[2,4,5,6,7,12,14,16,18,21,22,25,26,32,42,45,46,47]
```

summary SHA256：

```text
1468358087b34b5ce85de69dfc4adf5d1ad96874c6ac7b582c1b7198081cdf6a
```

### 15.7 Paired 对比

相对 20D Base：

```text
Base failure → rollout300 QVGM success:
[1,11,13,19,27,28,29,34,35,38,40]

Base success → rollout300 QVGM failure:
[]

net change:       +11
exact McNemar p:  0.0009765625
```

新 policy 保留了 Base 的全部 21 个成功 state，并额外解决 11 个状态。

相对旧 QVGM-500：

```text
failure → success:
[1,11,13,19,27,28,29,31,34,35,38,40,41,43]

success → failure:
[]

net change:       +14
exact McNemar p:  0.0001220703125
```

相对旧 QVGM-1000：

```text
failure → success:
[1,11,13,27,28,29,31,34,35,38,40,41]

success → failure:
[]

net change:       +12
exact McNemar p:  0.00048828125
```

相对 Conservative QVGM：

```text
failure → success:
[1,10,11,13,17,23,24,27,28,29,31,33,34,35,38,40,41,43]

success → failure:
[]

net change:       +18
exact McNemar p:  0.0000076294
```

### 15.8 结论

这次结果支持“原 20D QVGM 的主要瓶颈是 rollout 数据覆盖，而不是 residual
训练步数或 loss 形式”：

| 20D 方法 | rollout 数 | 成功率 |
|---|---:|---:|
| SFT Base | — | 21/50 (42%) |
| 简单 QVGM-500 | 50 | 18/50 (36%) |
| 简单 QVGM-1000 | 50 | 20/50 (40%) |
| Conservative QVGM-1000 | 50 | 14/50 (28%) |
| **简单 QVGM-1000** | **300 + 扰动** | **32/50 (64%)** |

数据量增加到 60,505 transitions 并加入同 state 的扰动 outcome 后：

```text
held-out TD loss: 0.00627，首次通过 <0.01 gate
Base paired regressions: 0
Base paired improvements: 11
success rate gain over Base: +22 percentage points
```

因此当前单 seed、固定 50-state 协议下，300-rollout 简单 QVGM 是最好的
20D policy，也是第一个同时做到显著提升和 Base-success 零退化的 QVGM
版本。

但当前结论仍限于 `seed=2001`。下一步应保持所有参数和 checkpoint 不变，
用 seeds `2002-2005` 做额外 paired 复验；如果多 seed 仍保持净正向且
Base-success 退化很少，才可把 64% 解释为稳定算法增益，而不只是某一个
flow seed 的结果。

完整流水线从 `2026-07-30T15:21:13Z` 运行至
`2026-07-30T19:38:54Z`，总耗时约 4 小时 17 分 41 秒。

## 16. 50 条扰动 rollout 消融

### 16.1 目的与数据选择

为区分“扰动本身”和“rollout 数量增加”各自的贡献，从已经严格验证的
300-rollout 集合中固定选择每个 reset state 的 `repeat_id=2`：

```text
episodes:                50
states:                  exactly 0-49
episodes per state:      exactly 1
planned sigma:           always 0.03
perturb probability:     0.5 per replan
action/replan:           5
gripper perturbation:    0
transitions:             10,254
perturbed action steps:  5,094
collection seed:         3300
```

这样可以与原始 50 条纯 Base rollout 做近似受控比较：

```text
原始 50-rollout:
  每 state 一条、无 action perturbation

本 50-perturbed-rollout:
  每 state 一条、sigma=0.03、约一半 replan 实际扰动
```

为了避免重复做 VLM feature extraction，使用 episode-aligned index 从已验证
的 300-rollout feature/policy observation cache 精确切片。切片工具：

```text
scripts/subset_qvgm_cache_by_repeat.py
```

命令：

```bash
.venv-rocm/bin/python scripts/subset_qvgm_cache_by_repeat.py \
  --source-dir data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1 \
  --output-dir data/qvgm_buffers/task7_native20d20k_q3_rollouts50_perturbed_v1 \
  --repeat-id 2
```

切片后检查了 episode/state/repeat/sigma/transition 数量，并逐项确认 policy
state 与 critic proprio 对齐。

feature cache SHA256：

```text
b94e9455e55d0b4d5695f89125885ef5dff05716529c990bf94073f04fa62563
```

### 16.2 训练

完整自动流水线：

```bash
cd /workspace/QVGM
setsid scripts/run_task7_native20d_qvgm_rollouts50_perturbed.sh \
  >/dev/null 2>&1 &
```

critic 与 residual policy 的结构、步数、优化器和 validation states 均保持
与原始简单 20D 实验相同：

```text
MC critic:                5000 steps
Cal-QL/TD critic:         2000 steps
validation states:        40-49
residual policy:          1000 steps
confidence gate:          disabled
Base-anchor:              disabled
target norm bound:        disabled
```

50-perturbed critic 最终指标：

```text
held-out TD loss:         0.0252467
Q success:                0.352852
Q failure:                0.225206
success-failure margin:   +0.127646
Q dataset:                0.253526
Q random:                -0.299420
dataset-random margin:    +0.552946
ensemble disagreement:    0.0213215
action gradient norm:     0.00899739
action gradient finite:   true
```

它能正确区分 success/failure 和 dataset/random，action gradient 也有限
非零，但 held-out TD loss `0.02525` 没有通过 `<0.01` gate。相比之下，
300-rollout critic 为 `0.00627`。

critic SHA256：

```text
dde77be6b346f2bf6087afe425cef7e2d6db8d3ea920c7cd5ae9d742efeca502
```

policy 最终指标：

```text
transitions:             10,254
elapsed:               2095.13 s（约 34 分 55 秒）
loss:                    0.000347707
Q improvement:           0.00819649
action delta abs:        0.000917447
target residual norm:    0.634808
target confidence:       1.0
gradient norm:           0.0583496
learning rate:           9.45763e-6
peak VRAM:               7272.73 MiB
```

policy SHA256：

```text
8a255fcfb2f7474a76e7d3b8de745ef1d872ab0acc6c40ffbbbfe19d33c801ad
```

### 16.3 Eval

评测仍使用：

```text
task:                    7
local states:            0-49
global states:           350-399
seed:                    2001
max steps:               240
action/replan:           5
critic at inference:     none
online guidance:         disabled
Q selection:             disabled
all actions finite:      true
```

结果：

```text
successes:               23/50
success rate:            46%
Wilson 95% CI:           32.97%–59.60%
mean steps overall:      189.84
mean successful steps:   130.96
median successful steps: 128
```

成功 states：

```text
[0,3,8,9,10,15,17,19,20,23,24,30,31,34,35,36,37,38,39,43,
 44,48,49]
```

失败 states：

```text
[1,2,4,5,6,7,11,12,13,14,16,18,21,22,25,26,27,28,29,32,
 33,40,41,42,45,46,47]
```

summary SHA256：

```text
b8e1a2a35eb398eb25de820aefcb738be319604ca0c7dc26b832a988c8ccc290
```

### 16.4 Paired 对比

相对 20D Base：

```text
failure → success: [19,34,35,38]
success → failure: [33,41]
net change:        +2
exact McNemar p:   0.6875
```

相对原始纯 Base 50-rollout QVGM-1000：

```text
failure → success: [31,34,35,38]
success → failure: [33]
net change:        +3
exact McNemar p:   0.375
```

相对 300-perturbed-rollout QVGM：

```text
failure → success: []
success → failure: [1,11,13,27,28,29,33,40,41]
net change:        -9
exact McNemar p:   0.00390625
```

### 16.5 结论

50 条扰动 rollout 将成功率从原始 50-rollout QVGM-1000 的 40% 提升到
46%，也比 Base 的 42% 高 4 percentage points。因此扰动本身提供了一些
有用的局部动作信息。

但该提升不显著：

```text
相对 Base:              p=0.6875
相对纯 50-rollout:      p=0.375
```

并且它仍会丢失 Base 的 state 33 和 41，held-out TD loss 也没有通过
`<0.01` gate。300 条扰动数据则达到 64%、相对 Base 为 `+11/-0`，且
critic TD loss 通过 gate。

所以数据消融支持：

```text
扰动有帮助，但只有一条扰动轨迹/state 仍不够；
真正的大幅提升来自每 state 六条轨迹所带来的 coverage 和 outcome diversity。
```

下一步不应继续增加 50-perturbed policy 的训练步数。应保留 300-rollout
policy，并用额外 eval seeds `2002-2005` 验证其 64% 是否稳定。

## 17. 补充：300P critic 上的 Q selection 与 Q guidance 评测

> 执行时间：2026-08-01

### 17.1 目的

此前 300-rollout 实验（第 15 节）只评测了 QVGM residual（64%），Q selection
与 Q guidance 仍停留在 50-rollout critic 的诊断级结果。为在同一合格 critic
下完成四路完备对比，本补充对 300P critic 补跑 guidance grid、Q selection 与
Q guidance 各 50-state 评测。

### 17.2 Guidance grid（300P critic）

使用与旧 20D grid 完全相同的协议（states 40-49 held-out、12 组配置、
batch 512）：

```bash
cd /workspace/QVGM
SMOLVLA_ATTENTION_BACKEND=sdpa .venv-rocm/bin/python \
  scripts/run_q_guidance_grid.py \
  --cache data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache_manifest.json \
  --checkpoint-glob 'checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts300_calql_v1/checkpoint-final.pt' \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/guidance_grid \
  --steps 5,10 --step-sizes 0.005,0.01,0.02 --max-deltas 0.02,0.05 \
  --validation-states 40,41,42,43,44,45,46,47,48,49 --batch-size 512
```

结果：**12/12 配置全部通过 gate**（这是本系列首次；50-rollout critic 均为
0/12）。离线排名最高并用于在线评测的配置：

```text
steps: 10
step size: 0.02
max delta: 0.05
held-out Q improvement mean: 0.0445562
improved transitions: 100%
saturation increase: 0.31319%
all finite: true
```

### 17.3 评测命令

与第 6 节四路协议完全一致（states 0-49、seed 2001、max steps 240、
action/replan 5、SDPA math）：

```bash
cd /workspace/QVGM
COMMON="--states 0-49 --seeds 2001 --task-id 7 --task-suite libero_spatial \
--max-steps 240 --action-steps 5"
CRITIC=checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts300_calql_v1/checkpoint-final.pt
BASE=outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model

# Q selection, N=4
SMOLVLA_ATTENTION_BACKEND=sdpa .venv-rocm/bin/python \
  scripts/run_smolvla_libero_sweep.py $COMMON \
  --model-path "$BASE" --critic-checkpoint "$CRITIC" --critic-mode selection \
  --selection-candidates 4 \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/q_selection_n4_seed2001

# Q guidance（grid 最优配置）
SMOLVLA_ATTENTION_BACKEND=sdpa .venv-rocm/bin/python \
  scripts/run_smolvla_libero_sweep.py $COMMON \
  --model-path "$BASE" --critic-checkpoint "$CRITIC" --critic-mode guidance \
  --guidance-steps 10 --guidance-step-size 0.02 --guidance-max-delta 0.05 \
  --guidance-optimize-prefix-steps 5 --guidance-optimize-action-dims 7 \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/q_guidance_seed2001
```

### 17.4 结果

| 方法 | 成功 | 成功率 | Wilson 95% CI | 成功 mean steps |
|---|---:|---:|---:|---:|
| 20D Base | 21/50 | 42% | 29.38%–55.77% | 138.81 |
| Q selection, N=4 | 18/50 | 36% | 24.14%–49.86% | 134.33 |
| Q guidance（grid 最优） | 34/50 | 68% | 54.19%–79.24% | 169.74 |
| QVGM residual（第 15 节） | 32/50 | 64% | 50.14%–75.86% | 140.91 |

失败 states：

```text
Q selection:
[1,2,4,5,6,7,11,12,13,14,16,18,19,21,22,25,26,27,28,29,31,32,33,
 34,35,38,40,41,42,45,46,47]

Q guidance:
[2,4,10,14,15,17,23,25,29,35,41,42,45,46,47,49]
```

### 17.5 Paired 对比（相对 20D Base）

```text
Q selection:
  failure→success: []
  success→failure: [31,33,41]
  net change:      -3
  exact McNemar p: 0.25

Q guidance:
  failure→success: [1,5,6,7,11,12,13,16,18,19,21,22,26,27,28,32,34,38,40]（19 个）
  success→failure: [10,15,17,23,41,49]（6 个）
  net change:      +13
  exact McNemar p: 0.0146333
```

在线诊断：

```text
Q selection:
  mean Q improvement over first = 0.00242656
  mean candidate Q std          = 0.00185537
  mean ensemble disagreement    = 0.01396678
  selected candidate histogram  = [439,509,558,520]（未坍缩）

Q guidance:
  mean Q improvement            = 0.02259524
  mean action delta abs         = 0.00751765
```

全部 100/100 episode 的 action 均有限；逐 episode 审计确认 local states 恰为
0-49、seed 恒为 2001、global = 350 + local、max steps 240、action/replan 5。

### 17.6 结论

1. 300P critic 的 guidance grid 12/12 通过（此前 50-rollout critic 为 0/12），
   直接证实第 15 节的判断：critic 数据覆盖是 Q 方法的核心瓶颈。
2. 同一合格 critic 下，**Q guidance 达到 68%（+13，p≈0.0146），首次超过
   QVGM residual 的 64%（+11/-0，p≈0.001）**；两路都相对 Base（42%）显著提升，
   且 QVGM 保持"Base 成功 state 零退化"并免 critic 部署。
3. **Q selection（36%，-3）即使有合格 critic 也没有帮助**：其预测 Q 提升
   （0.0024）远小于 guidance 的动作修正（0.0226），说明该 critic 的 chunk 间
   排序分辨率不足以转化为闭环增益——价值信息必须通过动作方向传递。
4. 结论边界不变：全部为单 seed（2001）结果；仍需 seeds 2002-2005 复验
   68% / 64% 的稳定性。

## 18. 补充：50P critic 上的 Q selection 与 Q guidance 评测

> 执行时间：2026-08-01

### 18.1 目的

第 16 节的 50-perturbed 实验只评测了 QVGM residual（46%）。为与第 17 节
300P 的四路完备对照对应，本补充对 50P critic 补跑 guidance grid、Q
selection 与 Q guidance 各 50-state 评测。

### 18.2 Guidance grid（50P critic）

协议与第 17.2 节完全相同（states 40-49 held-out、12 组配置、batch 512）：

```bash
cd /workspace/QVGM
SMOLVLA_ATTENTION_BACKEND=sdpa .venv-rocm/bin/python \
  scripts/run_q_guidance_grid.py \
  --cache data/qvgm_buffers/task7_native20d20k_q3_rollouts50_perturbed_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_native20d20k_q3_rollouts50_perturbed_v1/feature_cache_manifest.json \
  --checkpoint-glob 'checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts50_perturbed_calql_v1/checkpoint-final.pt' \
  --output-dir outputs/task7_q3_native20d20k_rollouts50_perturbed/guidance_grid \
  --steps 5,10 --step-sizes 0.005,0.01,0.02 --max-deltas 0.02,0.05 \
  --validation-states 40,41,42,43,44,45,46,47,48,49 --batch-size 512
```

结果：**0/12 eligible**（critic held-out TD loss `0.0252467` 未通过 `<0.01`
gate，与第 16.2 节一致）。按预注册协议不降低阈值，在线评测使用保守预设
`steps=5, step_size=0.005, max_delta=0.02`，结果标为 diagnostic。

### 18.3 评测命令

与第 6 节协议一致（states 0-49、seed 2001、max steps 240、action/replan 5、
SDPA math）：

```bash
cd /workspace/QVGM
COMMON="--states 0-49 --seeds 2001 --task-id 7 --task-suite libero_spatial \
--max-steps 240 --action-steps 5"
CRITIC=checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts50_perturbed_calql_v1/checkpoint-final.pt
BASE=outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model

# Q selection, N=4
SMOLVLA_ATTENTION_BACKEND=sdpa .venv-rocm/bin/python \
  scripts/run_smolvla_libero_sweep.py $COMMON \
  --model-path "$BASE" --critic-checkpoint "$CRITIC" --critic-mode selection \
  --selection-candidates 4 \
  --output-dir outputs/task7_q3_native20d20k_rollouts50_perturbed/q_selection_n4_seed2001

# Q guidance（保守预设）
SMOLVLA_ATTENTION_BACKEND=sdpa .venv-rocm/bin/python \
  scripts/run_smolvla_libero_sweep.py $COMMON \
  --model-path "$BASE" --critic-checkpoint "$CRITIC" --critic-mode guidance \
  --guidance-steps 5 --guidance-step-size 0.005 --guidance-max-delta 0.02 \
  --guidance-optimize-prefix-steps 5 --guidance-optimize-action-dims 7 \
  --output-dir outputs/task7_q3_native20d20k_rollouts50_perturbed/q_guidance_seed2001
```

### 18.4 结果

| 方法 | 成功 | 成功率 | Wilson 95% CI | 成功 mean steps |
|---|---:|---:|---:|---:|
| 20D Base | 21/50 | 42% | 29.38%–55.77% | 138.81 |
| Q selection, N=4 | 18/50 | 36% | 24.14%–49.86% | 140.00 |
| Q guidance（保守预设） | 29/50 | 58% | 44.23%–70.62% | 141.59 |
| QVGM residual（第 16 节） | 23/50 | 46% | 32.97%–59.60% | 130.96 |

失败 states：

```text
Q selection:
[1,2,4,5,6,7,8,11,12,13,14,16,18,19,21,22,23,25,26,27,28,29,32,
 33,34,35,38,40,41,45,46,47]

Q guidance:
[2,4,5,6,7,8,11,12,14,16,18,21,22,23,25,26,28,32,40,46,47]
```

### 18.5 Paired 对比（相对 20D Base）

```text
Q selection:
  failure→success: [42]
  success→failure: [8,23,33,41]
  net change:      -3
  exact McNemar p: 0.375

Q guidance:
  failure→success: [1,13,19,27,29,34,35,38,42,45]（10 个）
  success→failure: [8,23]（2 个）
  net change:      +8
  exact McNemar p: 0.038574219
```

在线诊断：

```text
Q selection:
  mean Q improvement over first = 0.00224864
  mean candidate Q std          = 0.00170638
  mean ensemble disagreement    = 0.02126802
  selected candidate histogram  = [448,453,567,577]（未坍缩）

Q guidance:
  mean Q improvement            = 0.01068346
  mean action delta abs         = 0.00132136
```

全部 100/100 episode 的 action 均有限；逐 episode 审计确认 local states 恰为
0-49、seed 恒为 2001、global = 350 + local、max steps 240、action/replan 5。

### 18.6 结论

1. 50P critic 的 guidance grid 与旧 50-rollout critic 一样为 0/12 eligible，
   再次确认 critic gate 由数据覆盖决定。
2. **即便 critic 未过 gate，50P 扰动数据下的保守 Q guidance 仍达到
   29/50（58%，+8，p≈0.0386）**，超过 QVGM residual（46%，+2，p=0.69）；
   与 50 条纯 Base rollout 的 guidance（54%，+6，p=0.146）相比，同数量下
   扰动数据让 guidance 由不显著变为显著——"扰动引入的结果多样性"比
   "rollout 数量"更重要。
3. Q selection 在 50P 下同样无帮助（36%，-3），与 300P 结论一致：价值信息
   必须通过动作方向传递。
4. 数据量仍是主排序因素：300P 的 guidance（68%）与 QVGM（64%）全面高于
   50P（58% / 46%）。
5. 结论边界不变：全部为单 seed（2001）结果；仍需多 seed 复验。
