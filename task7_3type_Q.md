# LIBERO-Spatial Task 7：Q Selection、Q Guidance 与 QVGM 实验

## 1. 实验目标

以 LeRobot 原生接口完成 SFT 的 SmolVLA task7 checkpoint 为统一基础策略，
采集 50 条闭环 rollout，训练共享 Q critic，并在统一协议下比较：

1. Base SmolVLA；
2. Test-time Q selection；
3. Test-time Q guidance；
4. QVGM residual policy。

任务：

```text
suite: LIBERO-Spatial
task id: 7
instruction: pick up the black bowl on the stove and place it on the plate
```

本文档只记录本次实际执行的配置、命令和结果；全部训练与评测阶段现已完成，
没有使用旧实验数值代替本次结果。

## 2. 基础策略与训练证据

基础策略：

```text
/workspace/QVGM/outputs/native_lerobot_smolvla_task7_50ep_20k/
checkpoints/020000/pretrained_model
```

训练数据和配置：

```text
50 demonstrations
7111 frames
20,000 updates
batch size 64
BF16
seed 1000
trainable parameters 99,880,992
```

训练于 2026-07-28 03:18:10 UTC 正常结束，日志包含
`Checkpoint policy after step 20000` 和 `End of training`。训练曲线共有 100 个
200-step 指标点：

```text
initial logged loss: 0.375
final loss: 0.007
minimum logged loss: 0.007
```

最终模型 SHA256：

```text
fa4969ccec71b5c5fd4e4d46cd4cbf1763c7ff7fddae54929cda5b809ad93662
```

完整 checkpoint 已验证：

```text
training step: 20000
model tensors: 500
optimizer tensors: 465
preprocessor tensors: 90
postprocessor tensors: 90
RNG tensors: 8
```

## 3. Base 评估

在 action/replan=1、local reset states 0–49、seed 0、最大 240 步的协议下，
原生 SFT checkpoint 的结果为：

```text
successes: 31/50
success rate: 62%
Wilson 95% CI: 48.15%–74.14%
mean successful steps: 155.32
median successful steps: 145
all actions finite: true
```

该结果用于证明最终 checkpoint 可闭环运行。三类 Q 方法的主比较会采用统一的
action/replan=5 协议，并重新生成相同 seed 的 paired base 结果，避免将不同控制频率
直接比较。

实现核对：本实验的 `action/replan=5` 不使用相邻 action chunk 的线性插值、
overlap blending 或 temporal ensemble。每次规划得到完整 chunk 后，直接执行其前
5 个动作；第 5 个动作执行完再根据新观测生成新 chunk，旧 chunk 的剩余动作被丢弃。
策略输出会做 `[-1,1]` clamp，gripper 维会二值化为 `-1/+1`。因此本文中的
action/replan 只表示 open-loop 执行长度，不包含额外的轨迹平滑技巧。

## 4. 50 条 rollout 数据采集协议

本次 Q 训练数据严格为 50 条完整闭环 episode：

```text
suite: libero_spatial
task id: 7
local reset states: 0-49
rollouts per state: 1
total rollouts: 50
collection seed: 3000
maximum episode length: 240
action execution: 5 actions / replan
policy: native task7 20k checkpoint
perturbation: none
```

每条 pickle 保存：

- 每步双相机图像与 8D state；
- 实际执行的 7D action；
- reward、terminated、truncated；
- 策略预测 action chunk；
- task/local/global reset ID；
- flow-noise seed 和 checkpoint 绝对路径。

输出目录：

```text
/workspace/QVGM/data/collected_pickle/task7_native20k_rollouts50_q3_v1
```

采集命令：

```bash
PYTHONPATH=/workspace/LIBERO-sim \
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
.venv-rocm/bin/python scripts/collect_libero_suite_critic_rollouts.py \
  --suite libero_spatial \
  --task-ids 7 \
  --states 0-49 \
  --repeats 1 \
  --expected-total 50 \
  --model-path outputs/native_lerobot_smolvla_task7_50ep_20k/checkpoints/020000/pretrained_model \
  --output-dir data/collected_pickle/task7_native20k_rollouts50_q3_v1 \
  --action-steps 5 \
  --max-steps 240 \
  --seed 3000
```

采集于 2026-07-28 06:02 UTC 完成，并已通过整集 validator：

```text
episodes: 50
state coverage: 0-49（无缺失、无重复）
successes/failures: 40/10
collection success rate: 80%
total transitions: 8265
mean episode steps: 165.3
all actions finite: true
dataset identity SHA256:
1373248d595b653e6304be94a4997896a94e0ed27f3c796db1f94d14d76099a6
```

`rollout_manifest.json` 还记录了每个 pickle 的绝对路径、文件大小、SHA256、local/global
state、成功标记和实际步数。

运行信息：

```text
PID/PGID: 1945568
log: outputs/logs/task7_native20k_rollouts50_q3_v1.log
```

采集结束后的验证、特征缓存、critic 训练、guidance grid、QVGM residual 训练和
四路测试已由可恢复流水线接管：

```text
pipeline PID/PGID: 1950039
script: scripts/run_task7_native20k_q3_pipeline.sh
log: outputs/logs/task7_native20k_q3_pipeline.log
```

阶段状态（2026-07-28）：

- 冻结 SmolVLA prefix 特征缓存：完成；
- policy observation cache：完成；
- Monte-Carlo critic 5000 steps：完成；
- TD/Cal-QL critic 2000 steps：完成并通过 gate；
- Q-guidance 12 组离线网格：完成，10 组通过 gate；
- QVGM residual：500/500 完成，最终 checkpoint 和 trainer state 已保存；
- 四路 50-state 评测：全部完成（每种方法 50/50）；
- 流水线：2026-07-28 07:58:35 UTC 正常结束，无残留评测进程。

## 5. Q critic 与三类方法的统一定义

### 5.1 共享 Q critic

50 条 episode 将转换为 horizon=5 的 chunk transitions。冻结 SmolVLA prefix，
提取视觉—语言—状态特征。由于每个 reset state 只有一条 episode，不能进行同 state
内 episode 留出；本实验固定用 states 0–39 训练、states 40–49 验证，保证验证
transition 不与训练 episode 混合。critic 是 5-head ensemble，首先拟合
Monte-Carlo return，再以
H-step TD/Cal-QL 精调。

critic 的最低验收条件：

- validation 指标全部有限；
- `Q(success) > Q(failure)`；
- `Q(dataset) > Q(random)`；
- action gradient 有限且非零；
- Q 值范围受控；
- checkpoint 记录 feature-cache SHA256 与切分索引。

### 5.2 Q selection

每次独立采样多个 SmolVLA action chunks，用 ensemble mean Q 评分，执行最高分 chunk
的前 5 个动作。Q selection 不对 action 求梯度。

### 5.3 Q guidance

以基础策略 sampled chunk 为起点，对前 5 步、7 个 action 维度执行受约束 Q ascent。
离线 grid 会选择 ascent steps、step size 和 max delta；必须满足有限性、最大改变量、
keep-best non-regression 和 action saturation gate。

### 5.4 QVGM

用通过 gate 的 Q critic 离线构造受约束 Q-ascent target，训练 residual velocity
policy。部署时只运行导出的 residual SmolVLA policy，不再调用 critic。

## 6. 统一测试协议

最终四路测试统一使用：

```text
suite: libero_spatial
task: 7
local reset states: 0-49
one rollout per state per method
paired inference seed: 2001
maximum episode length: 240
action execution: 5 actions / replan
all actions must be finite
```

汇总将包含：

- successes / 50 与 Wilson 95% CI；
- 相对 paired base 的成功率差；
- failure→success 与 success→failure states；
- 成功 episode 平均/中位步数；
- Q 预测增益、ensemble disagreement；
- checkpoint/config/cache SHA256；
- 训练和评估实际耗时。

## 7. 实际运行记录与结果

### 7.1 Critic 与 guidance grid 中间结果

TD/Cal-QL 最终 held-out state validation：

```text
TD loss: 0.00865088
Q range: [-0.04328, 1.06236]
Q(success): 0.61872
Q(failure): 0.41624
Q(dataset): 0.58733
Q(random): -0.39953
action gradient norm: 0.009375
action gradient finite: true
```

critic 满足预设的有限性、TD loss、Q range、success/failure、dataset/random 和
action-gradient gate。

guidance grid 共 12 组，其中 10 组通过 gate；两组
`steps=10, step_size=0.02` 因 action saturation increase 超过 0.5% 被拒绝。
离线排名最高的合格配置是：

```text
steps: 5
step size: 0.02
max delta: 0.05
held-out Q improvement mean: 0.031398
improved transitions: 100%
saturation increase: 0.39498%
all finite: true
```

### 7.2 ROCm residual 崩溃与 SDPA 修复

首次正式 residual 训练在第一个 update 前发生 `SIGSEGV`。batch size 从 8 降至 1
仍能复现；开启 Python faulthandler 后，native fault 位于离线 Q-target 构造阶段
critic 的 FP32 `Linear` GPU kernel，而不是 Python 异常。切换 CK/Triton
FlashAttention 均不能解决。

修复包含两项：

1. 按用户要求，将 SmolVLA attention 设置为 PyTorch SDPA，并显式固定
   `SDPBackend.MATH`，保证不会调用 CK/Triton FlashAttention；
2. frozen critic 仅用于生成 detached Q-guidance target，故将其放在 CPU，target
   生成后再传回 GPU；这不改变对 SmolVLA action expert 的梯度定义。

SDPA 与原 eager attention 的合成输入对照：

```text
backend: sdpa_attention_forward
output shape: (2, 5, 32)
all finite: true
max absolute error: 2.98e-7
```

修复后的 batch=1、1-step 完整 forward/backward：

```text
loss: 0.00148815
Q improvement: 0.0153535
action delta mean: 0.00247201
gradient norm: 0.198242
peak process VRAM: 2604 MiB
exit code: 0
```

正式可恢复流水线已用 SDPA 重启，PID/PGID `1985591`。

### 7.3 QVGM residual 正式训练结果

正式训练于 500/500 steps 正常结束：

```text
transitions: 8265
elapsed: 997.65 s（约 16.63 分钟）
peak process VRAM: 7272.37 MiB
final loss: 0.000347886
final Q improvement: 0.00724986
final action delta mean: 0.000977372
final target residual norm: 0.583947
final gradient norm: 0.036377
all logged metrics finite: true
critic required for residual inference: false
```

最终权重：

```text
checkpoints/qvgm_policy/task7_native20k_q3_residual_v1/
checkpoint-final/pretrained_model/model.safetensors
size: 859 MiB
```

训练结束后流水线自动进入统一评测，并已顺序完成 Base、Q selection、Q guidance
和 QVGM residual 四路各 50 条 rollout。

### 7.4 四路统一闭环评测结果

四种方法均使用完全相同的 task、50 个 reset states、seed 2001、240-step 上限、
action/replan=5 和 SDPA math backend。结果如下：

| 方法 | 成功 | 成功率 | Wilson 95% CI | 成功平均步数 | 成功中位步数 | Action finite |
|---|---:|---:|---:|---:|---:|---:|
| Base | 43/50 | 86% | 73.81%–93.05% | 147.60 | 135.0 | true |
| Q selection, N=4 | 42/50 | 84% | 71.49%–91.66% | 140.88 | 133.5 | true |
| Q guidance | 41/50 | 82% | 69.20%–90.23% | 143.71 | 142.0 | true |
| QVGM residual | 43/50 | 86% | 73.81%–93.05% | 142.37 | 138.0 | true |

失败 states：

```text
Base:
9, 13, 14, 17, 27, 28, 46

Q selection:
0, 6, 10, 13, 14, 17, 28, 46

Q guidance:
6, 7, 10, 13, 14, 15, 17, 43, 46

QVGM residual:
0, 5, 13, 14, 17, 19, 46
```

相对 paired Base 的逐 state 转换：

| 方法 | failure→success | success→failure | 净成功数 |
|---|---|---|---:|
| Q selection | 9, 27 | 0, 6, 10 | -1 |
| Q guidance | 9, 27, 28 | 6, 7, 10, 15, 43 | -2 |
| QVGM residual | 9, 27, 28 | 0, 5, 19 | 0 |

Q selection 在线诊断（50 个 episode 的 episode-level mean）：

```text
Q improvement over first candidate: 0.00267037
candidate Q std: 0.00210783
selected ensemble disagreement: 0.0206662
selected candidate histogram [0,1,2,3]: [363,450,327,444]
```

直方图没有坍缩到固定 candidate，critic 确实改变了选择；但本次单 seed 闭环成功率
从 86% 降至 84%。

Q guidance 在线诊断：

```text
mean predicted Q improvement: 0.0252410
mean absolute action delta: 0.00454107
```

尽管 critic 对所有离线 validation transitions 都预测正向提升，在线成功率从 86%
降至 82%。这说明当前 50-rollout critic 的局部 Q 梯度不能可靠地转化为闭环成功率，
存在典型的 offline critic extrapolation / model exploitation 风险。

QVGM residual 与 Base 都是 43/50；它修复了 Base 失败的 states 9、27、28，同时在
states 0、5、19 产生回退。成功 episode 的平均长度从 147.60 降至 142.37，减少约
5.23 steps，但中位数从 135 增至 138。因此本次证据支持“成功率持平、平均成功轨迹
略短”，不支持 QVGM 在单 seed 下提升成功率。

三种方法相对 Base 的 Wilson 区间高度重叠；paired discordant counts 也很少。
因此不应把 2–4 个百分点的差异解释为确定的总体性能差异。若要得出统计性结论，
需要增加独立 inference seeds 或每个 state 多次 rollout。

### 7.5 产物哈希

```text
rollout manifest:
e0ee3f10aa0dfb192c87088537a13401775f49b782c7e28d2419b96374ec3be5

rollout dataset identity:
1373248d595b653e6304be94a4997896a94e0ed27f3c796db1f94d14d76099a6

feature cache:
ec91d99f983b4c0679ea014629b02b64eb6abea3897fc1d19a1ef934756cca92

MC critic:
b69c238380902a04753f191c41205c87bdd43eead68aee78c22a8d487200a1dc

TD/Cal-QL critic:
b6cd15865e39978c64c10c8a5db00d95f9f8b2e104ccdc2f3a6b3fc7e3fa0bf4

QVGM residual model:
eab221c3792ca59df8f3f106a071c57224d18cc0e0eb9a77562e38b2b6ac8a06
```

### 7.6 本次实验结论

1. 50 条 rollout 足以训练出满足离线 gate、区分 success/failure 且具有有限 action
   gradient 的 critic。
2. Q selection 和 Q guidance 都实际改变了 action 决策，但在本次严格 paired 的
   50-state、单 seed 测试中没有超过 Base。
3. QVGM residual 保持了 Base 的 43/50 成功率，并降低成功 episode 的平均步数；
   部署时不依赖 critic。
4. 离线预测 Q improvement 不能单独作为在线 policy improvement 的证据；最终结论
   必须以闭环 paired rollouts 为准。
5. 下一轮最有价值的实验是增加 seeds，并增强 critic 数据覆盖（同 state 多种
   policy/noise rollouts），而不是继续放大 guidance step size；更强的 grid 项已经
   因 action saturation gate 被拒绝。

## 8. 可复现命令清单

除非特别说明，以下命令均在 `/workspace/QVGM` 执行。公共运行环境为：

```bash
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/workspace/LIBERO-sim${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=/workspace/QVGM/configs/libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export SMOLVLA_ATTENTION_BACKEND=sdpa
PY=/workspace/QVGM/.venv-rocm/bin/python
MODEL=outputs/native_lerobot_smolvla_task7_50ep_20k/checkpoints/020000/pretrained_model
ROLLOUTS=data/collected_pickle/task7_native20k_rollouts50_q3_v1
BUFFER=data/qvgm_buffers/task7_native20k_q3_v1
```

`SMOLVLA_ATTENTION_BACKEND=sdpa` 选择 PyTorch
`scaled_dot_product_attention`，实现中显式固定 `SDPBackend.MATH`，因此不会在
ROCm 上静默回退到 CK 或 Triton FlashAttention。该设置用于后续 QVGM residual
训练和四路统一评测。

### 8.1 采集 50 条 rollout

```bash
$PY scripts/collect_libero_suite_critic_rollouts.py \
  --suite libero_spatial \
  --task-ids 7 \
  --states 0-49 \
  --repeats 1 \
  --expected-total 50 \
  --model-path "$MODEL" \
  --output-dir "$ROLLOUTS" \
  --action-steps 5 \
  --max-steps 240 \
  --seed 3000
```

### 8.2 整集校验与特征/观测缓存

```bash
$PY scripts/validate_task7_rollouts50.py "$ROLLOUTS" \
  --output "$ROLLOUTS/rollout_manifest.json"

$PY scripts/cache_qvgm_features.py \
  --pickle-dir "$ROLLOUTS" \
  --output-dir "$BUFFER" \
  --model-path "$MODEL" \
  --horizon 5 \
  --gamma 0.99 \
  --feature-dim 512 \
  --projection-seed 1000 \
  --batch-size 8

$PY scripts/cache_qvgm_policy_observations.py \
  --feature-cache "$BUFFER/feature_cache.pt" \
  --feature-manifest "$BUFFER/feature_cache_manifest.json" \
  --output-dir "$BUFFER"
```

### 8.3 Monte-Carlo critic 与 TD/Cal-QL critic

固定训练 states 0–39、验证 states 40–49：

```bash
$PY scripts/train_qvgm_critic_mc.py \
  --cache "$BUFFER/feature_cache.pt" \
  --manifest "$BUFFER/feature_cache_manifest.json" \
  --output-dir checkpoints/qvgm_critic/task7_native20k_q3_mc_v1 \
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

$PY scripts/train_qvgm_critic_td.py \
  --cache "$BUFFER/feature_cache.pt" \
  --manifest "$BUFFER/feature_cache_manifest.json" \
  --init-checkpoint checkpoints/qvgm_critic/task7_native20k_q3_mc_v1/checkpoint-final.pt \
  --output-dir checkpoints/qvgm_critic/task7_native20k_q3_calql_v1 \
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

### 8.4 Q guidance 离线网格

```bash
$PY scripts/run_q_guidance_grid.py \
  --cache "$BUFFER/feature_cache.pt" \
  --manifest "$BUFFER/feature_cache_manifest.json" \
  --checkpoint-glob \
    'checkpoints/qvgm_critic/task7_native20k_q3_calql_v1/checkpoint-final.pt' \
  --output-dir outputs/task7_q3_native20k/guidance_grid \
  --steps 5,10 \
  --step-sizes 0.005,0.01,0.02 \
  --max-deltas 0.02,0.05 \
  --validation-states 40,41,42,43,44,45,46,47,48,49 \
  --batch-size 512
```

### 8.5 QVGM residual policy 训练

```bash
$PY scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/task7_native20k_q3_residual.yaml
```

该 YAML 固定使用 500 updates、batch size 8、LR `1e-5`、warmup 250，
并以 `steps=5, step_size=0.005, max_delta=0.02` 的保守 Q guidance 生成训练
target。最终文档会同时记录实际选择出的 test-time guidance grid 参数；二者不混用。

### 8.6 四路统一闭环评测

公共参数：

```bash
COMMON_EVAL="--states 0-49 --seeds 2001 --task-id 7 \
--task-suite libero_spatial --max-steps 240 --action-steps 5"
CRITIC=checkpoints/qvgm_critic/task7_native20k_q3_calql_v1/checkpoint-final.pt
```

Base：

```bash
$PY scripts/run_smolvla_libero_sweep.py $COMMON_EVAL \
  --model-path "$MODEL" \
  --output-dir outputs/task7_q3_native20k/base_seed2001_action5
```

Q selection（4 candidates）：

```bash
$PY scripts/run_smolvla_libero_sweep.py $COMMON_EVAL \
  --model-path "$MODEL" \
  --critic-checkpoint "$CRITIC" \
  --critic-mode selection \
  --selection-candidates 4 \
  --output-dir outputs/task7_q3_native20k/q_selection_n4_seed2001
```

Q guidance（下列三个参数将由离线 grid 的最高合格项替换）：

```bash
$PY scripts/run_smolvla_libero_sweep.py $COMMON_EVAL \
  --model-path "$MODEL" \
  --critic-checkpoint "$CRITIC" \
  --critic-mode guidance \
  --guidance-steps "$GUIDANCE_STEPS" \
  --guidance-step-size "$GUIDANCE_LR" \
  --guidance-max-delta "$GUIDANCE_DELTA" \
  --guidance-optimize-prefix-steps 5 \
  --guidance-optimize-action-dims 7 \
  --output-dir outputs/task7_q3_native20k/q_guidance_seed2001
```

QVGM residual：

```bash
$PY scripts/run_smolvla_libero_sweep.py $COMMON_EVAL \
  --model-path \
    checkpoints/qvgm_policy/task7_native20k_q3_residual_v1/checkpoint-final/pretrained_model \
  --output-dir outputs/task7_q3_native20k/qvgm_residual_seed2001
```

完整可恢复入口为：

```bash
./scripts/run_task7_native20k_q3_pipeline.sh
```

该入口仅跳过已经存在且完整的阶段产物；所有 stdout/stderr 写入
`outputs/logs/task7_native20k_q3_pipeline.log`。
