# LIBERO-Long (`libero_10`) 实验记录

本目录记录 SmolVLA → 300 fixed rollouts → RLT/Cal-QL → Q-selection/Q-guidance/Q-VGM 的多任务复现实验。SFT、固定 rollout 数据、critic、Q-selection 和 Q-VGM 训练已经完成；Q-guidance 正式评测及 Q-VGM checkpoint 闭环门控正在执行。Spatial task 7 的数值不作为 Long 结果。

## 数据

- suite：本机标准 LIBERO 的 `libero_10`，即通常所说 LIBERO-Long；
- 10 tasks，每任务 50 demonstrations；
- 合计 500 demonstrations、138,090 frames；
- 数据根目录：`/mnt/public/datasets/LIBERO/libero/datasets/libero_10`；
- task id、语言和 HDF5 映射由 `configs/experiments/libero_long_sft_public_recipe_20k.yaml` 冻结。

SFT 使用所有 10 个任务的联合 mean/std normalization，并做 task-balanced sampling。配方为 20k updates、batch 64、BF16、AdamW、peak LR `1e-4`、warmup 1,000、cosine horizon 30,000、minimum LR `2.5e-6`、seed 1000。

## 300 条 critic rollout 协议

“总共 300 条”固定解释为：10 tasks × 每任务 30 episodes。每个任务使用 local reset states 0–29，各一次；不是每任务 300 条。

```text
suite: libero_10
task ids: 0–9
reset states per task: 0–29
repeats: 1
total: 300
action execution: 5 actions/replan
max episode steps: 600
policy: frozen Long SFT
environment action perturbation: none
```

collector 会 assert 计划严格为 300，记录 `(task_id, reset_state_id, repeat_id)`、language、global reset id 和每次 flow-noise seed，并支持多 worker 断点续采。

## critic 数据切分

300 条均进入固定离线数据集，但模型选择使用 task-stratified episode split：每任务 states 0–24 为 train，25–29 为 validation。因此 train/validation 各自覆盖全部 10 tasks，且完整 episode 不跨 split。

RLT 与 critic 复用 Spatial 验证过的结构：learned 2048D RLT、8→256 proprio projection、五头 H=5×7 ensemble、1024→512 hidden、action 每层注入。流程为 MC warm-start → H-step TD (`next_action_source=dataset`) → Cal-QL。多任务训练按 task-balanced weights 采样。

## 正式评测协议

所有方法在相同 `(task, reset state, seed)` 上 paired evaluation，分别报告 per-task success 和 suite macro average：

1. frozen SFT；
2. test-time Q-selection，正式配置 N=4；
3. test-time Q-guidance：10 gradient steps、step size `.02`、max delta `.05`，只优化 chunk 前 5 actions 的前 6 个连续维度，冻结 gripper；
4. Q-VGM residual velocity checkpoints 500/1000/1500/2000，按独立 suite 闭环结果选择，不默认采用 latest。

Q-selection/Q-guidance 推理时需要 critic；Q-VGM 导出策略推理时不加载 critic。

正式闭环均使用 seed 2001、最多 600 environment steps、`5 actions/replan`。Q-selection 和 Q-guidance 在 10 tasks × 50 states 上执行；Q-VGM 先在 SFT 已有的 paired 子集上选择 checkpoint。checkpoint-500 与 checkpoint-1000 在 states 0–9 上仍并列，因此按预注册规则保留二者，并分别扩展到完整 10×50，而不是默认采用 latest。

## 已完成正式结果

### SFT

相同 states 0–4 的 `10 tasks × 5 trials`：`25/50 = 50.0%`。

### Q-selection (N=4)

完整 `10 tasks × 50 states`：`246/500 = 49.2%`，suite Wilson 95% CI `44.8%–53.6%`。
每任务成功数为 `[13, 23, 29, 47, 24, 43, 11, 10, 8, 38] / 50`。

与 SFT 相同 states 0–4 的严格配对子集：

```text
SFT:                  25/50
Q-selection N=4:     28/50
paired difference:   +6pp
failure -> success:  10
success -> failure:  7
exact McNemar p:     0.6291
```

因此点估计为正，但在 50 个 paired episodes 上不显著。完整结果见 [q_selection_n4_results.md](q_selection_n4_results.md)。

### Q-guidance

完整 `10 tasks × 50 states`：`297/500 = 59.4%`，suite Wilson 95% CI `55.0%–63.6%`。
每任务成功数为 `[20, 27, 42, 47, 28, 43, 24, 19, 14, 33] / 50`。500 个
`(task,state,seed)` 全部唯一，所有执行动作有限。

与 SFT 的 states 0–4 严格配对子集为 `29/50` 对 `25/50`，净增 `+8pp`，7 个 F→S、
3 个 S→F，bootstrap 95% CI `[-4pp,+20pp]`，McNemar `p=0.3438`。点估计为正，但该
50 条配对证据尚不显著。详见 [q_guidance_suite.md](q_guidance_suite.md) 和
[q_guidance_paired_states0_4.md](q_guidance_paired_states0_4.md)。

### Q-VGM 训练

正式 residual velocity matching 已完成 2,000 steps，保存 checkpoint 500/1000/1500/final。final training loss 为 `4.05e-5`，离线预测 Q improvement 为 `+2.57e-4`，平均 action delta 为 `5.66e-5`；导出策略推理不加载 critic。闭环 checkpoint 门控仍以真实 success 为准，不以训练 loss 或 critic 预测选 latest。

### Q-VGM checkpoint-500 门控

相同 `10 tasks × states 0–4`、seed 2001 的严格配对闭环：

```text
SFT:                  25/50 (50%)
Q-VGM checkpoint-500:26/50 (52%)
paired difference:   +2pp, bootstrap 95% CI [-8pp, +12pp]
failure -> success:  4
success -> failure:  3
exact McNemar p:     1.0
```

全部动作有限，Q-VGM 推理未加载 critic。当前点估计略正但不显著，需与 checkpoint 1000/1500/final 的相同门控结果比较后再选择正式 10×50 checkpoint。详见 [qvgm_step000500_gate.md](qvgm_step000500_gate.md)。

### Q-VGM final 门控

final checkpoint 在相同 paired gate 上同样为 `26/50 = 52%`，与 checkpoint-500 并列：

```text
SFT:                  25/50 (50%)
Q-VGM final:          26/50 (52%)
paired difference:   +2pp, bootstrap 95% CI [-10pp, +14pp]
failure -> success:  5
success -> failure:  4
exact McNemar p:     1.0
```

尽管总成功数相同，两者有 4/50 个 paired episodes 的结果不同（24 个共同成功、22 个共同失败），因此不能把二者视为逐 state 等价。按预注册的门控比较规则，不使用 latest 作为并列 tiebreak；继续等待 checkpoint-1000 和 checkpoint-1500，再决定是否存在唯一最高点估计。详见 [qvgm_final_gate.md](qvgm_final_gate.md)。

### Q-VGM checkpoint-1000 门控

checkpoint-1000 最终同样为 `26/50 = 52%`：

```text
SFT:                  25/50 (50%)
Q-VGM checkpoint-1000:26/50 (52%)
paired difference:   +2pp, bootstrap 95% CI [-10pp, +14pp]
failure -> success:  6
success -> failure:  5
exact McNemar p:     1.0
```

它在前 7 tasks 一度落后 SFT 3 次，但在 tasks 8–9 追回；这说明不能用不完整的 task 前缀选择 checkpoint。当前 checkpoint-500、checkpoint-1000、final 三者均为 26/50，继续等待 checkpoint-1500 后执行四门控比较。详见 [qvgm_step001000_gate.md](qvgm_step001000_gate.md)。

### Q-VGM checkpoint-1500 与四门控比较

checkpoint-1500 为 `24/50 = 48%`：相对 SFT 为 `-2pp`，4 个 failure→success、5 个 success→failure，bootstrap 95% CI `[-14pp,+10pp]`，McNemar `p=1.0`。详见 [qvgm_step001500_gate.md](qvgm_step001500_gate.md)。

四 checkpoint 的首轮共同门控结果为：

| Checkpoint | Success | Paired diff | F→S | S→F |
|---|---:|---:|---:|---:|
| 500 | 26/50 | +2pp | 4 | 3 |
| 1000 | 26/50 | +2pp | 6 | 5 |
| 1500 | 24/50 | -2pp | 4 | 5 |
| final | 26/50 | +2pp | 5 | 4 |

因此 1500 被排除，500/1000/final 三方并列最高。比较器按预注册规则不给出唯一推荐；当前使用未参与首轮门控的 states 5–9，并补充相同 states 的 SFT baseline，执行第二轮 `10 tasks × 5 states` 严格配对 tie-break。四门控完整比较见 [qvgm_gate_comparison.md](qvgm_gate_comparison.md)。

### Q-VGM 二级门控与正式 10×50

states 0–9 的 100 条合并门控中，checkpoint-500 与 checkpoint-1000 均为 `55/100`，相对
SFT `52/100` 均为 `+3pp`；final 为 `52/100`。由于前两者仍并列，二者都被保留并完成正式
10×50，避免用 latest 或额外小样本规则任意破局：

| Checkpoint | Success | Wilson 95% CI | Per-task successes / 50 |
|---|---:|---:|---|
| 500 | 276/500 (55.2%) | 50.8%–59.5% | `[16,28,41,48,19,47,23,17,16,21]` |
| 1000 | 269/500 (53.8%) | 49.4%–58.1% | `[12,27,37,47,19,48,26,15,18,20]` |

两份正式结果均覆盖 500 个唯一 `(task,state,seed)`，且所有动作有限。完整统一结果见
[method_comparison_final.md](method_comparison_final.md)。

## 2026-07-17 图像方向审计

第一版 Long checkpoint 使用了未旋转的 HDF5 原始相机图像，而 RLinf 在环境评测时会将 simulator 图像旋转 180°。task 0/state 0 的 agent-view 像素审计中，直接对齐 MAE 为 48.03，旋转 180° 后为 10.92；因此第一版训练和 action-5 输出标记为无效诊断结果，不用于最终比较。

修正版 dataset 对 agent-view 和 wrist 图像统一执行 180° 旋转，正式 checkpoint 改为：

```text
checkpoints/smolvla_libero_long/orientation_fixed_v2_public_recipe_20k
```

按实验决定，闭环执行协议继续保留 `5 actions/replan`，以便与 H=5 critic、Q-selection、Q-guidance 和 Q-VGM 使用同一执行 horizon。

## 当前状态

- [x] 10-task HDF5 映射与数据统计
- [x] 多任务 dataset、联合 normalization、task-balanced SFT sampler
- [x] `libero_10` evaluator reset smoke
- [x] 精确 300-episode resumable collector 与真实落盘 smoke
- [x] 多任务 `(task_id,state_id)` manifest 与 RLT split
- [x] critic / Q-VGM task-balanced sampling 支持
- [x] 发现并验证第一版 HDF5/live-env 图像方向错位
- [x] orientation-fixed Long SmolVLA 20k 完成
- [x] SFT suite baseline（5 trials/task：25/50，50%）
- [x] 300 rollouts 完成（153/300，51%；10 tasks × 30 states）
- [x] RLT / MC / TD / Cal-QL
- [x] Q-selection N=4 正式 10×50 评测与报告
- [x] Q-guidance 正式 10×50 评测、coverage audit 与 paired audit
- [x] Q-VGM observation cache 与 2,000-step residual velocity 训练
- [x] Q-VGM 四个 checkpoint 的首轮 states 0–4 闭环门控
- [x] Q-VGM 并列候选的 states 5–9 二级门控、两份 10×50 正式评测与最终 suite 报告
- [x] Q-selection / Q-guidance / Q-VGM 最终统一比较报告

详细命令见 [reproduction.md](reproduction.md)。
