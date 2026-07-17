# Task 7 全 50 states 参数搜索网格

## 目标

使用 LIBERO-Spatial task 7 的全部 50 个 reset states 收集离线交互数据，并在
相同 50 states 上使用全新的 flow seeds 做 Base/Guided 配对评测。这个实验验证
的是已有状态支持上的 offline policy improvement，不把它表述成未见 reset state
泛化。

机器可读配置位于：

`configs/experiments/task7_qvgm_full50_search.yaml`

## 1. 数据配置

| 参数 | 值 |
|---|---|
| Reset states | 0--49 |
| Action/replan | 5 |
| Episode 最大步数 | 240 |
| 环境动作扰动 | 关闭 |
| 每步扰动概率 | **0.0** |
| 文件名/采集计划 sigma 标签 | 0、0.01、0.03、0.05（不实际施加） |
| Base 成功 state | 每 state 3 episodes |
| Base 失败 state | 每 state 6 episodes |

按 Q-VGM 的 fixed SFT-policy rollout 设定重新采集后，共 189 episodes、31,903
transitions，覆盖全部 50 states；其中成功 129 episodes、失败 60 episodes，实际
扰动 action steps 为 0。

## 2. Train/validation 划分

所有 50 states 都进入 critic 的训练支持，但每个 state 内保留不同 collection
seed 的 validation episodes：

| 每 state episode 数 | Train repeats | Validation repeats |
|---:|---|---|
| 3 | 0、1 | 2 |
| 6 | 0、1、2、3 | 4、5 |

训练与 validation 的 collection/flow seeds 必须严格不同。最终评测再使用第三组
未在采集和训练中出现的 flow seeds。

## 3. Critic 固定参数

| 阶段 | Steps | Batch | LR | 其他参数 |
|---|---:|---:|---:|---|
| MC | 5000 | 256 | 3e-4 | ensemble=5，1024→512，RLT=2048，proprio=256 |
| TD dataset | 2000 | 256 | 1e-4 | tau=0.005，next action=dataset H=5 chunk |
| Cal-QL | 2000 | 256 | 1e-4 | tau=0.005，10 random + 10 local candidates |

## 4. Cal-QL 训练网格

不再测试 `α=0.01`。训练网格为：

| 参数 | 候选值 |
|---|---|
| Cal-QL α | **0.03、0.05、0.07** |
| Reference noise std | **0.03、0.05、0.10** |
| Random action count | 固定 10 |
| Calibration floor | 固定 MC return |

笛卡尔积共 **3 × 3 = 9 个 critic**：

| 编号 | α | Local OOD noise std |
|---:|---:|---:|
| C1 | 0.03 | 0.03 |
| C2 | 0.03 | 0.05 |
| C3 | 0.03 | 0.10 |
| C4 | 0.05 | 0.03 |
| C5 | 0.05 | 0.05 |
| C6 | 0.05 | 0.10 |
| C7 | 0.07 | 0.03 |
| C8 | 0.07 | 0.05 |
| C9 | 0.07 | 0.10 |

之所以搜索 local noise，而不是只搜索 α，是因为 guidance 在 SmolVLA 动作附近
工作。均匀随机 OOD 惩罚控制远处分布外动作，local noise 才更直接影响参考动作
附近的 Q 曲面。

### Critic 硬门槛

- validation TD loss ≤ 0.01；
- `Q(success) > Q(failure)`；
- `Q(dataset) > Q(random)`；
- action gradient 有限且非零；
- validation Q 全部保持在 `[-2, 2]`，避免过度保守或发散。

原计划通过门槛后只保留前 2 个 critic。实际执行时，为完整比较 α 和 local noise
的交互，9 个 critic 均进入 guidance 搜索；最终选择时仍排除未通过硬门槛的 critic。

## 5. Guidance 离线网格

固定：

- 优化完整 H=5 chunk；
- 优化全部 7 个动作维度；
- gradient norm 上限为 1.0。

搜索：

| 参数 | 候选值 |
|---|---|
| Ascent steps | 5、10 |
| Step size | 原始 0.01、0.02；安全扩展 0.005 |
| Max delta | 0.02、0.05 |

每个 critic 有 `2 × 2 × 2 = 8` 个 guidance 配置；9 个 critic 共 **72 个离线
guidance 原始组合**。72 个组合均得到有限数值且通过 keep-best/max-delta 检查，
但全部超过预先声明的 action saturation `+0.005` 门槛。因此不放宽门槛，增加
`step_size=0.005` 的 36 个安全扩展组合；其中 12 个通过全部门槛。总计实际评估
**108 个离线组合**。

这里不搜索更激进的 `step_size=0.05` 或 `max_delta=0.2`，因为此前已经观察到
真实闭环退化。

## 6. 闭环评测网格

### Runtime smoke

- states：0、25、40；
- fresh flow seed：2000；
- 使用离线门槛选定的唯一候选，不再用闭环结果搜索参数；
- Base 2/3，Guided 3/3，验证 H=5 执行、RLT、critic 和 guidance 运行路径。

### Final

- states：0--49；
- fresh flow seed：2001，与采集 seed 严格隔离；
- 只评测 screening 最优的 1 个配置；
- 每个 state 用同一 seed 分别测试 Base 和 Guided；
- 共 50 × 2 = **100 个 paired episodes**。

seed 2000 只作为运行路径 smoke，不进入最终成功率；最终配置在运行该 smoke 前已由
critic/offline gate 固定。

## 7. 最终报告指标

- Base 和 Guided 总成功率；
- paired success-rate difference；
- failure→success 与 success→failure 数量；
- joint-success episode 的完成步数变化；
- 按 state 和 seed 的完整结果矩阵；
- bootstrap 置信区间；
- paired McNemar 检验。

参数选择必须在 validation/offline gate 和 screening 阶段完成。最终 seed 2001
评测只运行一次，不再根据 final 结果回头调整 α 或 guidance 参数。
