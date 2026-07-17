# Phase 16：Task 7 全 50 states 搜索与 100-episode 配对评测

## 结论

本轮已按要求不再测试 `α=0.01`，而是完整测试：

- Cal-QL α：`0.03、0.05、0.07`；
- local OOD noise std：`0.03、0.05、0.10`；
- guidance steps：`5、10`；
- guidance step size：`0.01、0.02`；
- guidance max delta：`0.02、0.05`。

共训练 9 个 Cal-QL critic，并完成 72 个离线 guidance 组合。最终闭环配对结果为：

| 策略 | 成功数 | 成功率 |
|---|---:|---:|
| Base SmolVLA | 32/50 | 64% |
| Q-guided SmolVLA | 8/50 | 16% |
| Guided - Base | -24/50 | **-48 pp** |

这不是策略提升。Guidance 只把 2 个 Base 失败 state 变成成功，却把 26 个 Base
成功 state 变成失败。双侧 exact McNemar `p=3.0324e-6`，方向显著为负。基于
50 个配对 state、500,000 次有放回 bootstrap 的成功率差 95% percentile CI 为
`[-64 pp, -32 pp]`。

因此，当前结果否定的是“离线 ΔQ 上升即可作为闭环选择标准”，而不是证明更多
保守惩罚必然有效。不能把这组 guided 参数用于比赛 demo。

## 数据与评测协议

Critic 数据覆盖 task 7 全部 reset states 0--49：

| 指标 | 数值 |
|---|---:|
| Episodes | 189 |
| Transitions | 32,164 |
| 成功 / 失败 episodes | 127 / 62 |
| Train / validation transitions | 21,760 / 10,404 |
| Outcome-flip states | 16 |

评测使用 fresh seed `2001`。每个 state 在每种策略下各运行一次；每个 episode
开始前重新设置 Torch、CUDA 和 NumPy seed。Base 与 Guided 使用相同 state 和
seed，均为 1 action/replan、最多 240 steps，总计 50 Base + 50 Guided = 100
episodes。

本实验属于已覆盖 reset states 上的 in-support/transductive policy improvement
验证，不表述为未见 state 泛化。

## 参数搜索网格

### Critic 网格

固定参数：ensemble=5、hidden=512、batch=256、Cal-QL steps=2000、LR=1e-4、
tau=0.005、random candidates=10、calibration floor=MC return。

| ID | α | Local noise | Val TD loss | Q(success) | Q(failure) | Q(data) | Q(random) | TD gate |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| C1 | 0.03 | 0.03 | 0.009137 | 0.4204 | 0.0683 | 0.2742 | -0.2021 | Pass |
| C2 | 0.03 | 0.05 | 0.009107 | 0.4214 | 0.0694 | 0.2752 | -0.2129 | Pass |
| C3 | 0.03 | 0.10 | 0.008994 | 0.4231 | 0.0721 | 0.2773 | -0.2700 | Pass |
| C4 | 0.05 | 0.03 | 0.009645 | 0.4424 | 0.0804 | 0.2921 | -0.2572 | Pass |
| C5 | 0.05 | 0.05 | 0.009632 | 0.4445 | 0.0817 | 0.2939 | -0.2849 | Pass |
| C6 | 0.05 | 0.10 | 0.009562 | 0.4499 | 0.0888 | 0.2999 | -0.4270 | Pass |
| C7 | 0.07 | 0.03 | 0.010095 | 0.4608 | 0.0935 | 0.3083 | -0.3010 | **Fail** |
| C8 | 0.07 | 0.05 | 0.010060 | 0.4632 | 0.0949 | 0.3102 | -0.3542 | **Fail** |
| C9 | 0.07 | 0.10 | 0.010359 | 0.4592 | 0.0950 | 0.3080 | -0.6604 | **Fail** |

硬门槛为 validation TD loss ≤ 0.01，同时要求 Q(success)>Q(failure)、
Q(data)>Q(random)、action gradient 有限非零、validation Q 在 `[-2,2]`。
α=0.07 的三个 critic 只因 TD loss 略高于阈值而被排除；其余门槛通过。

### Guidance 网格

对 9 个 critic 全部计算以下笛卡尔积：

| 参数 | 候选值 | 数量 |
|---|---|---:|
| Ascent steps | 5、10 | 2 |
| Step size | 0.01、0.02 | 2 |
| Max delta | 0.02、0.05 | 2 |
| 每 critic 组合 | `2×2×2` | 8 |
| 全部组合 | `9×8` | **72** |

全部 72 组 `all_finite=true`，离线 mean ΔQ 范围为
`[0.002631, 0.016056]`。α=0.07/noise=0.10 虽有最高离线 ΔQ，但未通过 TD
stability gate。稳定 critic 中的最高配置为：

| α | Noise | Steps | Step size | Max delta | Mean ΔQ | Mean |Δaction| |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.10 | 10 | 0.02 | 0.05 | 0.011921 | 0.002031 |

闭环评测使用的 checkpoint 为
`checkpoints/qvgm_critic/task7_full50_calql_a005_n010_v1/checkpoint-final.pt`。
Guidance 只修改 action chunk 的第一步、前 6 个动作维度，并冻结 gripper。

## 配对结果

| 转移类型 | 数量 | States |
|---|---:|---|
| Base fail → Guided success | 2 | 24, 28 |
| Base success → Guided fail | 26 | 1, 4, 5, 6, 8, 10, 11, 14, 16, 20, 21, 22, 25, 27, 29, 30, 33, 34, 35, 38, 40, 42, 43, 44, 45, 46 |
| 两者均成功 | 6 | 12, 23, 32, 37, 47, 48 |
| 两者均失败 | 16 | 0, 2, 3, 7, 9, 13, 15, 17, 18, 19, 26, 31, 36, 39, 41, 49 |

在 6 个共同成功 state 上，`Guided steps - Base steps` 的均值为 `-0.17` 步，
几乎没有完成速度差异。成功率退化来自成功轨迹大量被破坏，而非超时阈值附近的
小幅波动。

## 完整 state 矩阵

| State | Base | Guided | Base steps | Guided steps |
|---:|:---:|:---:|---:|---:|
| 0 | ✗ | ✗ | 240 | 240 |
| 1 | ✓ | ✗ | 129 | 240 |
| 2 | ✗ | ✗ | 240 | 240 |
| 3 | ✗ | ✗ | 240 | 240 |
| 4 | ✓ | ✗ | 119 | 240 |
| 5 | ✓ | ✗ | 121 | 240 |
| 6 | ✓ | ✗ | 121 | 240 |
| 7 | ✗ | ✗ | 240 | 240 |
| 8 | ✓ | ✗ | 131 | 240 |
| 9 | ✗ | ✗ | 240 | 240 |
| 10 | ✓ | ✗ | 134 | 240 |
| 11 | ✓ | ✗ | 135 | 240 |
| 12 | ✓ | ✓ | 117 | 122 |
| 13 | ✗ | ✗ | 240 | 240 |
| 14 | ✓ | ✗ | 120 | 240 |
| 15 | ✗ | ✗ | 240 | 240 |
| 16 | ✓ | ✗ | 118 | 240 |
| 17 | ✗ | ✗ | 240 | 240 |
| 18 | ✗ | ✗ | 240 | 240 |
| 19 | ✗ | ✗ | 240 | 240 |
| 20 | ✓ | ✗ | 122 | 240 |
| 21 | ✓ | ✗ | 124 | 240 |
| 22 | ✓ | ✗ | 126 | 240 |
| 23 | ✓ | ✓ | 194 | 193 |
| 24 | ✗ | ✓ | 240 | 117 |
| 25 | ✓ | ✗ | 118 | 240 |
| 26 | ✗ | ✗ | 240 | 240 |
| 27 | ✓ | ✗ | 158 | 240 |
| 28 | ✗ | ✓ | 240 | 131 |
| 29 | ✓ | ✗ | 154 | 240 |
| 30 | ✓ | ✗ | 116 | 240 |
| 31 | ✗ | ✗ | 240 | 240 |
| 32 | ✓ | ✓ | 133 | 126 |
| 33 | ✓ | ✗ | 223 | 240 |
| 34 | ✓ | ✗ | 122 | 240 |
| 35 | ✓ | ✗ | 127 | 240 |
| 36 | ✗ | ✗ | 240 | 240 |
| 37 | ✓ | ✓ | 127 | 130 |
| 38 | ✓ | ✗ | 120 | 240 |
| 39 | ✗ | ✗ | 240 | 240 |
| 40 | ✓ | ✗ | 205 | 240 |
| 41 | ✗ | ✗ | 240 | 240 |
| 42 | ✓ | ✗ | 135 | 240 |
| 43 | ✓ | ✗ | 186 | 240 |
| 44 | ✓ | ✗ | 132 | 240 |
| 45 | ✓ | ✗ | 128 | 240 |
| 46 | ✓ | ✗ | 123 | 240 |
| 47 | ✓ | ✓ | 125 | 127 |
| 48 | ✓ | ✓ | 126 | 123 |
| 49 | ✗ | ✗ | 240 | 240 |

## 诊断与下一步

离线 validation 上，所选 critic 能区分成功/失败和 dataset/random，且 guidance
对 10,404 个 validation transitions 全部提高预测 Q；然而闭环成功率大幅下降。
这说明当前 critic 的局部 action gradient 并没有可靠刻画多步闭环控制中的真实
优势，微小但连续的动作偏移会把本来成功的 SmolVLA 轨迹推离其行为分布。

下一阶段不应继续单纯增大 α 或 ascent 强度。更合理的是增加一个“安全启用”机制：

1. 用 ensemble disagreement 和局部 support distance 对 guidance 做逐步门控；
2. 只在 Base 已知失败/低置信区域启用，而在高置信 Base 轨迹上保持原动作；
3. 使用独立 screening seed 选择门控阈值，再在新的 final seed 上做配对测试；
4. 保留 Base 64% 作为硬回归门槛。

## 复现资源

- 搜索配置：`configs/experiments/task7_qvgm_full50_search.yaml`
- 网格说明：`reports/task7_full50_parameter_search_grid.md`
- 离线网格输出：`outputs/phase_16/guidance_grid/`
- Base 结果：`outputs/phase_16/final_full50_base_seed2001/seed_2001/`
- Guided 结果：`outputs/phase_16/final_full50_calql_a005_n010_s10_lr002_d005/seed_2001/`
