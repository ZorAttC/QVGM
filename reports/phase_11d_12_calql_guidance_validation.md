# Phase 11D–12：CQL、Cal-QL 与真实闭环 guidance 验证

## 结论

Cal-QL 成功解决了普通 CQL 的过度下压，并通过离线 action-boundary 检查；但真实闭环 gate
明确失败。当前 critic guidance 会破坏已知成功的 reset state 1，因此不得扩展到 50 states，
也不得进入 Q-VGM policy distillation。

## Conservative calibration

从稳定的 `task7_td_ref_v1` 初始化：

| setting | validation TD loss | Q(random) | 结论 |
|---|---:|---:|---|
| no CQL | 0.00416 | 0.146 | TD 基线稳定 |
| CQL α=0.1 | 0.235 | -4.63 | 发散式过度保守，拒绝 |
| CQL α=0.01 | 0.01065 | -2.55 | 仍明显过度保守，拒绝 |
| Cal-QL α=0.01 | 0.00504 | -0.046 | 接受为 guidance 候选 |

Cal-QL 使用 state MC return 作为 conservative candidate Q 的校准下界。最终 validation：

- Q(success)：0.4873
- Q(failure)：0.1773
- Q(reference)：0.2852
- Q(random)：-0.0463
- action gradient norm：0.00314，finite

候选 checkpoint：

`checkpoints/qvgm_critic/task7_td_ref_calql_a001_v1/checkpoint-final.pt`

## 离线 Q ascent

20 steps、step size 0.05、max delta 0.2、gradient clipping 1.0：

- 360/360 transitions 的 keep-best Q 不低于 base；
- mean Q improvement：0.0844；
- mean absolute action delta：0.0349；
- action saturation：8.47% → 6.77%；
- ensemble disagreement：0.0193 → 0.0142；
- 全部 finite。

只优化 `1 action/replan` 中实际执行的第一个 action 时：

- mean Q improvement：0.0293；
- mean delta（按完整 chunk 平均）：0.00975；
- saturation：8.47% → 8.28%。

因此“不推向 action boundary”离线 gate 通过。

## 真实闭环反例

同一 task 7、seed 0、1 action/replan：

| reset state | base | guided H=5 | guided executed-prefix=1 |
|---:|---:|---:|---:|
| 0 | failure（既有基准） | failure | 未跑 |
| 1 | **success, 130 steps** | **failure, 240 steps** | **failure, 240 steps** |
| 7 | failure（既有基准） | failure | 未跑 |

state 1 使用当前脚本重新运行 base，仍在 130 steps 成功，排除了环境或代码漂移。只优化第一步时
平均动作 delta 已降至 0.0114，critic Q 仍平均提升 0.0438，但真实任务从成功变为失败。

真实闭环 gate 因此失败：

```text
critic Q increase != environment success increase
```

## 原因判断

当前数据只有 8 条行为策略 rollout。critic 能学习轨迹进度和成功标签，但几乎没有同一状态下
“不同动作导致不同结果”的反事实覆盖。CQL/Cal-QL 可以约束远离数据的随机动作，却不能保证
reference 附近的局部 action gradient 是因果正确的。Q ascent 正在利用这类局部误差。

另外，最初 H=5 guidance 同时优化了未实际执行的未来 4 步，存在 chunk-Q 与 1-action/replan
执行协议错配；修正为仅优化第一步后仍失败，说明它不是唯一原因。

## 下一步

在继续 guidance 前应增加 action-diverse 数据，而不是继续调大/调小 ascent：

1. 从成功和失败 states 采集 reference 邻域的受控小扰动 rollout；
2. 保存同状态、多候选 action 与真实后继结果；
3. 对 first-action sensitivity 单独训练/验证；
4. 使用 ensemble uncertainty 和 behavior-distance 双 gate，默认回退 base；
5. 先在已知成功 states 做 non-degradation gate，再尝试恢复失败 states。

产物：

- CQL/Cal-QL：`src/smolvla_qvgm_rlinf/models/critic_training.py`
- safe ascent：`src/smolvla_qvgm_rlinf/models/q_guidance.py`
- offline metrics：`outputs/phase_12/task7_calql_offline_guidance.json`
- action1 metrics：`outputs/phase_12/task7_calql_offline_guidance_action1.json`
- paired base：`outputs/phase_12/task7_paired_base_smoke/reset_1/closed_loop_metrics.json`
- guided：`outputs/phase_12/task7_calql_guided_smoke/`
- guided action1：`outputs/phase_12/task7_calql_guided_action1_smoke/`
