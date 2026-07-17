# Phase 13：task 7 action-diverse critic 数据采集

## 结论

新一轮 critic 数据采集完成并通过严格校验。数据从原来的 8 episodes / 1264 transitions 扩展为
156 episodes / 26760 transitions，覆盖训练 reset states 0–39；states 40–49 保留给后续 validation
和真实闭环 test，不进入本轮 critic 训练数据。

## 采集协议

- 固定策略：task 7 SmolVLA public-recipe 20k checkpoint
- 执行协议：1 action/replan
- 扰动对象：仅实际执行的第一个 action
- 扰动维度：末端 6D，gripper 不扰动
- 扰动概率：每 step 50%
- sigma：0、0.01、0.03、0.05
- 原 base 成功 state：每 state 3 episodes
- 原 base 失败 state：每 state 6 episodes
- 所有 flow noise seed 和 perturbation seed 显式记录
- 每个 episode 原子落盘且支持按 collection key 恢复

## 数据统计

- episodes：156
- transitions：26760
- successes / failures：102 / 54
- states：0–39，共 40
- 实际扰动 steps：10051
- 唯一 flow seeds：26760
- 磁盘占用：约 3.0GB

| sigma | episodes | success | failure | transitions |
|---:|---:|---:|---:|---:|
| 0.00 | 40 | 30 | 10 | 6501 |
| 0.01 | 40 | 29 | 11 | 6547 |
| 0.03 | 52 | 32 | 20 | 9060 |
| 0.05 | 24 | 11 | 13 | 4652 |

12 个 states 同时出现成功与失败结果：

`0, 3, 7, 9, 13, 17, 24, 26, 28, 31, 36, 39`

这些 outcome-flip states 提供了上一版数据缺少的局部动作反事实信号。

## 完整性验证

- 156/156 collection plan keys 齐全且唯一；
- 每条 episode observations 数为 actions 数加一；
- reward/terminated/truncated/info 全部 state-aligned；
- executed action 可由 `clip(base + perturbation)` 精确重建；
- gripper perturbation 恒为 0；
- 未标记 applied 的 perturbation 恒为 0；
- 每 step flow seed 唯一；
- 全项目测试：29 passed。

## 产物

- collector：`scripts/collect_task7_critic_diverse.py`
- deterministic plan：`src/smolvla_qvgm_rlinf/data/collection_plan.py`
- validator：`scripts/summarize_diverse_collection.py`
- pickle 数据：`data/collected_pickle/task7_critic_diverse_v1`
- metrics：`outputs/phase_13/task7_critic_diverse_v1_metrics.json`
- worker logs：`outputs/phase_13/task7_critic_diverse_v1_logs`

下一步应从该目录重新构建 H-step transitions 和 frozen SmolVLA feature cache，再按 MC → TD →
Cal-QL 顺序重训 critic。不能混用旧 8-episode cache 的 split 或 normalization manifest。
