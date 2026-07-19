# 结果与解释

## 统一 50-state 结果

| 方法 | 关键参数 | Critic at inference | 成功率 | 配对 95% CI | McNemar p |
|---|---|:---:|---:|---:|---:|
| SFT | single sample | 否 | 39/50 (78%) | — | — |
| Q-selection | N=4 | 是 | 41/50 (82%) | [0,+10] pp | 0.5 |
| Q-guidance | 5 steps, lr .005, max Δ .02 | 是 | 40/50 (80%) | [-4,+8] pp | 1.0 |
| Q-VGM | selected step 500 | 否 | 41/50 (82%) | [-4,+12] pp | 0.625 |

所有 rollout 的 action 均 finite。

## 配对变化

- Q-selection N=4：fail→success states `[2,3]`，success→fail `[]`。
- Q-guidance：fail→success `[2,3]`，success→fail `[24]`。
- Q-VGM step 500：fail→success `[2,3,15]`，success→fail `[4]`。
- Q-VGM step 1000：38/50 (76%)，低于 base，表明 residual fine-tuning 存在过训练。

## Q-selection candidate count

| N | mean predicted ΔQ over candidate 0 | 成功率 |
|---:|---:|---:|
| 4 | 0.00139763 | 41/50 (82%) |
| 8 | 0.00215457 | 39/50 (78%) |
| 16 | 0.00271012 | 36/50 (72%) |

critic 预测值随搜索宽度单调提高，但环境成功率没有同步提高。更多候选会提高找到 critic 误差极值的概率，因此不能只按 predicted Q 选择 N，也不能把 N=16 的下降隐藏掉。

## 可以和不可以得出的结论

可以说：在同一 task、同一组 50 个 reset states 的独立 paired rollouts 上，Q-selection N=4 和 Q-VGM step 500 都得到 +4 pp 点估计；Q-guidance 保持了 base 表现并得到 +2 pp 点估计。完整 Q-VGM 已把 critic-improved action 蒸馏进策略，因此部署不需要 critic。

不可以说：这些结果已证明统计显著提升，或已证明跨任务泛化。50 个 paired trials 中 discordant pairs 太少，三个置信区间均包含零或触及零。当前结果是单任务工程验证，应在 LIBERO-Long 的 10 个任务上报告 per-task 和 suite-average 结果。

原始机器可读结果：

```text
/home/caoyuhao/QVGM/outputs/phase_17/final_paired_seed2001/paired_summary.json
/home/caoyuhao/QVGM/outputs/phase_18_qvgm_residual/checkpoint_000500_paired_summary.json
/home/caoyuhao/QVGM/outputs/phase_18_qvgm_residual/checkpoint_001000_paired_summary.json
/home/caoyuhao/QVGM/outputs/phase_19_q_selection/task7_n4_paired_summary.json
/home/caoyuhao/QVGM/outputs/phase_19_q_selection/task7_n8_paired_summary.json
/home/caoyuhao/QVGM/outputs/phase_19_q_selection/task7_n16_paired_summary.json
```
