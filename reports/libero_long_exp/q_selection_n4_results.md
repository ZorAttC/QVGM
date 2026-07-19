# LIBERO-Long Q-selection N=4

正式评测使用 orientation-fixed v2 SmolVLA、共享 2048D RLT/Cal-QL critic、
`5 actions/replan`、seed 2001，并覆盖 `libero_10` 的 `10 tasks × 50 reset states`。
每次重规划独立采样 4 个 H=5 action chunks，以五头 critic ensemble mean 选择最高值候选。

## 全 500 条结果

| Task | 成功数 | 成功率 |
|---|---:|---:|
| 0 | 13/50 | 26% |
| 1 | 23/50 | 46% |
| 2 | 29/50 | 58% |
| 3 | 47/50 | 94% |
| 4 | 24/50 | 48% |
| 5 | 43/50 | 86% |
| 6 | 11/50 | 22% |
| 7 | 10/50 | 20% |
| 8 | 8/50 | 16% |
| 9 | 38/50 | 76% |
| **Suite** | **246/500** | **49.2%** |

Suite 成功率的 95% Wilson CI 为 **44.8%–53.6%**。500 个结果无损坏、无重复
`(task_id, reset_state_id, seed)`，且所有执行动作均为有限值。

平均离线/在线诊断量：

- selected Q 相对首个候选的平均增益：`+0.006708`；
- candidate Q 标准差：`0.004989`；
- selected ensemble disagreement：`0.010029`；
- 每 episode 平均墙钟时间：`30.52 s`。

## 与现有 SFT 50 条严格配对

此前 SFT baseline 使用每个 task 的 states 0–4，共 50 条。在完全相同的 task/state/seed
子集上：

| 方法 | 成功数 | 成功率 |
|---|---:|---:|
| SFT | 25/50 | 50% |
| Q-selection N=4 | 28/50 | 56% |

配对变化为 10 个 `failure→success`、7 个 `success→failure`，净增 3 条（+6pp）。
精确 McNemar 检验 `p=0.6291`：点估计为正，但没有统计显著性。

## Artifacts

```text
outputs/libero_long/orientation_fixed_v2_q_selection_n4_50states/
checkpoints/qvgm_critic/libero_long_orientation_fixed_v2_rlt2048_calql_a005_n005_v1/checkpoint-final.pt
data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_extractor.pt
```
