# LIBERO Spatial Task 7：SmolVLA + Q-VGM 实验报告

本目录汇总当前机器上 LIBERO Spatial task 7 的完整实验链路：demonstration SFT、固定策略 rollout、RLT/Cal-QL critic、test-time Q-selection、test-time Q-guidance，以及离线 Q-VGM residual velocity matching。

## 最终结果

统一协议为 task 7 的 reset states 0–49 各一次、flow seed 2001、每次重规划执行 5 个动作、最多 240 environment steps。

| 方法 | 推理时需要 critic | 成功数 | 成功率 | 相对 SFT |
|---|:---:|---:|---:|---:|
| SmolVLA SFT | 否 | 39/50 | 78% | — |
| Q-selection，N=4 | 是 | 41/50 | 82% | +4 pp |
| Q-guidance | 是 | 40/50 | 80% | +2 pp |
| Q-VGM，step 500 | 否 | 41/50 | 82% | +4 pp |

这些提升都是正向点估计，不是统计显著结论。Q-selection 的配对 bootstrap 95% CI 为 `[0,+10] pp`，Q-guidance 为 `[-4,+8] pp`，Q-VGM 为 `[-4,+12] pp`；对应 exact McNemar p-value 分别为 0.5、1.0、0.625。

## 文档导航

- [01_data_and_protocol.md](01_data_and_protocol.md)：训练数据、critic 数据、切分与测试协议。
- [02_methods.md](02_methods.md)：SmolVLA、critic、Q-selection、Q-guidance、Q-VGM 的实现。
- [03_results.md](03_results.md)：完整结果、配对变化与结论边界。
- [04_reproduction.md](04_reproduction.md)：环境、命令和复现顺序。
- [artifact_manifest.json](artifact_manifest.json)：机器可读的关键产物清单。

项目根目录为 `/home/caoyuhao/QVGM`。本报告冻结的是当前已有 task 7 实验事实；后续 LIBERO-Long 实验不覆盖这些产物。
