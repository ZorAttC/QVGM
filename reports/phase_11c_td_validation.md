# Phase 11C：H-step TD stability 验证

## 结论

基于 Phase 11B MC-return warm-start，独立 target ensemble、FP32 Polyak update 和 H-step TD
训练已完成。`next-reference` 与 `next-dataset` 两种 bootstrap 都未发散；其中 reference 方案的
留出 episode TD loss 更低、后半程波动更小，因此选为 Phase 11D conservative calibration 基线。

## 固定设置

- train episodes：task 7 reset states 0–5，共 904 transitions
- validation episodes：reset states 6–7，共 360 transitions
- horizon：5
- gamma：0.99，cache 保存实际 `gamma^valid_steps`
- target update：Polyak `tau=0.005`
- steps：2000
- batch size：256
- learning rate：`1e-4`
- terminal transition：`bootstrap_mask=0`

TD target：

```text
y = chunk_reward + discount × bootstrap_mask × min_i Q_target_i(s_next, a_next)
```

## 对照结果

| metric | next reference | next dataset |
|---|---:|---:|
| final validation TD loss | **0.00416** | 0.00598 |
| late-stage TD loss mean | **0.00463** | 0.00577 |
| late-stage TD loss std | **0.000367** | 0.000464 |
| validation Q(success) | 0.4558 | **0.4889** |
| validation Q(failure) | 0.2094 | **0.2004** |
| Q(reference) | 0.2950 | 0.3110 |
| Q(random) | 0.1464 | **0.1218** |
| action gradient norm | 0.00652 | 0.00902 |

reference 方案的 validation TD loss 从 step 1 的 `0.0492` 降至 `0.00416`，step 1000–2000
区间没有上升趋势，Q 范围保持约 `[0.035,0.902]`。dataset 方案同样稳定，但 late-stage loss
波动和最终值更高。

## Gate 判断

TD stability gate 通过：

- validation TD loss 有界并显著下降；
- target 和 prediction 均未出现数值爆炸；
- ensemble disagreement 约 `0.015`；
- 成功 Q 继续高于失败 Q；
- reference/dataset Q 继续高于 random Q；
- action gradient finite 且非零。

这只说明对数据支持范围内的 Bellman 递推稳定。它尚未充分约束任意 OOD action，因此下一步
仍需 CQL，然后用 MC return 做 Cal-QL calibration。

## 产物

- TD primitives：`src/smolvla_qvgm_rlinf/models/critic_training.py`
- trainer：`scripts/train_qvgm_critic_td.py`
- reference checkpoint：`checkpoints/qvgm_critic/task7_td_ref_v1/checkpoint-final.pt`
- dataset checkpoint：`checkpoints/qvgm_critic/task7_td_dataset_v1/checkpoint-final.pt`
- reference metrics：`checkpoints/qvgm_critic/task7_td_ref_v1/metrics.json`
- dataset metrics：`checkpoints/qvgm_critic/task7_td_dataset_v1/metrics.json`

feature cache 同时新增 `next_action_chunk_executed` 和 `next_action_mask`，均按 episode 内
`t+H` 对齐，末尾不跨 episode。
