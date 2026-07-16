# Phase 11B：task 7 MC-return critic warm-start

## 结论

5-member action-sensitive Q-VGM critic 已完成实现和首轮训练。按 episode 留出的 reset state 6
（成功）与 state 7（失败）上，critic 能正确排序成功/失败，并对 action 保持有限、非零梯度。
该结果通过 Phase 11B supervised gate，但验证误差仍提示跨 reset state 泛化有限，下一步应进入
TD target 与 conservative regularization，不能直接把它当最终 guidance critic。

## 架构

每个 ensemble member 使用：

```text
state = [LayerNorm(z_state) || projected proprio]
h0 = MLP([state || flattened action chunk])
h1 = MLP([h0 || flattened action chunk])
q  = Linear([h1 || flattened action chunk])
```

- ensemble size：5
- action horizon：5
- per-step action dim：7
- hidden dim：512
- action 在三层重复注入
- padding action 在进入 critic 前由 mask 清零
- guidance value：ensemble minimum
- uncertainty：ensemble population standard deviation

## 数据切分

- train：reset states 0–5，904 transitions，包含 5 success / 1 failure episode
- validation：reset states 6–7，360 transitions，包含 1 success / 1 failure episode
- 无逐 transition 随机拆分，避免相邻视觉状态泄漏

## 训练结果

2000 steps、batch 256、AdamW、LR `3e-4`：

| metric | train | validation | all |
|---|---:|---:|---:|
| MSE | 0.00085 | 0.06262 | 0.01845 |
| conservative Q(success) | 0.5351 | 0.5032 | 0.5302 |
| conservative Q(failure) | -0.0242 | 0.2638 | 0.1198 |
| Q(dataset action) | 0.3866 | 0.3436 | 0.3743 |
| Q(reference action) | 0.3967 | 0.3568 | 0.3853 |
| Q(random action) | 0.1931 | 0.1715 | 0.1828 |
| ensemble disagreement | 0.01144 | 0.01507 | 0.01248 |

validation reference-action gradient norm 为 `0.0091535`，全部 finite。成功 Q 大于失败 Q，且
dataset/reference Q 大于随机 action Q，因此 critic 没有退化成完全 state-only 常数函数。

## 产物

- model：`src/smolvla_qvgm_rlinf/models/qvgm_critic.py`
- trainer：`scripts/train_qvgm_critic_mc.py`
- checkpoint：`checkpoints/qvgm_critic/task7_mc_v1/checkpoint-final.pt`
- metrics：`checkpoints/qvgm_critic/task7_mc_v1/metrics.json`

checkpoint 同时保存 cache 与 manifest SHA-256、episode split、optimizer state 和完整 model config。

## Gate 判断

已满足：

- `Q(success) > Q(failure)`；
- action gradient finite 且非零；
- random action 的 Q 显著低于 dataset/reference action；
- ensemble disagreement 有限。

尚未满足：

- TD validation stability（尚未训练 TD target）；
- CQL / Cal-QL conservative calibration；
- Q ascent 不推向 action boundary；
- 真实闭环 guidance 成功率不低于 base。

因此下一阶段是 Phase 11C，而不是直接修改 SmolVLA flow policy。
