# Phase 10：RLinf 离线 RL 复用边界

## 结论

Phase 11 的 Q-VGM critic 应在项目侧实现，但复用 RLinf 的 replay、RLT observation contract、
target update 思路、FSDP worker 生命周期与 checkpoint plumbing。RLinf 现有 critic 是 twin-Q 或
单网络 MLP，均没有 Q-VGM 所需的 5-member ensemble 和 repeated action injection；强行塞入现有
`QHead` 会丢失核心架构约束。

| 本项目组件 | RLinf 可复用类/函数 | 是否直接复用 | 适配内容 |
|---|---|---:|---|
| episode replay | `TrajectoryReplayBuffer` | 是 | Phase 7 adapter 已完成 pickle → `Trajectory` |
| replay batch | replay dataset / collate plumbing | 后续复用 | Phase 11B 首先直接读固定 tensor cache，在线阶段接 worker sampler |
| compact observation contract | `algorithms.rlt.transition.RLT_OBS_KEYS` | 概念与字段复用 | 本项目 `z_state` 对应 `z_rl`，其余为 `proprio/ref_chunk` |
| RLT actor input | `RLTMLPPolicy._actor_state` | 概念复用 | `[ref_chunk,z,proprio]` 可用于后续轻量 actor |
| RLT critic input | `RLTMLPPolicy._critic_state` | 部分 | 保留 `[z,proprio]`，替换 `q_head` 为 action-repeat ensemble |
| critic TD target | `RLTACLossMixin.forward_critic` | 公式复用 | 使用缓存的 H-step reward/discount/done，并配置 next dataset/ref action |
| Q head | `MultiQHead` / `QHead` | 否 | 只有 twin-Q，action 仅在入口拼接一次，不满足 Q-VGM |
| IQL return regression | `IQLMLPPolicy`、`EmbodiedIQLFSDPPolicy` | 训练思想复用 | 先做独立 MC-return regression gate，不启用 actor/value 全套 IQL |
| target network | SAC/IQL worker `soft_update_target_model` | 实现方式复用 | 项目侧小模型用 FP32 Polyak；FSDP 接入时用 worker full-state 路径 |
| optimizer/scheduler | SAC/IQL worker setup | 后续复用 | 本地 gate 用 AdamW；分布式阶段接 RLinf optimizer config |
| checkpoint | IQL/SAC `save_checkpoint/load_checkpoint` | 后续复用 | 首版保存 model/target/optimizer/config/cache manifest hash |
| metric aggregation | `append_to_dict`、`all_reduce_dict` | 后续复用 | 单 GPU gate 先输出同名 JSON metrics |
| Ray/FSDP worker | `RLTACFSDPPolicy` / `EmbodiedSACFSDPPolicy` | Phase 11 后复用 | critic gate 通过前不增加分布式复杂度 |

## 关键依据

- `RLTMLPPolicy` 已清楚定义 actor 使用 reference chunk、critic 使用实际 action chunk；字段语义与
  本项目一致。
- `RLTACLossMixin.forward_critic` 已实现 discounted chunk reward、done mask、target min-Q 和
  actor BC anchor，可作为后续 RLinf worker 接入模板。
- SAC worker 对 BF16 target EMA 使用 FP32 shadow，避免小 `tau` 更新被 BF16 舍入；本项目
  compact critic 默认 FP32，也保留这一迁移注意事项。
- IQL worker 已覆盖 actor/critic/value 分离、optimizer、target、checkpoint，但其 critic 是单 MLP，
  不直接满足 ensemble disagreement 和 repeated action injection。

## Phase 11 接入顺序

1. 项目侧实现 FP32、5-member action-repeat ensemble；
2. synthetic `Q(A)=-||A-A*||²` 验证动作梯度；
3. 固定 Phase 9 cache 做 MC-return regression；
4. 再加入 target critic、TD、CQL/Cal-QL；
5. gate 通过后把 loss/model 包进 RLinf RLT/SAC worker 生命周期。
