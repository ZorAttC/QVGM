# Phase 4：SmolVLA RLinf 外部扩展

## 结论

Gate 4 的 driver 侧注册、真实 checkpoint 加载和 BF16 GPU 批量推理已通过。扩展通过
`RLINF_EXT_MODULE=smolvla_qvgm_rlinf.extension` 注册，不修改 RLinf 上游源码。

## 已实现接口

- `register_model("smolvla", ...)`，重复注册安全。
- checkpoint 配置兼容层，仅忽略六个已确认的非模型 Hub 元数据字段。
- RLinf observation 映射：`main_images`、`wrist_images`、`states`、`task_descriptions`。
- 动作 chunk 推理、反归一化、裁剪和可选 gripper 二值化。
- rollout CPU payload：`forward_inputs`、`prev_logprobs`、`prev_values`。

## GPU 验证

证据：`outputs/phase_4/adapter_metrics.json`。

- checkpoint：`checkpoints/smolvla_base`
- dtype：BF16
- 输入 batch：2
- 输出动作：`[2, 5, 7]`
- 动作范围：`[-1.0, 0.9293862581]`
- peak VRAM：`942.67 MiB`
- CPU payload、有限值及必需 key：通过

项目测试全部通过，`pip check` 无 broken requirements，Blackwell CUDA 12.8 验证通过。

## 明确限制

SmolVLA 是确定性 flow-matching policy，没有可计算的 rollout log probability，也没有 value
head。当前 `prev_logprobs` 和 `prev_values` 是为了兼容 RLinf rollout record 的零占位，**不代表
PPO/GRPO 支持**。正式训练路径将使用后续实现的 action-chunk critic 与 Q-VGM loss。

Ray remote worker 注册将在接入完整 RLinf runner 时再做端到端验证；当前没有据此宣称分布式
Gate 已完成。
