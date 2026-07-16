# Phase 5：LIBERO observation/action 对齐

## 结论

Gate 5 已通过。RLinf adapter 与 LeRobot 原生公共推理 API 在相同输入、相同显式 noise 下的
首个可执行动作最大绝对误差为 **0.0**；LIBERO-Spatial task 0 的 240-step 闭环 episode 正常
运行到 horizon 并生成视频。

## Observation 约定

- raw `agentview_image` 与 `robot0_eye_in_hand_image` 均旋转 180°，与 LIBERO dataset 方向一致。
- 保持 RGB/HWC，进入 SmolVLA adapter 后转 BCHW 和 `[0,1]` float。
- 8D state：`EEF xyz (3) + XYZW quaternion→axis-angle (3) + gripper qpos (2)`。
- RLinf 的 LIBERO wrapper 已执行上述 raw preprocessing；adapter 不重复旋转。
- language 使用 task suite 提供的 task description，LeRobot tokenizer 负责追加换行。

## Action 约定

- dataset、SmolVLA output 与 MuJoCo executable action 均为 7D delta action。
- checkpoint 当前没有 LIBERO-specific normalization stats，因此 Phase 5 明确采用 identity transform。
- adapter 最终将动作裁剪到 `[-1,1]`；gripper 二值化为可选项，当前关闭。
- `ActionTransform` 支持未来 SFT checkpoint 的 offset/scale，并有误差 `<1e-6` 的 round-trip test。

## 闭环证据

指标：`outputs/phase_5/closed_loop_metrics.json`

- suite/task/reset/seed：`libero_spatial / 0 / 0 / 0`
- steps：240
- 结束方式：horizon truncation
- action：`[240,7]`，全部有限，范围 `[-1,1]`
- gripper 范围：`[-0.05543, 0.01947]`，确认发生变化并跨过零点
- success：false（base checkpoint 未经 LIBERO SFT，本 Gate 不要求成功）
- 原生/adapter 首动作最大绝对误差：`0.0`
- wall time：约 24.27 秒
- 视频：`outputs/phase_5/smolvla_task0_episode0.mp4`

## 测试

项目测试 8/8 通过，覆盖注册、adapter shape、图像方向、8D state、quaternion 符号不变性和
action round trip。
