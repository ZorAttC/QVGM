# Phase 6：SmolVLA 单任务 SFT

## 当前结论

单任务原生训练链路、100-step smoke、1k overfit 和 5k SFT 均已完成，checkpoint 均可由
RLinf adapter 重新加载并执行闭环。训练 Gate 通过，但策略成功率 Gate **尚未通过**：目前测试的
reset state 0 成功率仍为 0，因此还不能进入正式 rollout buffer/critic 阶段。

后续按论文协议将 action execution steps 从 5 改为 1 后，本地 5k checkpoint 仍失败；但公开的
同任务 20k checkpoint 在相同 adapter 和 reset state 0 上于第 88 步成功。这确认了
observation/action/environment 接线正确，本地失败的主因是训练规模与配方不足。

## 数据

- suite/task：LIBERO-Spatial task 0，`pick up the black bowl on the stove and place it on the plate`
- 原始文件：`.../libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5`
- demonstrations：50
- frames：7111
- observation：dataset-oriented RGB agent/wrist images + 8D state
- target：50-step、7D action chunk；episode 尾部 padding 通过 `actions_id_pad` 排除 loss
- normalization：从本任务全部 demonstrations 计算 state/action mean/std，并随 checkpoint 保存

## 训练结果

| checkpoint | steps | batch | 初始 loss | 最后 100-step mean | 最终 loss | peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| smoke_100 | 100 | 2 | 0.4487 | 0.2134 | 0.1662 | 1.69 GiB |
| overfit_1k | 1000 | 2 | 0.4487 | 0.1425 | 0.1920 | 1.69 GiB |
| sft_5k | 5000 | 8 | 0.3589 | 0.0639 | 0.0540 | 2.81 GiB |

5k 训练用时 1165.8 秒，并保存了 1k、2k、3k、4k 与 final checkpoint。

## 闭环结果

100-step、1k-step 与 5k-step checkpoint 均在固定 reset state 0 上运行了完整 240 steps：

- action 全部有限，范围 `[-1,1]`；
- gripper 覆盖 `[-1,1]`；
- LeRobot 原生/adapter 首动作最大误差为 0；
- 环境正常 horizon truncation；
- success：false。

公开参考 `k1000dai/smolvla-libero-pick-up-the-black-bowl-20k`（revision
`5fac3c3b78a16edf1b0257a200828dafbb0101c3`）的对照结果：

- action execution steps：1；
- reset state / seed：0 / 0；
- 第 88 步 termination；
- success：true；
- LeRobot 原生/adapter 首动作误差：0。

5k 视频显示机械臂进入操作区域并执行接近 plate 的放置轨迹，但未形成有效的完整抓取/放置。
公开成功 checkpoint 的配方为 20k steps、batch 64、1000-step warmup 和 cosine decay；本地 5k
仅为 batch 8，累计样本曝光量相差约 32 倍。下一步应按参考配方重训，并在多个 reset states 上
测成功率；达到计划要求的 20%–80% 后才开启 Phase 7。

## 产物

- 训练入口：`scripts/train_smolvla_libero_task0.py`
- 数据集：`src/smolvla_qvgm_rlinf/data/libero_hdf5.py`
- 配置：`configs/experiments/task0_sft_smoke.yaml`、`task0_sft_1k.yaml`、`task0_sft_5k.yaml`
- checkpoints：`checkpoints/smolvla_libero_task0/`
- rollout/video：`outputs/phase_6/`
