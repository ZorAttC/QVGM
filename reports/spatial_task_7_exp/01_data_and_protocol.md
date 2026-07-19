# 数据与评测协议

## 1. SFT demonstration 数据

任务语言：`pick up the black bowl on the stove and place it on the plate`。

数据文件：

```text
/mnt/public/datasets/LIBERO/libero/datasets/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5
```

该文件包含 50 条专家 demonstrations、7,111 frames；轨迹长度最小 120、最大 197、平均 142.22。它只用于监督微调 SmolVLA，不是 critic rollout，也不是最终测试 episode。

SFT 配方：20,000 updates，batch size 64，BF16，AdamW，peak LR `1e-4`，1,000-step warmup，30,000-step cosine horizon，minimum LR `2.5e-6`，seed 1000。配置见：

```text
/home/caoyuhao/QVGM/configs/experiments/task0_sft_public_recipe_20k.yaml
```

目录和配置文件名沿用了早期 `task0` 命名，但其中的 HDF5 和 task text 均是 Spatial task 7；不能仅凭目录名判断任务。

最终 checkpoint：

```text
/home/caoyuhao/QVGM/checkpoints/smolvla_libero_task0/public_recipe_20k/checkpoint-final/pretrained_model
```

## 2. critic 固定 rollout 数据

固定 SFT 策略在环境中采集的数据位于：

```text
/home/caoyuhao/QVGM/data/collected_pickle/task7_qvgm_paper_h5_v1
```

统计如下：

- 189 episodes，31,903 transitions；
- 129 success，60 failure；
- reset states 0–49 全覆盖，每个 state 3 或 6 条；
- 采集策略为 pure SFT；`perturbation_probability=0`，实际 perturbation steps 为 0；
- H-step critic horizon 为 5，discount `gamma=0.99`。

缓存：

```text
/home/caoyuhao/QVGM/data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/feature_cache.pt
/home/caoyuhao/QVGM/data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/feature_cache_manifest.json
/home/caoyuhao/QVGM/data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/policy_observations.pt
/home/caoyuhao/QVGM/data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/policy_observations_manifest.json
```

critic split 以完整 episode 为单位，在每个 reset state 内留出约 1/3 episodes；train 21,416 transitions，validation 10,487 transitions。没有逐 transition 随机切分，因此相邻帧不会跨 train/validation 泄漏。

## 3. 最终闭环测试数据

最终测试不是静态 demonstration 文件，而是每种方法在 LIBERO simulator 中产生的新闭环 rollout：

- benchmark suite：`libero_spatial`；
- benchmark task id：7；
- reset states：0–49，每个 state 每种方法一次；
- flow seed：2001；
- action chunk execution：5 actions/replan；
- episode limit：240 environment steps；
- criterion：LIBERO binary task completion；
- paired design：不同方法使用相同 reset-state 编号和相同 flow seed。

### 数据重叠边界

critic rollout 和最终测试都覆盖 reset-state 编号 0–49，但它们不是相同 episodes。reset state 只固定物体/机器人初态；policy flow seed、动作序列和整个闭环轨迹决定具体 episode。critic validation 是固定离线 rollout 中的 episode split；最终测试则以 seed 2001 重新运行 simulator。因而这里属于“初态分布相同、episodes 不同”，而不是把 validation episode 原样拿来测试。

该设计用于验证“基于覆盖 50 个初态的固定离线数据，能否改善同一任务分布上的策略”。它不证明跨任务或跨初态分布泛化；这正是后续 LIBERO-Long 多任务实验要补充的部分。
