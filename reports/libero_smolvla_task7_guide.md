# LIBERO、LIBERO-Spatial 与 SmolVLA Task 7 实验说明

## 1. 当前结论

本项目使用 SmolVLA-450M 在 LIBERO-Spatial task 7 上进行单任务微调和闭环评测。Task 7 的语言指令为：

> pick up the black bowl on the stove and place it on the plate

在相同的闭环评测设置下，结果如下：

| 模型 | 训练设置 | 成功次数 | 成功率 |
|---|---|---:|---:|
| 原始 SmolVLA-450M base | 未进行 LIBERO task 7 SFT | 0/50 | 0% |
| 本地 SmolVLA-450M | task 7、20k steps、50 demonstrations | 37/50 | 74% |

本地微调模型的 95% Wilson 成功率置信区间约为 60.4%–84.1%。这说明模型已经通过本地 SFT 学会 task 7；74% 的成功率不是原始模型的零样本能力。

## 2. LIBERO 是什么

LIBERO 是用于机器人操作、模仿学习和终身学习研究的仿真基准。它建立在 MuJoCo 和 robosuite 之上，使用 Franka Panda 机械臂执行语言条件操作任务。

模型在每个控制时刻通常接收：

- 第三人称相机图像；
- 腕部相机图像；
- 机械臂末端执行器状态；
- 自然语言任务指令。

模型输出 7 维动作：

```text
Δx, Δy, Δz, Δrotation_x, Δrotation_y, Δrotation_z, gripper
```

仿真环境根据 BDDL 文件定义场景、物体、初始条件和目标关系。一个 rollout 在时间限制内满足目标关系即记为成功，否则记为失败。成功率是成功 rollout 数除以总 rollout 数。

## 3. LIBERO 的任务套件

标准 LIBERO 数据通常按以下套件组织：

| 套件 | 任务数 | 主要考察内容 |
|---|---:|---|
| LIBERO-Spatial | 10 | 同类物体在不同空间位置上的识别与操作 |
| LIBERO-Object | 10 | 不同物体类别的识别与操作 |
| LIBERO-Goal | 10 | 相似场景中不同语言目标的理解 |
| LIBERO-10 | 10 | 多步骤、较长时序任务 |
| LIBERO-90 | 90 | 大规模任务集合，常用于顺序学习和遗忘研究 |

论文中常见的完整 LIBERO 四套评测是：

```text
Spatial + Object + Goal + LIBERO-10 = 40 tasks
```

LIBERO-90 通常用于终身学习实验，不一定包含在上述 40-task 汇总指标中。

## 4. LIBERO-Spatial 是什么

LIBERO-Spatial 主要改变目标物体的空间位置，同时尽量保持物体类别和操作目标相似。模型需要结合图像和语言中的空间描述，找到正确物体并执行操作。

该套件的 10 个任务都围绕黑碗展开，但黑碗的初始空间关系不同，例如：

- 位于盘子和 ramekin 之间；
- 位于桌面中央；
- 位于 cookie box 上；
- 位于炉子上；
- 位于木柜上；
- 位于盘子旁边。

Task ID 是套件内部从 0 开始的编号。本项目中的 task 7 指“黑碗位于炉子上”，并不是整个 LIBERO 数据库的全局任务编号。

## 5. Task、demonstration、frame、reset state 和 rollout

这些概念容易混淆：

- **Task**：语言目标、场景配置和成功条件的组合。
- **Demonstration**：专家完成任务的一条完整轨迹，用于训练。
- **Frame**：demonstration 中的一个观测—动作时间步。
- **Reset state**：评测 episode 开始时的确定性仿真状态，不包含专家未来动作。
- **Rollout**：模型从一个 reset state 开始自主控制，直到成功或超时的一次闭环执行。

本项目 task 7 的原始训练文件包含：

```text
50 demonstrations
7111 frames
```

标准单任务评测采用：

```text
50 reset states × 每个 state 1 rollout
```

训练 demonstrations 和评测 reset states 都是 50 个，但二者不是同一类数据。

## 6. Reset ID 的两层编号

RLinf 的 LIBERO wrapper 使用全局 reset ID 编码所有任务，而实验报告通常使用 task 内部的 local reset state ID。

在每个 Spatial task 有 50 个初始状态时：

```text
task 0: global reset IDs 0–49
task 1: global reset IDs 50–99
...
task 7: global reset IDs 350–399
```

因此：

```text
task 7 / local state 0 = global reset ID 350
task 7 / local state 49 = global reset ID 399
```

早期评测配置中的 `specific_reset_id: 0` 曾覆盖 `task_id_filter: [7]`，造成请求 task 7 时仍进入 task 0 场景。当前闭环脚本已经修正该优先级，并在每次 reset 后核验真实 task ID、trial ID 和语言描述；不一致时直接报错。

## 7. SmolVLA 模型与训练设置

本项目使用 SmolVLA-450M：

| 部分 | 参数量 |
|---|---:|
| 总参数 | 450,046,220 |
| VLM 主干 | 约 350.2M |
| Action Expert 与投影层 | 约 99.9M |

训练时冻结 VLM 主干，主要更新约 100M 参数的 Action Expert 和相关投影层。

本地 task 7 SFT 配方：

```text
steps: 20,000
batch size: 64
dtype: BF16
optimizer: AdamW
peak LR: 1e-4
warmup: 1,000 steps
cosine decay: 30,000 steps
minimum LR: 2.5e-6
action chunk size: 50
flow steps: 10
seed: 1000
```

闭环评测采用每执行 1 个动作就重新获取观测并规划，即 `1 action/replan`。这与 SmolVLA 论文中高反馈频率的仿真评测设置一致。

## 8. 全量评测结果

统一设置：

```text
suite: LIBERO-Spatial
task: 7
rollouts: 50 fixed reset states
rollouts per state: 1
evaluation seed: 0
action execution: 1 action/replan
maximum episode length: 240 steps
```

### 8.1 原始 SmolVLA-450M

```text
successes: 0/50
success rate: 0%
```

结果目录：

```text
outputs/phase_6/smolvla_base_action1/task_7/
```

这是零样本测试。原始 base checkpoint 没有针对当前 LIBERO task 7 学到相应的视觉—动作映射，因此 0% 并不意外。

### 8.2 本地 20k SFT checkpoint

```text
successes: 37/50
success rate: 74%
mean successful episode length: 134.4 steps
median successful episode length: 127 steps
```

失败的 local reset states：

```text
0, 3, 7, 9, 13, 15, 17, 18, 24, 31, 36, 39, 41
```

结果目录：

```text
outputs/phase_6/local_public_recipe_20k_action1/task_7_fixed/
```

最快成功的是 state 25，在第 114 步完成。State 12、30、5、6、34 和 48 也能较快完成任务。

## 9. 如何理解 74%

74% 对当前单任务、50 demonstrations、20k-step 的实验而言是有效且可用于演示的结果，但低于 SmolVLA 论文中的完整 LIBERO-Spatial 水平。

论文报告的 LIBERO-Spatial 参考结果约为：

| 配置 | Spatial 成功率 |
|---|---:|
| SmolVLA 0.24B | 87% |
| SmolVLA 0.45B | 90% |
| SmolVLA 2.25B | 93% |
| 16 层 VLM 消融设置 | 88% |
| 0.75× Action Expert 消融设置 | 82% |

这些结果与本项目不能完全直接比较。论文采用多任务 LIBERO 数据、约 1693 episodes、100k simulation fine-tuning steps，并在完整任务套件上报告平均值；本项目是单任务原始 HDF5、50 demonstrations 和 20k steps。

因此合理表述是：

> 本地 SmolVLA-450M 经 20k-step 单任务微调后，在 LIBERO-Spatial stove task 的 50 个固定初始状态上获得 74% 成功率；原始 SmolVLA base 在相同设置下为 0%。该结果足以支撑单任务演示，但尚未达到论文完整训练配方的 LIBERO-Spatial 参考水平。

## 10. AMD 比赛演示建议

用于确定性现场 demo 时，可优先使用已验证成功且完成较快的 state 25。由于 SmolVLA 的 flow matching 推理包含采样随机性，正式打包前还应对候选 state 使用 5–10 个不同 inference seeds 重复测试。

用于报告模型能力时，应保留 50-state 的 74% 结果，不能只报告挑选后的成功 state。建议同时明确区分：

- 标准成功率：50 states，37/50；
- 演示配置：固定候选 state，并报告多 seed 稳定性。

## 11. 参考资料

- SmolVLA paper: <https://arxiv.org/abs/2506.01844>
- LIBERO project: <https://libero-project.github.io/>
- LeRobot: <https://github.com/huggingface/lerobot>

