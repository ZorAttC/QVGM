# 方法

## SmolVLA SFT

基础策略由 SmolVLA base checkpoint 在 task 7 的 50 条专家 demonstrations 上监督微调 20,000 steps。策略以 agent-view RGB、wrist RGB、8D proprioception 和语言任务为条件，通过 flow-matching action expert 生成动作 chunk。它也是所有 critic-based 方法共享的 `π_0.5` 起点。

## RLT 与 Cal-QL critic

RLT encoder 将冻结 SmolVLA prefix 表征压缩成 learned 2048D state feature；held-out reconstruction cosine 为 0.955725。critic 额外投影 8D proprioception 到 256D，得到 2304D joint state。

critic 是五头 ensemble，第一隐藏层 1024、第二隐藏层 512，输入为前 `H=5 × 7` 的 executable action chunk，并在每层重复注入 action。训练链路为 Monte-Carlo warm-start、H-step TD、Cal-QL conservative calibration。最终设置：

```text
ensemble heads: 5
horizon: 5 × 7
TD next action: dataset
Polyak tau: 0.005
Cal-QL alpha: 0.05
local reference noise: 0.05
random candidates per state: 10
training steps: 2,000
batch size: 256
learning rate: 1e-4
```

最终 validation TD loss 为 0.009017；`Q(success)=0.6203`、`Q(failure)=0.2322`、`Q(dataset)=0.4515`、`Q(random)=0.07937`；action gradient norm 0.002509 且 finite。

checkpoint：

```text
/home/caoyuhao/QVGM/checkpoints/qvgm_critic/task7_qvgm_paper_h5_rlt2048_calql_a005_n005_v1/checkpoint-final.pt
```

## Test-time Q-selection

每次重规划从冻结 SFT 策略独立采样 N 个完整 action chunks，用五头 critic 的 ensemble mean 对各候选前 5×7 维动作评分，执行 argmax 候选原始动作。它没有 action gradient，也不更新策略，但推理时需要 RLT 和 critic。

论文未公开候选数，因此显式测试 `N∈{4,8,16}`。N=4 是当前完整 50-state 协议下的最佳点估计，也是本地默认值。N 增大时预测 Q 增益上升、真实成功率反而下降，显示 critic mis-ranking / optimizer's curse。

实现：

```text
/home/caoyuhao/QVGM/src/smolvla_qvgm_rlinf/models/q_selection.py
```

## Test-time Q-guidance

每次先从冻结 SFT 策略采样一个 chunk，再对前 5×7 executable actions 做 projected ensemble-mean Q ascent，并保留包含未修改 base action 在内的最高 Q 候选。策略权重不变，推理时需要 RLT 和 critic。

```text
ascent steps: 5
step size: 0.005
max |delta|: 0.02
max gradient norm: 1.0
action bounds: [-1,1]
```

实现：

```text
/home/caoyuhao/QVGM/src/smolvla_qvgm_rlinf/models/q_guidance.py
```

## Q-VGM residual velocity matching

Q-VGM 用冻结 critic 离线改进 SFT 的 clean-action target，再把改进量蒸馏到 action expert 的 flow velocity 中。对 SmolVLA 的

```text
x_t = t·noise + (1-t)·A
v_base = noise-A
```

训练在每个 denoising time 构造 `A_base=x_t-t·v_base`，在 LIBERO action coordinates 上执行与 Q-guidance 相同的安全 Q ascent，形成 `A_improved`，然后优化：

```text
h_eff = (A_base-A_improved)/t
L = mean_t (1-t)^p ||(v_theta-v_base)-stopgrad(h_eff)||², p=1
```

denoising state、SFT teacher、RLT、critic、Q-ascent 和 target 均 stop-gradient；只更新 action expert transformer、action input/output projections 与 time MLP，共 99,849,312 / 450,046,220 参数。

训练 batch size 8，BF16 policy / FP32 Q-gradient，AdamW peak LR `1e-5`，warmup 250，cosine horizon 5,000。step 500 达到 41/50，step 1000 降到 38/50，故按完整 50-state 结果选择 step 500。导出的策略推理时不加载 critic。

配置和实现：

```text
/home/caoyuhao/QVGM/configs/experiments/task7_qvgm_residual_velocity.yaml
/home/caoyuhao/QVGM/src/smolvla_qvgm_rlinf/models/qvgm_residual.py
/home/caoyuhao/QVGM/scripts/train_qvgm_residual_velocity.py
```
