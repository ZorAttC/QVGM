# Cal-QL guidance 如何用 Q 值提升 SmolVLA 策略

## 一句话概括

这里的 Cal-QL **不会更新 SmolVLA 权重**。它先训练一个 critic 来估计
“在当前观测下执行某个动作 chunk 后，任务最终成功的价值”，然后在每次
SmolVLA 产生动作后，沿 critic 对动作的梯度做少量上升，再把修改后的第一个
动作送进环境。

因此更准确的名字是 **test-time action guidance（测试时动作引导）**，而不是
传统意义上重新训练 policy 的强化学习。

## 系统中有哪些模块

### 1. 冻结的 SmolVLA policy

SmolVLA 根据当前图像、机器人 proprioception 和语言任务生成动作 chunk：

```text
当前观测 s
    │
    ▼
冻结 SmolVLA
    │
    ▼
参考动作 chunk a_ref，形状 [H=5, D=7]
```

其中每个动作包含 7 维：前 6 维是末端执行器运动，最后 1 维是 gripper。
当前闭环评测采用 `1 action/replan`，所以每次只执行 chunk 的第一个动作，随后
重新观察并规划。

### 2. Q-VGM critic

critic 接收：

- `z_state`：SmolVLA 冻结视觉语言前缀提取的 512 维状态特征；
- `proprio`：8 维机器人状态；
- `action_chunk`：候选的 `[5, 7]` 动作 chunk。

它输出候选动作的价值：

```math
Q_\theta(z_s, p_s, a_{t:t+H-1}).
```

我们使用 5 个独立 Q 网络组成 ensemble。引导时取最小值：

```math
Q_{cons}(s,a)=\min_{i=1,\ldots,5}Q_i(s,a).
```

这样只有当五个网络中最悲观的一个也认为动作较好时，动作才会获得较高的
引导分数。这可以降低单个 critic 对未见动作过度乐观的风险。

## critic 是怎样训练出来的

训练分三个阶段。

### 阶段一：Monte-Carlo return 回归

对每条采集轨迹，根据最终是否成功和奖励序列计算 Monte-Carlo return，先让
critic 学习：

```math
\mathcal L_{MC}=\mathbb E[(Q_\theta(s,a)-G_t)^2].
```

这个阶段主要建立成功轨迹高于失败轨迹的总体排序。

### 阶段二：H-step TD 学习

随后用冻结 SmolVLA 在下一状态产生的参考动作作为 bootstrap 动作：

```math
y_t=r_{t:t+H-1}+\gamma^H(1-d_t)
\min_i Q_{\bar\theta,i}(s_{t+H},a^{ref}_{t+H}).
```

在线 critic 拟合这个 target：

```math
\mathcal L_{TD}=\mathbb E[(Q_\theta(s_t,a_t)-y_t)^2].
```

目标网络参数通过 Polyak averaging 缓慢更新。本次配置的 `tau=0.005`。

### 阶段三：Cal-QL 保守校准

普通离线 Q 学习容易给数据分布之外的动作虚高分数。CQL/Cal-QL 会构造两类
候选动作：

- 在 `[-1,1]` 中均匀采样的随机动作；
- 在 SmolVLA 参考动作附近加入噪声的局部动作。

保守项大致为：

```math
\mathcal L_{CQL}=
\operatorname{LSE}_{a'\sim\text{candidate}} Q(s,a')-Q(s,a_{data}).
```

最小化它会压低候选 OOD 动作相对数据动作的价值。Cal-QL 进一步使用
Monte-Carlo return 作为校准 floor，防止普通 CQL 把合理动作整体压得过低。

本次最终目标为：

```math
\mathcal L=\mathcal L_{TD}+0.01\mathcal L_{CalQL}.
```

训练完成后，内部验证得到：

- `Q(success)=0.4418`；
- `Q(failure)=0.0735`；
- `Q(dataset)=0.2033`；
- `Q(random)=-0.0766`；
- validation TD loss 为 `0.00603`。

这说明 critic 能区分成功/失败，并且没有把随机动作普遍评为高价值。

## 运行时如何进行 Q guidance

在每一个环境 step：

1. SmolVLA 生成原始参考 chunk `a_ref`；
2. critic 计算悲观价值 `Q_cons(s, a_ref)`；
3. 将动作视为可微变量，计算动作梯度；
4. 沿 Q 增大的方向修改动作；
5. 把动作投影回合法范围和 reference 周围的信赖域；
6. 每轮都保留目前 Q 最高的候选，包括未修改的 base 动作；
7. 只执行最终 chunk 的第一个动作，然后重新观察和规划。

一次梯度更新可写成：

```math
g_k=\nabla_a Q_{cons}(s,a_k),
```

```math
a_{k+1}=\Pi_{[a_{ref}-\delta,a_{ref}+\delta]\cap[-1,1]}
(a_k+\eta\,\operatorname{clipnorm}(g_k)).
```

这里：

- `η` 是 guidance step size；
- `δ` 是相对 SmolVLA 原始动作允许的最大偏移；
- `Π` 表示投影，防止动作越界；
- keep-best 机制保证 critic 预测的最终 Q 不低于原始动作。

### 原始 Cal-QL guidance 配置

state 40 首次使用的配置是：

```yaml
guidance_steps: 20
guidance_step_size: 0.05
guidance_max_delta: 0.2
guidance_optimize_prefix_steps: 1
```

`guidance_optimize_prefix_steps: 1` 很重要：因为闭环只执行第一个动作，所以仅
优化 chunk 的第一步，避免 critic 通过修改不会被执行的未来动作“虚增 Q”。

原始版本仍会优化这个动作的全部 7 个维度，包括 gripper。后续安全版本增加：

```yaml
guidance_optimize_action_dims: 6
```

从而冻结 gripper，因为现有采集数据只扰动了前 6 个运动维度，并没有提供
gripper 的局部反事实覆盖。

## 为什么理论上它可能提升策略

假设 critic 在 SmolVLA 动作附近是准确且局部平滑的，那么：

```math
Q(s,a+\epsilon\nabla_aQ)
\approx Q(s,a)+\epsilon\|\nabla_aQ\|^2,
```

所以沿梯度方向走一小步，会提高预测长期回报。由于每个环境 step 都重新
观察、重新生成动作、重新引导，这相当于用 critic 对冻结 policy 做闭环局部
修正，而无需训练一份新的 actor。

## 为什么“Q 上升”不保证真实成功率上升

关键区别是：guidance 保证的是 **critic 预测值上升**，不是环境真实回报上升。

critic 的标量预测可以在验证集上很准，但它对动作的导数仍可能错误：

```math
Q_\theta(s,a)\approx Q^*(s,a)
```

并不自动推出：

```math
\nabla_a Q_\theta(s,a)\approx\nabla_a Q^*(s,a).
```

常见原因包括：

- episode-level return 回归主要约束 Q 的数值，没有直接监督局部动作方向；
- 同一状态附近缺少正负对称的动作扰动，无法可靠估计 directional effect；
- critic 会利用数据中的相关性，而相关性未必是动作改变成功率的因果方向；
- rollout 进入训练分布之外后，小误差会在闭环中逐步累积；
- 机器人操作接近接触、抓取和放置边界时，对很小的动作修改也可能敏感；
- ensemble minimum 和 Cal-QL 降低过度乐观，但不能证明梯度方向正确。

## 本次 state 40 的实际证据

state 40 没有进入 critic 数据或训练，属于外部测试 state。相同 reset state、
seed 0 和 SmolVLA 权重下：

| 方案 | 结果 | 环境步数 | 平均动作偏移 |
|---|---:|---:|---:|
| Base SmolVLA | 成功 | 172 | 0 |
| 原始 Cal-QL guidance | 失败 | 240 | 0.00595 |
| 安全 guidance：冻结 gripper、缩小信赖域 | 失败 | 240 | 0.00111 |

原始 guidance 的 critic 预测 Q 平均提升 `0.01559`，安全 guidance 平均提升
`0.00198`，但两者都没有取得真实成功。这说明当前 critic 已经能做合理的
**价值排序**，却还不能提供可靠的 **策略提升梯度**。

这些是确定性的 paired rollout，用来验证同一条 base 轨迹是否被 guidance
破坏。它们足以暴露这一失败模式，但不足以估计总体成功率差异；后者仍需在
多个 reset states 和多个 flow seeds 上做配对统计。

## 当前结论与下一步

Cal-QL guidance 的完整逻辑是：

```text
SmolVLA 提议动作
      ↓
Cal-QL critic 对候选动作评分
      ↓
对动作求 Q 梯度并做受约束上升
      ↓
执行第一步动作并重新规划
```

当前实现和训练结果证明这条链路能够让 **预测 Q** 稳定上升，但 state 40 的
闭环门控表明它尚未实现可靠的 **真实策略提升**。

下一轮最重要的不是单纯继续增加普通 episode，而是采集同一观测、同一 base
动作附近的成对正负扰动，并训练动作对之间的 ranking 或 advantage difference。
这样可以直接约束 critic 的局部动作方向。完成后应在 states 40--49 上使用
多个 flow seeds 做 base/guided paired rollouts，报告成功率差值和置信区间。

## 对应实现

- critic 网络：`src/smolvla_qvgm_rlinf/models/qvgm_critic.py`
- TD、CQL 和 Cal-QL：`src/smolvla_qvgm_rlinf/models/critic_training.py`
- Q ascent：`src/smolvla_qvgm_rlinf/models/q_guidance.py`
- critic 训练入口：`scripts/train_qvgm_critic_td.py`
- 闭环 guidance：`scripts/run_smolvla_libero_closed_loop.py`
