# 基于 Q 值引导的自标注数据增强：SmolVLA 机器人基础策略的离线强化学习

## —— AMD Hackathon 参赛说明文档

> 平台：AMD `gfx1100`（Navi 31，96 CU，48 GiB）/ ROCm 7.2.4
> 框架：PyTorch 2.8.0+rocm6.4、LeRobot 0.4.1、LIBERO 仿真
> 模型：SmolVLA-450M 视觉语言动作基础策略
> 任务：LIBERO-Spatial task 7「pick up the black bowl on the stove and place it on the plate」

---

## 1. 动机与背景

### 1.1 数据，是 VLA 最昂贵的生产要素

视觉语言动作模型（VLA）近年来在机器人操作领域展现出强大的泛化能力，但它的能力几乎完全由**专家演示数据**决定。获取这些数据的方式——远程操作、人类示教、录像标注——都指向同一个事实：**每一秒专家数据都要由人来生产**。

这在真实世界中构成了两道难以逾越的墙：

1. **成本高昂**：一条干净、可用的专家轨迹，需要熟练操作员在真实物理环境中逐条执行。人力、时间与设备成本叠加，使得真实世界的数据规模被严格限制在"够演示、不够覆盖"的水平。
2. **覆盖不足**：专家数据只能覆盖被演示过的场景、位姿与任务状态。而部署环境的分布（尤其是真实世界的 sim-to-real 差异）总是超出演示覆盖——策略一旦遇到"没见过的状态"，只能靠泛化硬扛，缺乏自我修正的机制。

### 1.2 思路转变：让策略为自己的数据"写标签"

本项目的核心思路是一个范式的转换：

> **与其继续昂贵地采集专家数据，不如让基础策略自己在环境中探索，用环境反馈（reward / 成败信号）为这些 policy rollout 自动打标签，把自标注数据变成可学习的训练信号。**

具体而言，我们以少量专家演示（10–50 条）做 SFT 初始化得到基础策略，然后让基础策略闭环执行并采集 rollout——每一条轨迹的最终成败由环境判定，这就是"自标注"，不再需要任何人工标注。基于这批数据，我们训练一个 Q 值价值函数（critic），并用三种方式把 critic 的价值知识转化为策略能力的提升：

```text
1. Test-time Q selection（测试时 Q 选择）——让 critic 替策略"挑"采样
2. Test-time Q guidance（测试时 Q 引导）——让 critic 替策略"改"动作
3. QVGM residual policy（Q 引导的离线蒸馏）——把 critic 的知识"写进"策略权重
```

这样，专家数据只承担"初始化"的职责，能力提升完全来自策略自身 rollout 的自标注数据——从源头上绕开昂贵的人工数据采集。

---

## 2. 系统总览

在展开算法细节之前，先以工程视角给出系统的全貌：它由四个模块串联而成，每个模块都对应一套独立的脚本与产物。

### 2.1 四模块流水线

```text
① 基础策略（SFT）
   少量专家 demo → 原生 LeRobot SFT（冻结 VLM，训练 Action Expert）→ SmolVLA-450M Base
        │
        ▼
② 自标注数据（rollout 采集）
   Base 闭环执行 50 条 episode（50 个 reset state 各 1 条，seed 3000）
   环境判定成败 → 每步记录图像 / 8D state / 7D action / reward / chunk
        │
        ▼
③ Q critic（价值学习）
   冻结 VLM prefix → 512D 状态特征缓存
   MC return 回归 → H-step TD + Cal-QL 精调 → 5-head ensemble critic
        │
        ▼
④ 策略提升（三种使用方式）
   ├── Test-time Q selection（N=4 采样，取最高 Q）
   ├── Test-time Q guidance（受约束 Q-ascent）
   └── QVGM residual policy（离线蒸馏到 velocity residual，部署免 critic）
```

### 2.2 三种使用方式的定位

三种方式共享同一个 critic，但站在"工程部署"的角度看，它们的属性截然不同：

| 方法 | 是否更新策略权重 | 推理时是否依赖 critic | 推理额外开销 |
|---|---|---|---|
| Q selection | 否 | 是（评分用） | 采样 N 次策略 + 1 次 critic 前向 |
| Q guidance | 否 | 是（梯度用） | 每次规划多步 Q 梯度上升 |
| QVGM residual | **是（离线蒸馏）** | **否** | **与 Base 完全相同** |

其中 QVGM residual 在部署时把 critic 完全"扔掉"——价值知识被蒸馏进了策略权重，这一点对真实机器人部署（推理延迟、显存、依赖管理都敏感）尤为重要。

### 2.3 两个数据规模

- **50 条纯 Base rollout**（seed 3000）：约 8,265 条 transition，采集成功率约 80%。是 10D / 20D / 50D 三组对比实验的共用数据。
- **300 条扰动 rollout**（seed 3300，每 state 6 条、σ∈{0.01,0.03,0.05} 动作扰动）：60,505 条 transition，36/50 个 state 出现"成功与失败并存"的结果多样性。这是第 5 节最强结果的来源。

完整实验设置见 §4，结果见 §5。

---

## 3. 算法原理

这一节从数学上描述完整方法。遵循"先直觉、后公式"的顺序：每一小节先用一句话讲清"它想解决什么"，再给出形式化定义。

### 3.1 预备：flow-matching VLA 与速度场

**直觉。** SmolVLA 不直接回归动作，而是学习一个"速度场"：在噪声动作与干净动作之间插值的轨迹上，预测每个时刻的移动方向。

形式化地，设干净动作 chunk 为 `x_0 ∈ ℝ^{H×D}`，随机噪声为 `x_1`，则时间 `t` 上的中间状态是二者的线性插值：

```math
x_t=(1-t)x_0+t x_1,\quad t\in[0,1]
```

模型学习速度场 `v_θ(x_t,t)`，训练目标是预测两个端点之差：

```math
\mathcal L_{flow}=\mathbb E\left[\left\|v_\theta(x_t,t)-(x_1-x_0)\right\|^2\right]
```

推理时从 `x_1` 出发，按 `x_t←x_t+dt·v_θ(x_t,t)` 做 10 步 ODE 积分得到干净动作。**后续所有方法（critic、guidance、QVGM）都建立在这套速度场上**。

### 3.2 问题形式化：离线价值学习

**直觉。** 我们希望回答一个问题："在当前观测下，执行某个动作 chunk，任务最终成功的可能性有多大？" 回答者是一个价值函数（critic）。

状态表示由两部分组成：冻结 SmolVLA 视觉-语言 prefix 提取的 512 维特征 `z_s`（含图像、语言与 proprioception 信息），以及 8 维 proprioception `p_s`。critic 输入状态与候选动作 chunk `a∈ℝ^{5×7}`，输出期望回报：

```math
Q_\theta(z_s,p_s,a_{t:t+H-1})\approx\mathbb E\left[\sum_{k=0}^{T-t}\gamma^k r_{t+k}\;\middle|\;s_t,a_{t:t+H-1}\right]
```

为了抑制单个网络对未见动作的过度乐观，我们训练 **5 个独立 critic 组成的 ensemble**，决策时取悲观最小值：

```math
Q_{cons}(s,a)=\min_{i=1,\dots,5}Q_i(s,a)
```

训练数据 `D` 来自 §2.2 的自标注 rollout：每一条轨迹的最终成败由环境判定，据此计算 reward 与 return——**环境即标注器**。

### 3.3 Critic 训练：从排序到精修再到防高估

**直觉。** 直接学一个可靠的动作价值函数很难，我们把它拆成三步走：先用 Monte-Carlo 回报教会 critic"成功轨迹比失败轨迹值钱"；再用时序差分精修局部结构；最后用保守校准压低"数据之外动作"被高估的风险。

**阶段一：Monte-Carlo return 回归（5,000 steps）。** 让 critic 拟合整条轨迹的实际回报 `G_t`，建立整体价值排序：

```math
\mathcal L_{MC}=\mathbb E_{(s,a,G)\sim\mathcal D}\left[(Q_\theta(s,a)-G_t)^2\right]
```

**阶段二：H-step TD 学习（2,000 steps）。** 用冻结 Base policy 在下一状态产生的参考动作做 bootstrap，把"整条轨迹的回报"细化成"前 H 步的回报 + 未来价值的折扣估计"：

```math
y_t=r_{t:t+H-1}+\gamma^H(1-d_t)\min_i Q_{\bar\theta,i}(s_{t+H},a^{ref}_{t+H})
```

其中 `Q_{\bar θ}` 为 Polyak 慢速更新的目标网络（τ=0.005）。

**阶段三：Cal-QL 保守校准。** 离线 Q 学习有一个臭名昭著的问题：数据分布之外的动作会被系统性高估。Cal-QL 构造两类反事实候选——`[-1,1]` 均匀采样的随机动作、参考动作加噪的局部动作——压低它们相对数据动作的价值，同时以 MC return 作为校准下限防止整体压得过低：

```math
\mathcal L_{CQL}=\operatorname{LSE}_{a'\sim\text{candidate}}Q(s,a')-Q(s,a_{data})
```

最终目标为 `L = L_TD + λ·L_CalQL`（λ 由 cql_alpha 超参控制，见 §4.3）。

**验收 gate（预注册，不事后放宽）：**

```text
held-out TD loss < 0.01
Q(success) > Q(failure)
Q(dataset) > Q(random)
action gradient 有限且非零
```

### 3.4 方法一：Test-time Q selection

**直觉。** flow-matching 的推理本身带随机性（采样噪声），每次规划都天然产生不同的候选动作。与其随机挑一个，不如让 critic 帮我们挑最好的——**不改变任何权重，只改变选择**。

每次规划独立采样 N=4 个 action chunk，用 ensemble 均值评分，执行最高分 chunk 的前 5 个动作：

```math
a^\star=\arg\max_{j=1,\dots,N}\;\frac{1}{5}\sum_{i=1}^{5}Q_i(z_s,p_s,a^{(j)})
```

### 3.5 方法二：Test-time Q guidance

**直觉。** 如果"价值函数在参考动作附近是局部平滑且准确的"，那么沿它对动作的梯度走一小步，预测价值就会上升。但要防止三件事：动作出界、偏离参考太远、以及越改越差。

以基础策略 chunk `a_ref` 为起点，执行受约束的 Q 上升：

```math
a_{k+1}=\Pi_{[a_{ref}-\delta,a_{ref}+\delta]\cap[-1,1]}\left(a_k+\eta\,\mathrm{clipnorm}(\nabla_a Q_{cons})\right)
```

其中 `η` 为 step size、`δ` 为相对参考的最大偏移、`Π` 为投影算子。keep-best 机制在每步保留当前 Q 最高的候选（含未修改的 `a_ref`），保证预测 Q 不下降。超参数 `(steps, η, δ)` 由 12 组离线 grid 预选，并经过有限性 / 最大偏移 / 饱和 / keep-best 等 gate。

### 3.6 方法三：QVGM residual policy（Q 引导的离线蒸馏）

**直觉。** Q selection 与 Q guidance 都要求在推理时携带 critic——这在部署层面是负担。我们想做一件事：**把 critic 的修正知识"写进"策略权重，部署时不再需要 critic**。而由于策略是 flow-matching 模型，critic 的修正天然可以表达为对速度场的残差。

具体做法分两步。**第一步**，在离线数据上对每个 denoising 时刻 `t`：

1. 用冻结 Base policy 的速度场解出"基础干净动作"：
   ```math
   x_0^{base}=x_t-t\cdot v_{base}(x_t,t)
   ```
2. 在环境坐标下对 `x_0^{base}` 执行与 §3.5 相同的受约束 Q-ascent，得到"改进后的干净动作" `x_0^{\ast}`；
3. 二者的差换算回速度残差目标（除以 `t` 即为目标速度修正量）：
   ```math
   u_t=\frac{x_0^{base}-x_0^{\ast}}{t}
   ```

**第二步**，训练 residual velocity 网络 `v_θ`（从 Base 初始化，只更新 Action Expert），拟合该目标，并按时间门控加权：

```math
\mathcal L_{QVGM}=\mathbb E\left[\left\|(v_\theta(x_t,t)-v_{base}(x_t,t))-u_t\right\|^2\cdot g(t)\right],\quad g(t)=(1-t)^p
```

实现要点：目标 `u_t` 与改进动作均来自 detached 计算（冻结 critic 与教师策略的梯度不回流到 `v_θ`），保证训练稳定。**部署时只运行导出的 residual policy，推理成本与 Base 完全相同，critic 被完全蒸馏掉。**

作为消融，我们还实现了 conservative 变体（在 loss 中加入 advantage/不确定性置信门控与 Base-anchor 项，见 `qvgm_residual.py`），其效果与结论见 §5.3——它证明了"如何约束 loss"远不如"数据覆盖是否足够"重要。

---

## 4. 实验设置

### 4.1 评测协议（四路统一，保证严格可比）

```text
suite / task:          libero_spatial / task 7
local reset states:    0-49（50 个固定初始状态）
rollouts:              每个方法 50 条，与 Base 同 state 同 seed 配对
paired inference seed: 2001（与采集 seed 3000 互斥）
maximum episode length: 240 steps
action execution:      5 actions / replan（无插值、无 temporal ensemble）
attention backend:     PyTorch SDPA / SDPBackend.MATH
```

统计口径：成功率 + Wilson 95% CI、成功轨迹平均/中位步数、逐 state 的 `failure→success` / `success→failure` 配对转换、exact McNemar 双侧 p 值。

### 4.2 实验矩阵

| 实验 | 专家 demo 数 | rollout 数据 | 目的 |
|---|---|---|---|
| 10D | 10 条 | 50 条纯 Base（seed 3000） | 弱基线上的 Q 方法 |
| 20D | 20 条 | 50 条纯 Base | 中等基线 |
| 50D | 50 条 | 50 条纯 Base | 强基线 |
| 20D-300P | 20 条 | **300 条扰动 rollout**（每 state 6 条，σ∈{0.01,0.03,0.05}） | 扩大 critic 数据覆盖，四路完整评测 |
| 20D-50P | 20 条 | 50 条扰动 rollout（σ=0.03，取自 300P 子集） | 剥离"扰动"与"数量"的贡献，四路完整评测 |

### 4.3 超参数

```text
SFT:              steps 20000 / batch 64 / seed 1000 / BF16 / AdamW / peak LR 1e-4
                  warmup 1000 / cosine 30000 / min LR 2.5e-6 / chunk 50 / flow 10
MC critic:        5000 steps / batch 256 / LR 3e-4 / hidden 512 / ensemble 5
TD/Cal-QL:        2000 steps / batch 256 / LR 1e-4 / tau 0.005 / cql_alpha 0.05
QVGM residual:    1000 steps / batch 8 / LR 1e-5 / warmup 250 / guidance(5, 0.005, 0.02)
critic 划分:      states 0-39 训练 / states 40-49 held-out 验证
```

---

## 5. 实验结果

### 5.1 主结果：demonstration 数量 × Q 方法（50 条纯 Base rollout）

| SFT demo 数 | Base | Q selection | Q guidance | QVGM residual |
|---:|---:|---:|---:|---:|
| 10D | 17/50 (34%) | 19/50 (38%) | 20/50 (40%) | 21/50 (42%) |
| 20D | 21/50 (42%) | 20/50 (40%) | 27/50 (54%) | 18/50 (36%) |
| 50D | 43/50 (86%) | 42/50 (84%) | 41/50 (82%) | 43/50 (86%) |

50D 四路细节（critic 通过全部 gate，held-out TD loss 0.00865）：

| 方法 | 成功 | 成功率 | Wilson 95% CI | 成功平均步数 |
|---|---|---:|---:|---:|---:|
| Base | 43/50 | 86% | 73.81%–93.05% | 147.60 |
| Q selection, N=4 | 42/50 | 84% | 71.49%–91.66% | 140.88 |
| Q guidance | 41/50 | 82% | 69.20%–90.23% | 143.71 |
| QVGM residual | 43/50 | 86% | 73.81%–93.05% | 142.37 |

观察：

- **10D 弱基线上**：三种 Q 方法全部带来正向净变化（+2 / +3 / +4 个成功 state），QVGM 最高 42%。
- **20D 中基线上**：Q guidance 单 seed +12 pp（27/50），但 paired p≈0.146 不显著；QVGM residual 反而 -6 pp。
- **50D 强基线上**：Base 已 86%，Q 方法持平；QVGM 成功轨迹平均步数比 Base 少 5.23 步。
- 所有单 seed 差异的 Wilson 区间高度重叠，paired discordant 数很少；**2–4 个百分点的差异不能解释为确定的总体性能差异**。

### 5.2 关键转折：20D + 300 条扰动 rollout（本项目最强结果）

用 Base policy 在 50 个 state 上各采 6 条（σ∈{0.00/0.01/0.03/0.03/0.05/0.05}，gripper 不扰动），共 300 条 / 60,505 transitions。扰动使 36/50 个 state 出现"成功与失败并存"的结果多样性。效果：

```text
critic held-out TD loss: 0.00627 → 首次通过 < 0.01 gate ✓
Q(success)=0.421 > Q(failure)=0.234 ✓
Q(dataset)=0.288 > Q(random)=-0.361 ✓
action gradient 有限非零 ✓
```

**guidance grid 首次全部合格**：12/12 组配置通过 gate（此前 50-rollout critic 均为 0/12）。离线排名最高且用于在线评测的配置为 `steps=10, step_size=0.02, max_delta=0.05`（held-out Q 提升均值 0.0446、100% transitions 提升、饱和增量仅 0.31%）。

**四路统一闭环结果（同一 300P critic、同一 paired 协议）：**

| 方法 | 成功率 | Wilson 95% CI | 相对 Base 配对变化 | exact McNemar p |
|---|---:|---|---:|---:|
| 20D SFT Base | 21/50 (42%) | 29.38%–55.77% | — | — |
| Q selection, N=4 | 18/50 (36%) | 24.14%–49.86% | -3（破坏 31/33/41） | 0.25 |
| Q guidance（grid 最优） | **34/50 (68%)** | **54.19%–79.24%** | **+13** | **0.0146** |
| **QVGM residual** | **32/50 (64%)** | 50.14%–75.86% | **+11 / -0**（零退化） | **0.00098** |

配对转换明细：

```text
Q guidance:  failure→success [1,5,6,7,11,12,13,16,18,19,21,22,26,27,28,32,34,38,40]（19 个）
             success→failure [10,15,17,23,41,49]（6 个）
QVGM:        failure→success [1,11,13,19,27,28,29,34,35,38,40]
             success→failure []   ← 未破坏任何 Base 成功 state
Q selection: failure→success []；success→failure [31,33,41]
```

在线诊断：

```text
Q guidance:  预测 Q 提升均值 0.0226 / 平均动作偏移 0.0075
Q selection: 候选直方图 [439,509,558,520]（未坍缩）/ 预测 Q 提升 0.0024 / ensemble 分歧 0.0140
```

三个发现：

1. **critic 数据质量是决定性变量**：同一个 300P critic 让 grid 首次全通过、guidance 从诊断级（0/12 gate）变为显著提升——此前所有 Q 方法的瓶颈确实在 critic 数据的覆盖与结果多样性。
2. **Q guidance 与 QVGM 的收益不对称**：同一 critic 下，Q guidance 达到最高的 68%（+13，p=0.0146），QVGM residual 达到 64%（+11，且**零退化**）——后者部署时不依赖 critic，代价是略低于在线 guidance 的成功率。
3. **Q selection 即使有合格 critic 也无帮助**（36%，-3）：从 4 个候选 chunk 里按 Q 挑选，改善幅度（0.0024）远小于 guidance 的动作修正（0.0226），说明该 critic 对"chunk 间排序"的分辨力不足以转化为闭环增益——**改进必须作用在动作方向而不是采样选择上**。

### 5.3 50P：扰动但数量不足（50 条扰动 rollout 的四路对照）

50P critic（held-out TD loss 0.02525，**未通过** gate）的 guidance grid 为
0/12 eligible，按预注册协议使用保守预设 `steps=5, step_size=0.005, max_delta=0.02`
完成诊断性在线评测：

| 方法 | 成功率 | Wilson 95% CI | 相对 Base 配对变化 | exact McNemar p |
|---|---:|---|---:|---:|
| 20D SFT Base | 21/50 (42%) | 29.38%–55.77% | — | — |
| Q selection, N=4 | 18/50 (36%) | 24.14%–49.86% | -3（f2s [42]，s2f [8,23,33,41]） | 0.375 |
| Q guidance（保守预设） | **29/50 (58%)** | **44.23%–70.62%** | **+8**（f2s 10 个 / s2f 2 个） | **0.0386** |
| QVGM residual | 23/50 (46%) | 32.97%–59.60% | +2（p=0.69） | 0.69 |

在线诊断：Q selection 直方图 [448,453,567,577]（未坍缩）、预测 Q 提升 0.0022；
Q guidance 预测 Q 提升 0.0107、动作偏移 0.0013。

观察：

- **即便 critic 未过 gate，50P 扰动数据下的 Q guidance 也达到显著提升**
  （+8，p=0.039）——扰动本身就为"动作方向修正"提供了有效信号。
- **数据量仍是主排序因素**：300P 的 Q guidance 68% / QVGM 64% 全面高于
  50P 的 58% / 46%；Q selection 在两组数据下都无帮助（均为 36%）。
- 与 50 条纯 Base rollout 相比（critic 0/12 gate、guidance 诊断级
  54%、QVGM-1000 40%），50P 在同样数量下全面更优，说明"扰动引入的结果
  多样性"比"rollout 数量"更重要。

### 5.4 消融：扰动 vs 数量（20D）

| 方法 | rollout 数 | 成功率 | 相对 Base | 相对 300P QVGM |
|---|---:|---:|---:|---:|
| SFT Base | — | 42% | — | — |
| 简单 QVGM-500 | 50 | 36% | -6 pp | — |
| 简单 QVGM-1000 | 50 | 40% | -2 pp | — |
| Conservative QVGM-1000 | 50 | 28% | -14 pp | — |
| QVGM（50 条扰动） | 50 | 46% | +4 pp（p=0.69） | -18 pp |
| **QVGM（300 条扰动）** | **300** | **64%** | **+22 pp（p=0.001）** | — |

消融结论：扰动本身有帮助（46% > 42%），但**每 state 只有一条扰动轨迹仍不够**；大幅提升来自每 state 六条轨迹带来的 coverage 和 outcome diversity。Conservative QVGM（confidence gate + Base-anchor）和延长训练（500→1000 step）都只解决了次要问题，不能替代数据覆盖——这也是 offline critic extrapolation 问题的实证教训。

### 5.5 在线 Q 诊断

早期 50-rollout critic 的诊断（300P 数据可用前）：

```text
Q selection: candidate 直方图 [363,450,327,444]，未坍缩到固定候选
Q guidance:  离线验证集上预测 Q 提升 100%，但 50D 在线成功率 86%→82%
              ⇒ 离线 Q 提升 ≠ 在线闭环提升，必须闭环配对验证
```

300P critic 下的在线诊断已并入 §5.2（selection 直方图 [439,509,558,520]、
guidance 预测 Q 提升 0.0226）；50P 诊断见 §5.3。

### 5.6 AMD 平台工程修复：ROCm SIGSEGV 与 SDPA 决策

QVGM residual 首次正式训练在第一个 update 前发生原生 `SIGSEGV`（Python 层无异常，位于冻结 critic 的 FP32 Linear kernel，CK/Triton FA 均无法规避）。修复方案：

1. SmolVLA attention 显式固定为 PyTorch SDPA `SDPBackend.MATH`，不调用 CK/Triton fused kernel；
2. 冻结 critic 移入 CPU 生成 detached Q-guidance target，完成后再传回 GPU（不改变对 Action Expert 的梯度定义）。

修复后 batch=1 forward/backward 验证通过（loss 0.00149，峰值显存 2604 MiB），SDPA 与原 eager attention 最大误差 2.98e-7。这也直接促成了第 6 节的注意力基准实验，最终形成"**推理用 CK FA、训练用 SDPA MATH**"的平台决策。

---

## 6. FlashAttention forward / backward 基准实验（gfx1100）

在单张 `gfx1100` 上对三条融合注意力路径做系统对比：**FA-CK**（本机编译 flash_attn 2.8.4 CK wheel）、**FA-Triton**（flash-attention 源码树 AMD Triton 后端）、**torch SDPA**（PyTorch 2.8.0 ROCm）。形状 batch 8 × 16 heads × head_dim 64，FP16/BF16 × causal/非 causal × S=256…4096，5 次 warmup + 20 次计时取中位数，每后端预编译后独立计时。

### 6.1 结论：没有一种后端在所有阶段占优

| 用途 | 最优路径 | 实测结论 |
|---|---|---|
| 纯前向 / 推理 / rollout | **FA-CK** | fp16 causal 比 SDPA 快 2.58–5.25×（S=4096 时 57.7 vs 12.2 TFLOP/s） |
| 反向 | **torch SDPA** | CK 仅 SDPA 的 0.50–0.55×；Triton 0.31–0.58× |
| 完整训练步 | **torch SDPA** | CK 慢 24–61%；Triton 慢 36–167%（SDPA 在 S=4096 为 66.8 ms） |
| 峰值显存 | **FA-Triton** | S=4096：Triton 614 MiB < CK 742 MiB < SDPA 744 MiB |

fp16 causal 前向/反向/完整 step（TFLOP/s 与 ms）：

| S | CK fwd | Triton fwd | SDPA fwd | CK bwd | Triton bwd | SDPA bwd | CK step | Triton step | SDPA step |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 11.15 | 3.35 | 4.32 | 2.91 | 1.80 | 5.84 | 1.06 | 1.76 | 0.66 |
| 1024 | 45.94 | 12.54 | 8.75 | 6.92 | 6.50 | 12.80 | 6.56 | 8.02 | 5.30 |
| 4096 | 57.71 | 16.62 | 12.23 | 8.26 | 8.93 | 15.49 | 88.20 | 93.31 | 66.82 |

### 6.2 数值正确性验证

```text
全 sweep 最大绝对误差:  FP16 下 CK 1.95e-3 / Triton 9.77e-4
                       BF16 下两后端均 7.81e-3（符合低精度舍入量级）
独立验证（validate_attention_backend.py）:
  FP16/BF16 × causal/非 causal dense forward、dense backward、
  packed varlen（[73,128,191]）输出与 q/k/v 梯度有限性 → 全部通过
两次独立运行的 SDPA 基准漂移 ≤ 2.64%，预编译协议有效
```

### 6.3 平台工程产出

- **CK varlen 补丁**：原始 wheel 的 `flash_attn_varlen_func` Python/C++ 参数数不一致，已修复并验证；Triton varlen 无需补丁。
- **选型原则**：VLA 的 rollout / 纯推理优先 CK FlashAttention；任何带反向传播的训练继续使用 torch SDPA；Triton 后端的价值在于低峰值显存而非速度。**选择必须按 forward-only 与 training 分开，不能只看前向 TFLOP/s。**

复现：`scripts/benchmark_attention_fa_vs_sdpa.py`、`scripts/validate_attention_backend.py`、`scripts/plot_attention_bench.py`；报告与数据见 `reports/attention_*.gfx1100.*`。

---

## 7. 最终总结

1. **方法成立，且不止一种路径**：仅用 10–50 条专家 demo 做 SFT 初始化，配合基础策略自身 rollout 的**自标注数据**训练 Q critic，即可在不采集新专家数据的前提下改进 base policy。20D 基线上 300 条扰动 rollout 训练后：**Q guidance 达到 68%（+13，p=0.015），QVGM residual 达到 64%（+11，零退化，p=0.001，部署零 critic 开销）**，二者都显著超过 Base 的 42%。

2. **critic 数据覆盖是决定性变量**：完整消融链（50→300 rollout、500→1000 步、conservative loss）证明，critic 数据的同状态覆盖与结果多样性决定一切——50 条纯 Base rollout 的 critic 让 guidance grid 0/12 通过，300 条扰动 rollout 的 critic 让 grid 12/12 通过；而 50 条扰动 rollout（同样 0/12 gate）已足以让 guidance 达到 +8（p=0.039）。

3. **改进必须作用在动作方向**：同一数据下，Q guidance（动作级修正：300P +13、50P +8）与 QVGM（动作级蒸馏：300P +11、50P +2）都正向，而 Q selection（采样级选择：两组数据均 -3、36%）始终无帮助——"挑采样"无法放大 critic 的价值信息，在线与离线之间必须用 paired 闭环 + exact McNemar 判定。

4. **AMD 平台完整落地**：从 ROCm 环境、EGL 仿真、SIGSEGV 修复（SDPA MATH + CPU critic）、CK FA 编译到注意力基准，全部在单张 gfx1100 上完成；形成"推理用 CK FlashAttention（前向快 2.58–5.25×）、训练用 SDPA（完整 step 最快）"的明确平台选型。

5. **下一步**：多 inference seeds（2001–2005）复验 68% / 64% 的稳定性；在真实（真机/更高保真）环境中用同样的自标注流程验证；把同套方法迁移到更多 LIBERO 任务与其他 VLA 架构。

---

## 8. 目录结构

```text
/workspace/QVGM
├── README.md                        # 项目入口
├── AMD_ROCM_ENVIRONMENT.md          # AMD/ROCm 环境配置与验证
├── 环境配置清单.md                  # 完整依赖清单
├── AMD_HACKATHON_SUBMISSION.md      # 本文档（比赛提交说明）
├── SmolVLA_QVGM_RLinf_TASK_PLAN.md  # 工程任务规划
├── task7_3type_Q.md                 # 50D 实验记录（完整复现命令）
├── task7_3type_10D_Q.md             # 10D 实验记录
├── task7_3type_20D_Q.md             # 20D 实验记录（含 300P/消融）
│
├── src/smolvla_qvgm_rlinf/
│   ├── models/
│   │   ├── qvgm_critic.py           # 5-head ensemble critic
│   │   ├── critic_training.py       # MC / TD / Cal-QL 训练逻辑
│   │   ├── q_guidance.py            # 受约束 Q-ascent（test-time guidance）
│   │   ├── q_selection.py           # Q selection
│   │   ├── qvgm_residual.py         # QVGM residual velocity loss
│   │   ├── prefix_features.py       # 冻结 VLM prefix 特征
│   │   └── smolvla_rlinf_policy.py  # SmolVLA 适配
│   ├── data/                        # rollout 采集 / 特征缓存 / chunk transition
│   └── processors/                  # LIBERO obs / action transform
│
├── scripts/                         # 全部训练、采集、评测、benchmark 入口
│   ├── run_native_lerobot_task7_{sft,10d_sft,20d_sft}.sh
│   ├── run_task7_native20k_q3_pipeline.sh          # 50D 全流程
│   ├── run_task7_native10d20k_q3_full_pipeline.sh  # 10D 全流程
│   ├── run_task7_native20d20k_q3_full_pipeline.sh  # 20D 全流程
│   ├── run_task7_native20d_qvgm_rollouts300.sh     # 300 扰动 rollout 全流程
│   ├── run_task7_native20d_qvgm_rollouts50_perturbed.sh
│   ├── collect_libero_suite_critic_rollouts.py     # rollout 采集
│   ├── collect_task7_critic_diverse.py             # 扰动 rollout 采集
│   ├── cache_qvgm_features.py / cache_qvgm_policy_observations.py
│   ├── train_qvgm_critic_mc.py / train_qvgm_critic_td.py
│   ├── run_q_guidance_grid.py / train_qvgm_residual_velocity.py
│   ├── run_smolvla_libero_sweep.py                 # 四路统一闭环评测
│   ├── benchmark_attention_fa_vs_sdpa.py           # FA vs SDPA 基准
│   ├── validate_attention_backend.py / plot_attention_bench.py
│   └── verify_rocm_torch.py                        # ROCm 验证
│
├── configs/experiments/             # 全部实验 YAML（residual 训练等）
├── checkpoints/
│   ├── smolvla_base_libero_native/  # SmolVLA-450M base
│   ├── qvgm_critic/                 # MC + Cal-QL critic（10D/20D/50D/300P）
│   └── qvgm_policy/                 # QVGM residual policy（500/1000/conservative/300P）
├── data/
│   ├── collected_pickle/            # 自标注 rollout 数据集（50/300 条）
│   └── qvgm_buffers/                # 特征缓存 / policy observation 缓存
├── outputs/
│   ├── native_lerobot_smolvla_task7_*_20k/   # SFT 训练输出与 checkpoint
│   ├── task7_q3_native*/            # 四路评测结果
│   └── logs/                        # 全部流水线日志
├── reports/
│   ├── attention_bench_gfx1100.{html,json,svg}      # FA 基准数据/可视化
│   ├── attention_fa_vs_sdpa_gfx1100.md              # FA 基准报告
│   ├── attention_validation_{ck,triton}_gfx1100.json
│   ├── phase_*.md                   # 分阶段技术报告
│   └── native_lerobot_task7_reproduction.md         # 原生复现说明
├── patches/                         # LeRobot scheduler patch
└── tests/                           # pytest（53+ 项）
```

---

## 9. 复现方式（速览）

完整可恢复流水线（跳过已完成阶段，日志写入 `outputs/logs/`）：

```bash
./scripts/run_task7_native20k_q3_pipeline.sh            # 50D
./scripts/run_task7_native10d20k_q3_full_pipeline.sh    # 10D
./scripts/run_task7_native20d20k_q3_full_pipeline.sh    # 20D
./scripts/run_task7_native20d_qvgm_rollouts300.sh       # 20D + 300 扰动 rollout
```

公共运行环境：

```bash
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/workspace/LIBERO-sim${PYTHONPATH:+:$PYTHONPATH}
export LIBERO_CONFIG_PATH=/workspace/QVGM/configs/libero
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export SMOLVLA_ATTENTION_BACKEND=sdpa        # 训练统一 SDPA MATH
PY=/workspace/QVGM/.venv-rocm/bin/python
```

单个关键步骤示例（20D + 300P 路线）：

```bash
# 1) 采集 300 条扰动 rollout（每 state 6 条，σ∈{0.01,0.03,0.05}）
$PY scripts/collect_task7_critic_diverse.py \
  --model-path outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model \
  --output-dir data/collected_pickle/task7_native20d20k_rollouts300_perturbed_v1 \
  --states 0-49 --failure-states 0-49 --perturb-probability 0.5 \
  --action-steps 5 --max-steps 240 --seed 3300

# 2) 特征缓存
$PY scripts/cache_qvgm_features.py \
  --pickle-dir data/collected_pickle/task7_native20d20k_rollouts300_perturbed_v1 \
  --output-dir data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1 \
  --model-path <base> --horizon 5 --gamma 0.99 --feature-dim 512 --projection-seed 1000

# 3) MC critic → TD/Cal-QL critic（states 0-39 训练 / 40-49 验证）
$PY scripts/train_qvgm_critic_mc.py  --cache ... --steps 5000 --ensemble-size 5 ...
$PY scripts/train_qvgm_critic_td.py  --init-checkpoint ... --steps 2000 --calql --cql-alpha 0.05 ...

# 4) QVGM residual policy 训练（部署免 critic）
$PY scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/task7_native20d20k_q3_rollouts300_residual.yaml

# 5) 300P critic 的 guidance grid 选参（12/12 合格，取 steps=10, lr=0.02, delta=0.05）
$PY scripts/run_q_guidance_grid.py \
  --cache data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_native20d20k_q3_rollouts300_v1/feature_cache_manifest.json \
  --checkpoint-glob 'checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts300_calql_v1/checkpoint-final.pt' \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/guidance_grid \
  --steps 5,10 --step-sizes 0.005,0.01,0.02 --max-deltas 0.02,0.05 \
  --validation-states 40,41,42,43,44,45,46,47,48,49 --batch-size 512

# 6) 四路统一闭环评测（states 0-49, seed 2001, action/replan 5）
CRITIC=checkpoints/qvgm_critic/task7_native20d20k_q3_rollouts300_calql_v1/checkpoint-final.pt
BASE=outputs/native_lerobot_smolvla_task7_20d_20k/checkpoints/020000/pretrained_model
COMMON="--states 0-49 --seeds 2001 --task-id 7 --task-suite libero_spatial --max-steps 240 --action-steps 5"
$PY scripts/run_smolvla_libero_sweep.py $COMMON --model-path "$BASE" \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/base_seed2001_action5
$PY scripts/run_smolvla_libero_sweep.py $COMMON --model-path "$BASE" \
  --critic-checkpoint "$CRITIC" --critic-mode selection --selection-candidates 4 \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/q_selection_n4_seed2001
$PY scripts/run_smolvla_libero_sweep.py $COMMON --model-path "$BASE" \
  --critic-checkpoint "$CRITIC" --critic-mode guidance \
  --guidance-steps 10 --guidance-step-size 0.02 --guidance-max-delta 0.05 \
  --guidance-optimize-prefix-steps 5 --guidance-optimize-action-dims 7 \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/q_guidance_seed2001
$PY scripts/run_smolvla_libero_sweep.py $COMMON \
  --model-path checkpoints/qvgm_policy/task7_native20d20k_q3_rollouts300_residual_v1/checkpoint-final/pretrained_model \
  --output-dir outputs/task7_q3_native20d20k_rollouts300/qvgm_residual_1000_seed2001
```

FA 基准复现：

```bash
$PY scripts/benchmark_attention_fa_vs_sdpa.py --out reports/attention_bench_gfx1100.json
env PYTHONPATH=/workspace/flash-attention FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
  $PY scripts/benchmark_attention_fa_vs_sdpa.py \
  --merge-into reports/attention_bench_gfx1100.json --out reports/attention_bench_gfx1100.json
$PY scripts/validate_attention_backend.py --out reports/attention_validation_ck_gfx1100.json
$PY scripts/plot_attention_bench.py
```
