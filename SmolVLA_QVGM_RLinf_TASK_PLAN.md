# SmolVLA + Q-VGM on RLinf：Codex 工程任务规划

> 文档性质：可直接交给 Codex 执行的工程任务清单  
> 配套研究草案：`SmolVLA_QVGM_RESEARCH_PLAN.md`  
> 目标机器：NVIDIA RTX PRO 6000（Blackwell）  
> 硬约束：PyTorch `>=2.8.0`，CUDA wheel `>=cu128`  
> 核心框架：RLinf + LeRobot SmolVLA + LIBERO/LIBERO-plus  
> 最终目标：使用 RLinf 承担环境、rollout、数据采集、replay buffer、日志和训练调度，仅自行实现 SmolVLA 适配器、Cal-QL action-chunk critic 与 Q-VGM-style policy update。

---

# 0. 本文与原研究草案的关系

原文件：

```text
SmolVLA_QVGM_RESEARCH_PLAN.md
```

继续作为：

- 研究动机；
- Q-VGM 数学定义；
- critic 设计；
- 消融实验；
- 论文级实验规范。

本文件作为新的**实际执行主文件**，覆盖原文件中需要自行实现的以下外围工程：

- LIBERO 环境 wrapper；
- 并行 rollout；
- episode recorder；
- replay buffer 基础设施；
- 视频保存；
- 训练日志；
- 分布式 worker；
- LIBERO-plus 接入。

这些部分优先复用 RLinf，不再从零实现。

---

# 1. 技术决策

## 1.1 最终架构

```text
LeRobot
├── SmolVLA model implementation
├── SmolVLA processor / normalization
├── SmolVLA checkpoint
└── demonstration SFT

RLinf
├── LIBERO / LIBERO-plus environments
├── Ray worker and rollout orchestration
├── CollectEpisode
├── TrajectoryReplayBuffer
├── evaluation and videos
├── logging / checkpoints
├── offline RL runner skeleton
└── FSDP + Hugging Face extension interface

本项目扩展包
├── SmolVLA RLinf adapter
├── LIBERO ↔ SmolVLA observation/action adapter
├── compact prefix/RLT-like feature extractor
├── action-sensitive Cal-QL ensemble critic
├── Q-gradient action improvement
└── Q-VGM local velocity alignment trainer
```

## 1.2 为什么使用 RLinf

RLinf 当前已提供：

- 标准 LIBERO；
- LIBERO-Pro；
- LIBERO-plus；
- flow-based VLA RL；
- SAC-Flow；
- RLPD；
- IQL；
- RLT；
- episode 数据采集；
- LeRobot 和 pickle 两种导出；
- `TrajectoryReplayBuffer`；
- 自定义 Hugging Face 模型注册；
- `RLINF_EXT_MODULE` 外部扩展机制。

因此本项目不再自行维护一整套 RL infrastructure。

## 1.3 本项目仍需自行实现

RLinf 当前不原生提供：

- SmolVLA 模型适配；
- SmolVLA flow velocity 接口；
- SmolVLA prefix feature；
- Q-VGM；
- 本项目要求的 action-sensitive Cal-QL critic。

这些才是 Codex 的核心实现任务。

## 1.4 第一版不使用 RLinf 的哪些能力

第一版不使用：

- PPO/GRPO；
- πRL；
- SAC-Flow actor；
- Megatron；
- 多节点训练；
- 真机 worker；
- 在线策略更新；
- Genesis。

它们只作为代码参考，不是第一版运行路径。

---

# 2. 硬件和软件硬约束

## 2.1 GPU

```text
GPU: NVIDIA RTX PRO 6000
Architecture: Blackwell
Expected compute capability: >= 10.0
```

Codex 必须实际读取：

```python
torch.cuda.get_device_name()
torch.cuda.get_device_capability()
```

不得仅根据机器名称假设。

## 2.2 PyTorch

最低版本：

```text
torch >= 2.8.0
torchvision >= 0.23.0
torchaudio >= 2.8.0
CUDA runtime in wheel >= 12.8
```

默认基线：

```bash
pip install \
  torch==2.8.0 \
  torchvision==0.23.0 \
  torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

禁止：

- 降级到 cu126/cu124；
- 使用 CPU-only torch；
- 为 FlashAttention/xFormers 降级 PyTorch；
- 混用不明来源 CUDA wheels。

## 2.3 Python

优先：

```text
Python 3.11.14
```

原因：

- RLinf 当前 UV 安装默认 Python 3.11.14；
- 避免 RLinf、Ray、LeRobot 与 Python 3.12 的额外兼容风险。

## 2.4 Attention backend

优先级：

```text
PyTorch SDPA
> 已验证兼容的 cu128 FlashAttention wheel
> CUDA 12.8+ 本地编译扩展
> eager attention
```

首版禁止将 FlashAttention 作为必需依赖。

---

# 3. 仓库布局

创建独立项目仓库，不直接把业务代码写进 RLinf：

```text
smolvla-qvgm-rlinf/
├── README.md
├── TASK_PLAN_RLINF.md
├── pyproject.toml
├── .gitignore
├── constraints/
│   ├── torch-cu128.txt
│   └── project.txt
├── configs/
│   ├── local.example.env
│   ├── rlinf/
│   │   ├── libero_smolvla_eval.yaml
│   │   ├── libero_smolvla_collect.yaml
│   │   ├── libero_qcritic_smoke.yaml
│   │   ├── libero_qvgm_smoke.yaml
│   │   └── libero_qvgm_single_task.yaml
│   └── experiments/
│       ├── task0_base.yaml
│       ├── task0_critic.yaml
│       └── task0_qvgm.yaml
├── scripts/
│   ├── bootstrap_rlinf.sh
│   ├── bootstrap_liberoplus.sh
│   ├── verify_blackwell_torch.py
│   ├── verify_rlinf_install.py
│   ├── download_smolvla.py
│   ├── inspect_smolvla.py
│   ├── inspect_libero_dataset.py
│   ├── run_adapter_smoke.py
│   ├── build_qvgm_buffer.py
│   ├── train_qcritic.py
│   ├── train_qvgm.py
│   └── compare_checkpoints.py
├── src/smolvla_qvgm_rlinf/
│   ├── __init__.py
│   ├── extension.py
│   ├── registration.py
│   ├── models/
│   │   ├── smolvla_rlinf_policy.py
│   │   ├── smolvla_flow_api.py
│   │   └── prefix_features.py
│   ├── processors/
│   │   ├── libero_obs.py
│   │   ├── action_transform.py
│   │   └── normalization.py
│   ├── data/
│   │   ├── collected_episode_adapter.py
│   │   ├── trajectory_adapter.py
│   │   ├── chunk_transition.py
│   │   └── feature_cache.py
│   ├── critic/
│   │   ├── ensemble.py
│   │   ├── calql.py
│   │   ├── target_update.py
│   │   └── diagnostics.py
│   ├── qvgm/
│   │   ├── clean_action.py
│   │   ├── q_ascent.py
│   │   ├── velocity_target.py
│   │   ├── loss.py
│   │   └── trainer.py
│   └── utils/
│       ├── device.py
│       ├── seed.py
│       └── reports.py
├── tests/
│   ├── test_extension_registration.py
│   ├── test_smolvla_shapes.py
│   ├── test_libero_processor.py
│   ├── test_action_roundtrip.py
│   ├── test_flow_time_convention.py
│   ├── test_chunk_transition.py
│   ├── test_critic_gradient.py
│   ├── test_keep_best.py
│   ├── test_qvgm_grad_scope.py
│   └── test_qvgm_one_step.py
├── third_party/
│   ├── RLinf/
│   ├── RLinf-lplus/
│   └── REVISIONS.md
├── checkpoints/
├── data/
│   ├── collected_pickle/
│   ├── collected_lerobot/
│   ├── replay_buffers/
│   ├── feature_cache/
│   └── qvgm_buffers/
├── outputs/
└── reports/
```

---

# 4. 上游代码管理

## 4.1 RLinf

RLinf 当前功能更新较快，本项目需使用实际固定 commit，而不是依赖浮动 `main`。

执行：

```bash
git clone https://github.com/RLinf/RLinf.git third_party/RLinf
git -C third_party/RLinf rev-parse HEAD
```

把 commit 写入：

```text
third_party/REVISIONS.md
```

## 4.2 LIBERO-plus 环境

LIBERO 与 LIBERO-plus 的 Python package 可能冲突。使用第二个 RLinf worktree 和独立 venv：

```bash
git -C third_party/RLinf worktree add \
  ../RLinf-lplus \
  "$(git -C third_party/RLinf rev-parse HEAD)"
```

环境：

```text
third_party/RLinf/.venv-libero
third_party/RLinf-lplus/.venv-lplus
```

## 4.3 不修改 RLinf 的原则

优先使用：

```text
RLINF_EXT_MODULE=smolvla_qvgm_rlinf.extension
```

通过外部扩展注册：

- model；
- processor；
- algorithm hook；
- config resolver。

除非 RLinf API 确实缺失，否则不得直接修改 RLinf。

若必须 patch：

1. patch 必须单独 commit；
2. 写入 `reports/upstream_patch.md`；
3. 提供最小 diff；
4. 优先设计成可向 RLinf 提交 PR 的通用改动。

---

# 5. Phase 0：机器和安装脚本审计

## 5.1 任务

Codex 首先只做静态审计，不安装大型依赖：

- 读取 `requirements/install.sh --help`；
- 查找 `--torch` 的具体处理逻辑；
- 查找 PyTorch wheel index；
- 查找 `maniskill_libero`、`libero`、`liberoplus` bundle；
- 查找这些 bundle 是否固定旧 torch；
- 查找 LeRobot/Transformers 版本冲突；
- 查找自定义 venv 路径支持；
- 查找 CUDA 扩展。

## 5.2 输出

```text
reports/phase_0_install_audit.md
```

至少包括：

```text
RLinf commit
available install model targets
available env targets
default Python
torch installation command
CUDA wheel source
packages that can downgrade torch
LIBERO package source
LIBERO-plus package source
recommended command
fallback command
```

## 5.3 Gate 0

只有确认最终环境能够保留：

```text
torch >= 2.8.0
torch.version.cuda >= 12.8
```

才能进入安装。

---

# 6. Phase 1：建立标准 LIBERO 环境

## 6.1 推荐安装命令框架

以 RLinf 官方 UV 安装为基础。确切 `--model` 由 Phase 0 审计决定。

默认候选：

```bash
cd third_party/RLinf

bash requirements/install.sh embodied \
  --model openvla-oft \
  --env maniskill_libero \
  --python 3.11.14 \
  --torch 2.8.0 \
  --venv .venv-libero
```

安装后：

```bash
source .venv-libero/bin/activate
```

如果 install script 未安装 cu128 wheel，立刻重新安装官方 cu128 组合：

```bash
pip install --force-reinstall \
  torch==2.8.0 \
  torchvision==0.23.0 \
  torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128
```

随后安装本项目和 SmolVLA 依赖：

```bash
pip install -e /path/to/smolvla-qvgm-rlinf
pip install -e "/path/to/lerobot[smolvla]"
```

LeRobot 的确切来源由 Codex记录：

- RLinf bundle 自带；
- 独立 clone；
- PyPI/install dependency。

不得同时存在两个不同 commit 的 LeRobot 源码路径。

## 6.2 constraints

创建：

```text
constraints/torch-cu128.txt
```

内容：

```text
torch==2.8.0
torchvision==0.23.0
torchaudio==2.8.0
```

所有后续 pip 安装使用：

```bash
pip install -c constraints/torch-cu128.txt ...
```

## 6.3 Blackwell 验收

实现：

```text
scripts/verify_blackwell_torch.py
```

必须验证：

```python
assert torch.cuda.is_available()
assert torch.__version__ >= 2.8.0
assert torch.version.cuda >= 12.8
assert torch.cuda.get_device_capability() >= (10, 0)
```

运行实际 kernel：

- FP32 matmul；
- FP16 matmul；
- BF16 matmul；
- SDPA forward；
- SDPA backward；
- autocast backward；
- optimizer step；
- checkpoint save/load。

## 6.4 RLinf 验收

```bash
python -c "import rlinf; print(rlinf.__file__)"
ray --version
python -c "import libero; print(libero.__file__)"
```

## 6.5 MuJoCo/EGL 验收

必须使用：

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

完成：

- offscreen render；
- 读取 RGB；
- 保存 PNG；
- 向量环境 reset；
- 5 次 step。

OSMesa 只允许作为故障诊断，不能作为最终默认配置。

## 6.6 Gate 1

以下全部 PASS：

```text
Blackwell torch kernel
SDPA backward
RLinf import
Ray import
LIBERO import
MuJoCo EGL render
```

---

# 7. Phase 2：RLinf 原生 LIBERO 基线

这一阶段不接 SmolVLA。

## 7.1 目的

确认：

```text
RLinf
→ LIBERO env
→ existing supported model
→ rollout
→ reward
→ video
→ success metric
```

全部正常。

## 7.2 运行方式

选择 RLinf 当前仓库中最轻量、权重可得的 LIBERO evaluation config。

优先：

```text
OpenVLA-OFT evaluation only
```

不要执行正式 RL。

## 7.3 验收

至少运行：

- 1 个 task；
- 2 个 episodes；
- 1 个 env；
- 固定 seed。

输出：

```text
outputs/phase_2/native_rlinf_episode_0.mp4
outputs/phase_2/native_rlinf_episode_1.mp4
reports/phase_2_native_rlinf.md
```

报告：

- observation keys；
- image shape；
- state shape；
- action shape；
- reward；
- success；
- episode horizon；
- GPU VRAM；
- rollout FPS。

## 7.4 Gate 2

若 RLinf 原生基线不能正常运行，不得开始 SmolVLA adapter。

---

# 8. Phase 3：下载并审计 SmolVLA

## 8.1 下载

使用：

```text
lerobot/smolvla_base
```

实现：

```text
scripts/download_smolvla.py
```

必须：

- 使用 `snapshot_download`；
- 固定 HF revision；
- 支持续传；
- 保存 revision；
- 输出文件清单；
- 不提交权重。

## 8.2 代码审计

Codex 必须定位 SmolVLA 中：

- policy class；
- processor；
- normalization；
- image keys；
- state projection；
- action dimension；
- action chunk size；
- flow time convention；
- noise sampling；
- Euler solver；
- velocity prediction method；
- trainable action expert modules；
- freeze flags；
- `forward` 的 loss reduction。

输出：

```text
reports/phase_3_smolvla_code_map.md
```

包含精确：

```text
file path
class name
method name
input shape
output shape
```

## 8.3 独立 forward smoke test

不进入 RLinf，先在 LeRobot 原生代码中验证：

- checkpoint load；
- processor；
- 2 views；
- 8D state；
- language；
- action chunk；
- BF16；
- forward；
- backward；
- peak VRAM。

## 8.4 Gate 3

确认能够独立完成：

```text
observation → SmolVLA action chunk
```

---

# 9. Phase 4：RLinf 外部扩展注册

## 9.1 注册方式

实现：

```text
src/smolvla_qvgm_rlinf/extension.py
```

示例结构：

```python
def register() -> None:
    register_smolvla_model()
    register_optional_components()
```

启动前：

```bash
export RLINF_EXT_MODULE=smolvla_qvgm_rlinf.extension
```

RLinf 的 Ray workers 是独立进程，因此不能只在 driver 脚本中注册。

## 9.2 Model builder

使用 RLinf：

```python
register_model(
    "smolvla",
    build_smolvla,
    category="embodied",
)
```

builder 负责：

- 读取 checkpoint；
- 加载 LeRobot policy；
- 加载 processor；
- 设置 dtype；
- 设置 device；
- 设置 freeze flags；
- 返回 RLinf policy wrapper。

## 9.3 Policy 接口

实现：

```python
class SmolVLARLinfPolicy(BasePolicy):
    def predict_action_batch(...)
    def default_forward(...)
```

第一阶段的 `default_forward` 可以只支持：

```text
forward_type = "qvgm"
forward_type = "feature"
```

无需伪造 PPO logprob。

## 9.4 `predict_action_batch`

输入应支持 RLinf 当前 embodied observation：

```text
main_images
wrist_images
states
task_descriptions
```

输出：

```text
actions: [B, H, 7]
result:
  forward_inputs:
    raw_observation or processor-ready fields
    sampled_noise
    optional flow chain
    action_chunk
    executable_action
```

第一版 evaluation 不需要缓存完整 flow chain，但必须保留扩展接口。

## 9.5 Action post-processing

RLinf 文档建议新模型自行返回最终可执行动作。

因此 adapter 内必须完成：

- SmolVLA normalized action → LIBERO action；
- action clipping；
- chunk prefix selection；
- gripper convention；
- dtype/device conversion。

不得修改 RLinf `prepare_actions()` 以增加 SmolVLA 特例，除非无其他方案。

## 9.6 注册 smoke test

测试：

```bash
RLINF_EXT_MODULE=smolvla_qvgm_rlinf.extension \
python -c "
from omegaconf import OmegaConf
from rlinf.models import get_model
cfg = OmegaConf.create({...})
model = get_model(cfg)
print(type(model))
"
```

必须在：

- driver；
- Ray remote worker；

两边成功。

---

# 10. Phase 5：LIBERO observation/action 对齐

这是整个项目最容易产生“能运行但结果错误”的部分。

## 10.1 Observation

必须对齐：

- agentview；
- wrist camera；
- 图像 RGB/BGR；
- 是否需要旋转 180°；
- resize/crop；
- state 8D 构造；
- quaternion → axis-angle；
- language；
- batch dimension；
- time dimension。

LeRobot 的 LIBERO processor 已明确处理：

- raw LIBERO 图像与数据集图像方向差异；
- nested robot state；
- 8D state。

优先复用 LeRobot processor，不要重复手写一份不同逻辑。

## 10.2 Action

必须记录：

```text
dataset action convention
SmolVLA output convention
RLinf LIBERO action convention
MuJoCo env action convention
```

制作 round-trip test：

```text
dataset action
→ normalize
→ SmolVLA representation
→ unnormalize
→ RLinf executable action
```

误差必须低于指定阈值。

## 10.3 Closed-loop smoke test

运行：

- suite：`libero_spatial`；
- task：0；
- 1 episode；
- 固定 seed；
- deterministic noise；
- 不要求成功。

要求：

- 无 shape mismatch；
- action finite；
- env 正常 step；
- 视频正常；
- 状态无漂移异常；
- gripper 有变化；
- episode 能结束。

## 10.4 LeRobot 与 RLinf 对照

同一 checkpoint、同一 seed、同一 task：

```text
LeRobot native evaluation
vs.
RLinf adapter evaluation
```

对比前 N 个 action：

- 最大绝对误差；
- 平均绝对误差；
- 图像预处理结果；
- state；
- normalized action。

目标：

```text
adapter 前向行为与 LeRobot 原生行为等价
```

## 10.5 Gate 5

未完成对照前，不得采集正式 rollout buffer。

---

# 11. Phase 6：SmolVLA 单任务 SFT

## 11.1 训练工具

第一版 SFT 继续使用 LeRobot 原生 trainer，不迁移到 RLinf。

原因：

- SmolVLA 原生训练链路成熟；
- Q-VGM 只需要 SFT checkpoint；
- 避免同时适配 SFT 和 RL。

## 11.2 任务

选择：

```text
LIBERO-Spatial task 0
```

步骤：

1. 100 steps smoke；
2. 1k steps overfit；
3. 5k–20k steps；
4. 每个 checkpoint 使用 RLinf adapter 评测。

## 11.3 基础成功率

Q-VGM 的基础策略应包含成功和失败：

```text
目标成功率：20%–80%
```

若最终 checkpoint 太强：

- 使用较早 checkpoint；
- 使用 LIBERO-plus 轻度扰动；
- 减少 SFT steps。

若成功率为 0：

- 检查 adapter；
- 检查 action normalization；
- 增加 SFT；
- 不开始 critic。

## 11.4 输出

```text
checkpoints/smolvla_libero_task0/
reports/phase_6_sft.md
```

---

# 12. Phase 7：使用 RLinf 采集固定 rollout buffer

## 12.1 使用 `CollectEpisode`

RLinf 的 `CollectEpisode` 已支持：

```text
pickle
lerobot
```

本项目同时采集两份：

### pickle

用途：

- 保留完整 raw episode；
- 自定义 offline RL；
- 失败分析；
- sim state/debug info。

配置：

```yaml
export_format: pickle
only_success: false
```

### LeRobot

用途：

- 可视化；
- 继续 SFT；
- 兼容 LeRobot 生态。

配置：

```yaml
export_format: lerobot
only_success: false
```

如果 RLinf 单次只能选择一个格式，执行两次相同采集，或扩展 collector 同时写两种格式。优先最小非侵入方式。

## 12.2 必须保留失败 episode

Q critic 需要正负数据，因此：

```text
only_success = false
```

## 12.3 扩展字段

RLinf pickle 原始格式已有：

- observations；
- actions；
- rewards；
- terminated；
- truncated；
- infos；
- success。

本项目还需写入 `info`：

```text
policy_checkpoint
task_id
task_language
seed
predicted_action_chunk
executed_chunk_prefix
model_action_before_unnorm
initial_noise_seed
normalization_key
```

不要求将大张量 flow chain 写入每步 episode。

## 12.4 数据量

Smoke：

```text
4 episodes
```

单任务 MVP：

```text
100–300 episodes
```

必须包含：

```text
success >= 20
failure >= 20
```

不足时调整 SFT checkpoint 或任务扰动。

## 12.5 Replay buffer

将 episode 转换到 RLinf：

```python
TrajectoryReplayBuffer
```

要求：

- trajectory format：`pt`；
- `auto_save=True`；
- 固定 seed；
- 能重新 load；
- 能 `sample(num_chunks=...)`；
- sample keys 和 shape 写入报告。

## 12.6 Gate 7

通过：

```text
episode integrity
buffer reload
buffer sample
success/failure balance
video visualization
```

---

# 13. Phase 8：Q-VGM 专用 chunk transition

RLinf replay buffer 是基础设施，但 Q-VGM 仍需要自己的 transition schema。

## 13.1 Chunk

默认：

```text
H = 5
D = 7
flattened action dim = 35
```

转换：

\[
(s_t,A_t,R_t,s_{t+H},A_{t+H},d_t,G_t)
\]

## 13.2 状态内容

第一版状态不直接存整张 RGB：

```text
state_feature
proprio
language/task id
```

feature cache 在下一阶段生成。

## 13.3 奖励

LIBERO 标准奖励稀疏：

```text
成功时 1
其他 0
```

chunk reward：

\[
R_t=\sum_{j=0}^{H-1}\gamma^j r_{t+j}
\]

Monte Carlo return：

\[
G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k
\]

## 13.4 Padding

episode 末尾：

- action padding；
- action mask；
- 不跨 episode；
- next chunk 无效时 done=True；
- critic loss 必须使用 mask。

## 13.5 Tests

```text
test_chunk_no_cross_episode
test_chunk_reward
test_mc_return
test_done_bootstrap
test_padding_mask
```

---

# 14. Phase 9：SmolVLA compact state feature

## 14.1 参考 RLinf RLT

RLinf 的 RLT 已提供一个值得复用的结构：

```text
VLA prefix hidden states
→ compact z_rl
→ proprio
→ reference chunk
→ lightweight actor-critic
```

本项目不完整复现 RLT Stage 1，但应复用其接口思想。

## 14.2 第一版 feature

冻结 SmolVLA：

```text
images + language + state
→ frozen prefix hidden states
→ LayerNorm
→ masked mean pooling
→ projection
→ z_state
```

默认：

```text
z_state_dim = 512
```

## 14.3 第二版 feature

可选：

```text
learned query pooling
```

不在首轮实现 autoencoder。

## 14.4 Reference chunk

同时缓存：

```text
ref_chunk = frozen base SmolVLA deterministic action chunk
```

用于：

- critic；
- Q ascent 初始点；
- policy anchor；
- RLT-style baseline。

## 14.5 Cache

批量缓存：

```text
z_state
proprio
ref_chunk
action_chunk_executed
reward
next_z_state
next_proprio
next_ref_chunk
done
mc_return
```

cache 必须包含：

```text
SmolVLA checkpoint hash
processor hash
normalization stats hash
feature extractor config
```

---

# 15. Phase 10：先复用 RLinf 离线 RL skeleton

## 15.1 不直接写完整新 runner

Codex 先调查 RLinf：

- IQL worker；
- SAC/RLPD critic；
- RLT actor-critic；
- target network；
- optimizer；
- checkpoint；
- metric；
- replay sampling。

输出：

```text
reports/phase_10_rlinf_reuse_map.md
```

格式：

| 本项目组件 | RLinf 可复用类/函数 | 是否直接复用 | 适配内容 |
|---|---|---:|---|

## 15.2 推荐复用

优先复用：

- `TrajectoryReplayBuffer`；
- batch sampler；
- target-network Polyak update；
- optimizer setup；
- logger；
- checkpoint manager；
- Ray worker；
- metric aggregation。

## 15.3 不建议强行复用

若 RLinf 内置 critic 假定：

- state-only；
- single action；
- fixed MLP shape；
- actor jointly trained；

则自行实现 `QVGMCritic`，不要扭曲现有类。

---

# 16. Phase 11：action-sensitive Q critic

## 16.1 架构

ensemble：

```text
N = 5
```

每个 critic：

```text
s = [z_state || projected proprio || optional task embedding]
a = flattened action chunk

h0 = MLP([s || a])
h1 = MLP([h0 || a])
q  = Linear([h1 || a])
```

动作必须重复注入。

## 16.2 分阶段实现

### 11A：synthetic critic

目标：

\[
Q(A)=-\|A-A^*\|^2
\]

验证 action gradient。

### 11B：supervised return regression

先拟合 `mc_return`，确认数据和 feature 有信息。

### 11C：TD critic

\[
y=R+\gamma^H(1-d)\bar Q(s',A')
\]

`A'` 来自 dataset next chunk 或 base ref chunk，必须配置化。

### 11D：CQL

加入 conservative penalty。

### 11E：Cal-QL

用 `mc_return` 校准 conservative bound。

## 16.3 必须监控

```text
Q(success)
Q(failure)
TD loss
CQL loss
Cal-QL term
action gradient norm
ensemble disagreement
Q(ref_chunk)
Q(random_action)
Q(dataset_action)
```

## 16.4 Critic gate

只有满足：

```text
Q(success) > Q(failure)
gradient finite
gradient non-zero
validation TD loss stable
Q ascent 不总推向边界
```

才允许开始 Q-VGM。

---

# 17. Phase 12：test-time Q guidance

在真正更新 SmolVLA 前，先验证 critic 是否能产生有效动作改进。

## 17.1 Q ascent

\[
A^{j+1}=\Pi_A[A^j+\alpha\nabla_A Q(s,A^j)]
\]

初始：

```text
A0 = base SmolVLA ref_chunk
```

## 17.2 Keep-best

保留：

```text
A0, A1, ..., AJ
```

选择 critic Q 最大者。

`A0` 必须在候选中，因此输出不应低于 base Q。

## 17.3 安全约束

- action range；
- delta norm；
- per-dimension step；
- gradient norm；
- ensemble uncertainty；
- fallback to base。

## 17.4 闭环对比

比较：

```text
Base SmolVLA
vs.
Test-time Q-guided SmolVLA
```

若：

- critic Q 提高；
- 真实成功率不提高；

必须先分析 critic exploitation，不得直接开始 policy distillation。

## 17.5 Gate 12

至少出现一个任务/扰动设置：

```text
Q-guided SR >= base SR
```

或在非常小样本下呈现明确恢复行为。

---

# 18. Phase 13：Q-VGM local velocity alignment

## 18.1 模型

```text
base_policy: frozen SFT SmolVLA
policy: trainable copy
critic: frozen
feature model: frozen
```

## 18.2 可训练参数

首版仅：

```text
flow action expert
action input projection
action output projection
time embedding layers
```

冻结：

```text
vision encoder
language model
prefix feature extractor
critic
base policy
```

## 18.3 Flow API

adapter 必须暴露：

```python
encode_condition(...)
predict_velocity(condition, x_t, t)
sample_initial_noise(...)
euler_step(x_t, velocity, dt)
estimate_clean_action(x_t, t, velocity)
```

## 18.4 时间约定

必须从实际 SmolVLA 源码确认并写 test。

若采用：

\[
x_t=t\epsilon+(1-t)A
\]

且：

\[
v=\epsilon-A
\]

则：

\[
\hat A=x_t-tv
\]

不允许根据记忆直接编码。

## 18.5 Q target

```text
A_base = frozen base clean-action estimate
A_best = projected Q ascent from A_base
```

## 18.6 Velocity correction

\[
h_{\text{eff}}=\frac{A_{\text{base}}-A_{\text{best}}}{t+\epsilon}
\]

gate：

\[
g(t)=(1-t)^p
\]

loss：

\[
L_{\text{align}}
=
g(t)
\left\|
(v_\theta-v_{\text{base}})
-
\operatorname{sg}(h_{\text{eff}})
\right\|^2
\]

## 18.7 Gradient scope

禁止对以下反向：

- critic；
- Q ascent；
- base policy；
- `x_t` 的历史 Euler chain；
- feature extractor。

只对当前局部 `v_theta` 反向。

## 18.8 Anchor

第一版先实现纯 alignment。

稳定后增加：

\[
L=L_{\text{align}}+\lambda L_{\text{FM-data}}
\]

分别报告，不能混为一个默认结果。

---

# 19. Phase 14：RLinf runner 集成

## 19.1 先 standalone，后 integration

Q critic 和 Q-VGM 必须先作为普通 PyTorch 脚本跑通：

```text
train_qcritic.py
train_qvgm.py
```

随后再接入 RLinf。

## 19.2 RLinf 集成目标

新增 config：

```yaml
algorithm:
  loss_type: qvgm_offline
```

runner 支持：

- load fixed replay buffer；
- sample batch；
- train critic；
- freeze critic；
- train Q-VGM actor；
- checkpoint；
- periodic evaluation；
- metric logging。

## 19.3 不需要的接口

Q-VGM 是固定 buffer offline training，因此首版不要求：

- rollout/actor weight sync；
- online replay；
- PPO old logprob；
- value head；
- entropy。

## 19.4 建议实现位置

优先在外部项目实现 runner entry，并调用 RLinf worker/replay API。

只有当 RLinf 必须通过内部 registry 识别 algorithm 时，再新增最小 algorithm registration patch。

---

# 20. Phase 15：LIBERO-plus 环境

## 20.1 独立环境

进入：

```text
third_party/RLinf-lplus
```

创建：

```bash
bash requirements/install.sh embodied \
  --model openvla-oft \
  --env liberoplus \
  --python 3.11.14 \
  --torch 2.8.0 \
  --venv .venv-lplus
```

具体 model bundle按 Phase 0 审计调整。

## 20.2 安装后强制验证 torch

```text
torch >= 2.8.0
CUDA >= 12.8
```

## 20.3 Assets

优先指向用户已下载 assets。

不要重复下载。

实现：

```text
scripts/link_liberoplus_assets.py
```

支持：

- symlink；
- copy fallback；
- manifest 校验；
- 缺失文件报告。

## 20.4 扰动优先级

第一版只跑：

1. object layout；
2. camera viewpoint；
3. robot initial state。

语言、光照、纹理、sensor noise 后续增加。

## 20.5 模型迁移

同一个 SmolVLA/Q-VGM checkpoint 在两个环境加载。

必须确认：

- processor 完全一致；
- action convention 一致；
- standard 与 plus task mapping；
- checkpoint 不引用标准环境绝对路径。

---

# 21. End-to-end smoketest

## 21.1 配置

```yaml
task:
  suite: libero_spatial
  task_id: 0
  seed: 0

rollout:
  episodes: 4
  num_envs: 1
  collect_pickle: true

buffer:
  chunk_horizon: 5

critic:
  ensemble_size: 2
  train_steps: 100
  batch_size: 16

q_guidance:
  ascent_steps: 1

qvgm:
  train_steps: 20
  batch_size: 2
  flow_steps: 3

evaluation:
  episodes: 2
```

## 21.2 Smoketest 只验证

- RLinf worker 能构建 SmolVLA；
- rollout 正常；
- pickle 写入；
- buffer load/sample；
- feature cache；
- critic forward/backward；
- action gradient；
- Q ascent；
- Q-VGM backward；
- checkpoint；
- reload；
- evaluation。

不要求成功率提升。

## 21.3 输出

```text
outputs/smoke/base.mp4
outputs/smoke/qguided.mp4
outputs/smoke/qvgm.mp4
outputs/smoke/critic.pt
outputs/smoke/qvgm.pt
outputs/smoke/replay_buffer/
reports/end_to_end_smoke.md
```

---

# 22. 单任务正式实验

## 22.1 数据

```text
100–300 rollout episodes
3 seeds
```

## 22.2 对比

1. SFT base；
2. test-time Q guidance；
3. Q-guided action distillation；
4. Q-VGM；
5. Q-VGM + FM anchor。

## 22.3 Critic 对比

1. return regression；
2. TD；
3. CQL；
4. Cal-QL。

## 22.4 Feature 对比

1. proprio only；
2. masked mean prefix；
3. learned-query prefix；
4. 可选 RLT-style compact token。

## 22.5 Action critic 对比

1. input-only action；
2. per-layer action injection；
3. single critic；
4. ensemble。

## 22.6 指标

- success rate；
- episode length；
- failure types；
- action saturation；
- Q improvement；
- ensemble uncertainty；
- gradient norm；
- peak VRAM；
- training throughput；
- rollout throughput；
- standard LIBERO retention；
- LIBERO-plus robustness。

---

# 23. Codex 每轮任务边界

## Round 1：环境与 RLinf 原生链路

只做：

- Phase 0；
- Phase 1；
- Phase 2。

禁止：

- SmolVLA adapter；
- critic；
- Q-VGM。

## Round 2：SmolVLA 接入

只做：

- Phase 3；
- Phase 4；
- Phase 5。

结束条件：

```text
SmolVLA can finish one RLinf LIBERO rollout
```

## Round 3：SFT 和数据

只做：

- Phase 6；
- Phase 7；
- Phase 8；
- Phase 9。

结束条件：

```text
fixed success/failure replay buffer is loadable and sampleable
```

## Round 4：critic

只做：

- Phase 10；
- Phase 11；
- Phase 12。

结束条件：

```text
Q ascent improves predicted Q and does not systematically saturate actions
```

## Round 5：Q-VGM

只做：

- Phase 13；
- Phase 14；
- end-to-end smoke。

## Round 6：LIBERO-plus 和正式实验

只做：

- Phase 15；
- single-task experiments；
- ablations。

---

# 24. Codex 强制回复格式

每轮回复：

```text
已完成：
- ...

测试：
- command:
- result:
- key output:

生成文件：
- ...

版本：
- RLinf commit:
- LeRobot commit:
- torch:
- CUDA runtime:
- LIBERO package:
- model revision:

资源：
- peak VRAM:
- disk usage:
- wall time:

阻塞问题：
- ...

未完成且未伪装完成：
- ...

下一轮：
- ...
```

Codex 不得只回复“完成”。

---

# 25. 首轮直接交给 Codex 的指令

```text
请严格执行 TASK_PLAN_RLINF.md 的 Round 1，只完成 Phase 0、Phase 1、Phase 2。

目标机器是 NVIDIA RTX PRO 6000 Blackwell。PyTorch 必须为 2.8.0+cu128 或更高；任何依赖都不允许将 torch 降级。先审计 RLinf 的 install.sh，再安装。

本轮目标：
1. 固定 RLinf commit；
2. 建立标准 LIBERO venv；
3. 验证 Blackwell BF16、SDPA forward/backward；
4. 验证 MuJoCo EGL；
5. 运行 RLinf 原生 LIBERO evaluation 的 1 个 task、2 个 episode；
6. 保存视频和完整环境报告。

本轮不要接 SmolVLA，不要写 critic，不要写 Q-VGM。

若官方命令与当前仓库代码不一致，以当前固定 commit 的源码为准，并将差异写入报告。任何失败必须保留日志，不得通过跳过测试或回退旧版 PyTorch解决。
```

---

# 26. 关键风险与决策规则

## 26.1 RLinf install script 降级 torch

立即停止，修改安装顺序或 constraints。

不允许继续在错误 torch 上工作。

## 26.2 RLinf 自带 LeRobot 与外部 LeRobot 冲突

保留一个源码来源。

打印：

```python
import lerobot
print(lerobot.__file__)
```

## 26.3 SmolVLA 无法符合 BasePolicy PPO 接口

不要伪造 logprob。

Q-VGM 不需要 PPO logprob；实现自定义 `forward_type="qvgm"`。

## 26.4 RLinf 的 action postprocess 修改了 SmolVLA 输出

让 SmolVLA adapter 返回最终 executable action，并写 action round-trip test。

## 26.5 Critic 在 offline buffer 上过拟合

必须使用：

- train/validation split；
- ensemble；
- conservative loss；
- keep-best；
- uncertainty diagnostics。

## 26.6 Test-time Q 提升 Q 但损害真实成功率

判定 critic 被 exploit。

不得继续 policy distillation，先修 critic。

## 26.7 RLinf 集成耗时超过 standalone

先保留 standalone Q-VGM trainer。

RLinf integration 是工程优化，不得阻塞算法 smoke test。

---

# 27. Definition of Done

项目第一阶段完成必须满足：

- [ ] RTX PRO 6000 上运行 torch 2.8.0+cu128；
- [ ] RLinf 标准 LIBERO 原生基线正常；
- [ ] SmolVLA 通过 `RLINF_EXT_MODULE` 在 Ray worker 中注册；
- [ ] SmolVLA 在 RLinf 中完成闭环；
- [ ] LeRobot native 与 RLinf adapter 动作一致；
- [ ] RLinf 采集成功/失败 pickle；
- [ ] `TrajectoryReplayBuffer` 可 load/sample；
- [ ] compact prefix feature 可缓存；
- [ ] action-sensitive Cal-QL critic 可训练；
- [ ] action gradient finite；
- [ ] keep-best 有效；
- [ ] test-time Q guidance 可执行；
- [ ] Q-VGM 只更新 action expert；
- [ ] checkpoint save/load；
- [ ] end-to-end smoketest；
- [ ] standard LIBERO 与至少一种 LIBERO-plus 扰动评测；
- [ ] 所有 commit、环境、命令和失败均有报告。

---

# 28. 官方参考

RLinf repository:

```text
https://github.com/RLinf/RLinf
```

RLinf installation:

```text
https://rlinf.readthedocs.io/en/latest/rst_source/start/installation.html
```

RLinf custom Hugging Face model:

```text
https://rlinf.readthedocs.io/en/latest/rst_source/extending/new_model_fsdp.html
```

RLinf LIBERO / LIBERO-plus:

```text
https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/libero.html
```

RLinf data collection:

```text
https://rlinf.readthedocs.io/en/latest/rst_source/guides/data_collection.html
```

RLinf replay buffer:

```text
https://rlinf.readthedocs.io/en/latest/rst_source/concepts/replay_buffer.html
```

RLinf RLT:

```text
https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/rlt.html
```

RLinf SAC-Flow:

```text
https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/sac_flow.html
```

LeRobot SmolVLA:

```text
https://huggingface.co/docs/lerobot/smolvla
```

LeRobot LIBERO:

```text
https://huggingface.co/docs/lerobot/libero
```

LeRobot LIBERO-plus:

```text
https://huggingface.co/docs/lerobot/libero_plus
```

Q-VGM paper:

```text
https://arxiv.org/abs/2606.08015
```

PyTorch 2.8.0 cu128:

```text
https://pytorch.org/get-started/previous-versions/
```
