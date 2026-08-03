# QVGM AMD / ROCm 环境配置

更新时间：2026-07-26  
仓库路径：`/workspace/QVGM`

## 1. 本机已确认的硬件和驱动

| 项目 | 实测值 |
|---|---|
| 操作系统 | Ubuntu 24.04.4 LTS (x86_64) |
| 可见 AMD GPU | 1 张 |
| GPU 架构 | `gfx1100`（Navi 31） |
| Compute Units | 96 |
| 显存 | 49,136 MB（约 48 GiB）GDDR6 |
| ROCm | 7.2.4 |
| HIP | 7.2.53211 |
| amdgpu 驱动 | 6.16.13 |
| 容器设备 | `/dev/kfd`、`/dev/dri/renderD128` |
| Python | 3.11.15（由 `uv` 管理） |
| 虚拟环境 | `/workspace/QVGM/.venv-rocm` |
| PyTorch | 2.8.0+rocm6.4 |
| torchvision | 0.23.0+rocm6.4 |
| torchaudio | 2.8.0+rocm6.4 |
| LeRobot | 0.1.0，commit `d0521189b1a5e8b98d345fb9390896502e377621` |
| RLinf | 0.3.0，commit `ed71c6868e29772c15d001511865ef5831e469ca` |

本项目的 `pyproject.toml` 要求 Python `>=3.11,<3.12` 和 PyTorch
`>=2.8,<2.9`。因此选择官方 PyTorch 2.8.0 ROCm 6.4 wheel。PyTorch wheel
携带所需的 ROCm 用户态运行库；本机 ROCm 7.2.4 驱动负责执行，满足向后兼容
场景。不要从普通 PyPI 再安装无后缀的 `torch`，否则可能覆盖 ROCm build。

## 2. 激活环境

```bash
cd /workspace/QVGM
source .venv-rocm/bin/activate

export ROCM_PATH=/opt/rocm
export HIP_PATH=/opt/rocm
export HIP_VISIBLE_DEVICES=0
export ROCR_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export LIBERO_CONFIG_PATH=/workspace/QVGM/configs/libero
```

PyTorch 在 ROCm 上有意复用 `torch.cuda` API 和 `cuda` device 字符串。因此
仓库中的 `.cuda()`、`torch.device("cuda")`、`torch.autocast("cuda")` 和
`torch.cuda.manual_seed_all()` 会调用 HIP/ROCm，不需要机械替换为 `hip`。

AMD 设备筛选优先使用 `HIP_VISIBLE_DEVICES` 或 `ROCR_VISIBLE_DEVICES`。
仓库里少数启动脚本写的是 `CUDA_VISIBLE_DEVICES`，在单卡可见的当前容器中不
影响运行；多卡 AMD 机器应在外层显式设置上面的两个 AMD 变量。

## 3. 从零创建基础环境

系统 Python 3.12 不满足项目约束，下面使用独立 `uv` 安装 Python 3.11，
不修改系统 Python：

```bash
cd /workspace/QVGM

python3 -m venv .tools/uv
.tools/uv/bin/python -m pip install --upgrade pip uv
.tools/uv/bin/uv python install 3.11
.tools/uv/bin/uv venv --python 3.11 .venv-rocm
```

安装官方 ROCm wheel：

```bash
.tools/uv/bin/uv pip install \
  --python .venv-rocm/bin/python \
  --index-url https://download.pytorch.org/whl/rocm6.4 \
  'torch==2.8.0+rocm6.4' \
  'torchvision==0.23.0+rocm6.4' \
  'torchaudio==2.8.0+rocm6.4'
```

再从普通 Python 索引安装项目自身及测试工具。`--no-deps` 很重要：它避免
解析器用普通 PyPI 的 Torch 覆盖 ROCm Torch。

```bash
.tools/uv/bin/uv pip install \
  --python .venv-rocm/bin/python \
  --default-index https://mirrors.aliyun.com/pypi/simple/ \
  'numpy>=1.26,<2' 'omegaconf>=2.3' 'safetensors>=0.4.3' \
  packaging pytest pip h5py

.tools/uv/bin/uv pip install \
  --python .venv-rocm/bin/python \
  --no-deps -e .
```

当前网络环境下，普通 Python 包使用阿里云源更快。安装 QVGM 测试与
SmolVLA/RLinf 导入链路所需依赖：

```bash
.tools/uv/bin/uv pip install \
  --python .venv-rocm/bin/python \
  --default-index https://mirrors.aliyun.com/pypi/simple/ \
  'huggingface-hub>=0.27.1,<1' 'gymnasium==0.29.1' \
  'ray==2.56.0' 'transformers>=4.50.3,<4.51' \
  'accelerate>=1.7.0' 'draccus==0.10.0' \
  'datasets>=2.19.0' 'imageio[ffmpeg]>=2.34.0' \
  jsonlines deepdiff einops diffusers termcolor \
  pyserial pynput pyzmq rich cloudpickle

# 阿里云源在本次配置时没有 num2words，单独使用默认 PyPI。
.tools/uv/bin/uv pip install \
  --python .venv-rocm/bin/python 'num2words>=0.5.14'
```

获取并安装仓库原环境文档固定的第三方 revision。这里仍使用 `--no-deps`，
避免上游宽泛依赖覆盖 ROCm Torch：

```bash
mkdir -p third_party/lerobot third_party/RLinf

git -C third_party/lerobot init
git -C third_party/lerobot remote add origin \
  https://github.com/huggingface/lerobot.git
git -C third_party/lerobot fetch --depth 1 origin \
  d0521189b1a5e8b98d345fb9390896502e377621
git -C third_party/lerobot checkout --detach FETCH_HEAD

git -C third_party/RLinf init
git -C third_party/RLinf remote add origin \
  https://github.com/RLinf/RLinf.git
git -C third_party/RLinf fetch --depth 1 origin \
  ed71c6868e29772c15d001511865ef5831e469ca
git -C third_party/RLinf checkout --detach FETCH_HEAD

.tools/uv/bin/uv pip install \
  --python .venv-rocm/bin/python --no-deps \
  -e third_party/lerobot -e third_party/RLinf
```

版本锁定文件为 `constraints/torch-rocm64.txt`。如果后续安装 LeRobot、RLinf
或 OpenPI，应始终同时指定 ROCm index 和该约束文件，并在安装后重新检查
Torch build。

## 4. 验证

### 4.1 驱动和设备

```bash
rocminfo | grep -E 'Name:.*gfx|Marketing Name:'
amd-smi static
rocm-smi --showproductname --showmeminfo vram --showdriverversion
```

### 4.2 PyTorch ROCm 栈

```bash
cd /workspace/QVGM
source .venv-rocm/bin/activate
python scripts/verify_rocm_torch.py
```

验证脚本覆盖：

- ROCm build 检查（`torch.version.hip` 非空、`torch.version.cuda` 为空）；
- FP32、FP16、BF16 矩阵计算；
- scaled dot-product attention 前向和反向；
- BF16 autocast、反向传播与 AdamW step；
- checkpoint 保存和恢复；
- GPU 名称、`gfx` 架构和显存报告。

再执行项目基础测试：

```bash
pytest -q
```

本机实测结果：

```text
.....................................................                    [100%]
```

共 53 个测试通过。LeRobot 和 RLinf 是以 `--no-deps` 安装的，其
`pyproject.toml` 声明了大量机器人硬件、NVIDIA 监控、开发和非 QVGM 测试
链路依赖，因此 `python -m pip check` 会列出这些刻意未安装的包。不要把该
输出误判为 ROCm Torch 失败；本环境以 GPU 验证脚本、完整 QVGM pytest 和
目标入口导入作为验收。若要启用特定机器人或 RLinf 开发功能，再按对应上游
requirements 补装，但必须防止其覆盖 ROCm Torch。

也可以快速查看 build：

```bash
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("HIP runtime:", torch.version.hip)
print("CUDA runtime:", torch.version.cuda)
print("GPU available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("arch:", torch.cuda.get_device_properties(0).gcnArchName)
PY
```

## 5. RLinf、LeRobot、OpenPI 和 LIBERO 的 AMD 注意事项

当前本机已包含被 `.gitignore` 排除的 `third_party/RLinf` 和
`third_party/lerobot` 固定 revision，并通过全部 QVGM 测试；尚未获取
`third_party/openpi`，也未安装 LIBERO 仿真代码。完整 OpenPI/LIBERO 闭环环境
仍需按 `环境配置清单.md` 获取相应源码，但应做以下 AMD 调整：

1. 不要使用 `constraints/torch-cu128.txt`，改用
   `constraints/torch-rocm64.txt`。
2. 不要设置 `UV_TORCH_BACKEND=cu128`；安装 Torch 时显式使用 ROCm index。
3. 继续使用 `--no-flash-attn`。FlashAttention 的 CUDA wheel 不能用于 ROCm；
   初始后端使用 PyTorch SDPA。
4. 分布式后端仍可写 `nccl`。ROCm PyTorch 会由 RCCL 实现该接口，但需要单独
   验证 RLinf/Ray 的多卡启动。
5. MuJoCo/LIBERO 的 EGL 渲染与训练 GPU 计算是两条链路。保留
   `MUJOCO_GL=egl` 和 `PYOPENGL_PLATFORM=egl`，并实际运行 reset/render smoke
   test；不要假设 NVIDIA 机器上的 EGL 结果自动成立。
6. `bitsandbytes`、CUDA 专用 `xformers` wheel、CUDA 扩展和任何硬编码
   `/usr/local/cuda` 的构建步骤都应禁用或换成 ROCm 兼容实现。
7. OpenPI 原文档中的 PyTorch 版本修改仍需要保留为 `>=2.8,<2.9`；安装完成后
   再以 `--no-deps` 恢复本地 LeRobot，防止依赖解析覆盖版本。

## 6. 已审计的 QVGM 代码行为

仓库多处使用 `device="cuda"`、`.cuda()` 和 `torch.cuda.*`。这些是 PyTorch
官方 ROCm 兼容层支持的正常写法，不是 CUDA kernel 依赖。真正需要区别处理的
是环境变量、第三方二进制 wheel 和自定义扩展。

当前 AMD 环境刻意不安装 FlashAttention。QVGM 核心 critic、residual、缓存和
guidance 代码主要使用标准 PyTorch API，适合先用 PyTorch SDPA 验证。

## 7. 常见问题

### `torch.cuda.is_available()` 为 `False`

检查容器是否映射 `/dev/kfd` 和 `/dev/dri`，当前用户是否有设备访问权限，并
确认没有安装 CPU/CUDA build：

```bash
ls -l /dev/kfd /dev/dri/renderD128
python -c 'import torch; print(torch.__version__, torch.version.hip)'
```

### `torch.version.hip` 是 `None`

说明 ROCm wheel 已被其他安装覆盖。重新执行第 3 节的 ROCm Torch 安装命令，
然后对会修改 Torch 的安装统一使用约束文件。

### gfx1100 kernel 或算子报错

先设置并重试：

```bash
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

本机原生报告 `gfx1100`，正常情况下不需要该变量；它只应作为诊断性兼容开关，
不要默认写入长期环境。

### 显存不足

48 GiB 仍可能不足以同时容纳完整 VLA、critic、优化器和大 batch。优先减小
batch size、启用 BF16、梯度累积和 checkpointing。避免同时启动多个模型进程。

## 8. 当前验证边界

本文区分两类结论：

- 已验证：宿主 ROCm/设备可见性、Python 3.11 环境创建、官方 ROCm wheel、
  FP32/FP16/BF16、SDPA backward、BF16 autocast/optimizer、checkpoint、
  LeRobot/RLinf 固定 revision 导入，以及 QVGM 全部 53 个 pytest。
- 尚需在完整第三方依赖和数据就绪后验证：RLinf/Ray 多卡、SmolVLA 完整权重
  加载、LIBERO EGL 闭环 rollout、OpenPI checkpoint 转换。

不要把基础 Torch smoke test 的通过等同于完整 RLinf/LIBERO 训练链路已经通过。
