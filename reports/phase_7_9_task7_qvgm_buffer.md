# Phase 7–9：task 7 rollout、chunk transition 与 SmolVLA 特征缓存

## 结论

基于 task 7 的本地 SmolVLA 20k checkpoint，固定离线 Q-VGM buffer 已完整建立。8 条
rollout 覆盖 reset state 0–7，共 1264 transitions，其中 6 条成功、2 条失败。Phase 9 已使用
冻结 SmolVLA 的真实 prefix transformer hidden states 生成 512 维 compact state，而不是使用
图像统计量或占位特征。

固定行为策略：

`checkpoints/smolvla_libero_task0/public_recipe_20k/checkpoint-final/pretrained_model`

目录名沿用早期 task0 命名，但训练指令和数据实际是 LIBERO-Spatial task 7：

`pick up the black bowl on the stove and place it on the plate`

## Phase 7：rollout buffer

- pickle：`data/collected_pickle/task7_20k_smoke_dual_v2`
- LeRobot：`data/collected_lerobot/task7_20k_smoke_dual_v2`
- RLinf replay：`data/replay_buffers/task7_20k_smoke_dual_v2`
- episodes：8
- transitions：1264
- success / failure：6 / 2
- local reset states：0–7
- task 7 global reset states：350–357

每个 policy step 保存完整 `[50,7]` predicted action chunk、实际执行前缀、flow noise seed、
task ID 和 reset state ID。同一次 rollout 同时写 pickle 与 LeRobot，随后转换并验证 RLinf
`TrajectoryReplayBuffer` 的保存、重载和采样。

## Phase 8：H-step transition

首版 action horizon 为 5，折扣因子为 0.99。输出：

`data/qvgm_buffers/task7_20k_smoke_dual_v2/chunk_transitions.pt`

构建严格限制在单 episode 内，末尾 action 使用 mask，next chunk 不跨边界。共 40 个 terminal
transition 和 1224 个可 bootstrap transition。

## Phase 9：frozen prefix feature

特征路径：

```text
two RGB views + language + normalized proprio
→ SmolVLA embed_prefix
→ frozen 16-layer VLM prefix forward
→ LayerNorm
→ valid-token masked mean
→ fixed Gaussian projection (seed 1000)
→ z_state [512]
```

缓存：

- `data/qvgm_buffers/task7_20k_smoke_dual_v2/feature_cache.pt`
- `data/qvgm_buffers/task7_20k_smoke_dual_v2/feature_extractor.pt`
- `data/qvgm_buffers/task7_20k_smoke_dual_v2/feature_cache_manifest.json`

主要字段：

| field | shape | dtype |
|---|---:|---|
| `z_state`, `next_z_state` | `[1264,512]` | BF16 |
| `proprio`, `next_proprio` | `[1264,8]` | FP32 |
| `ref_chunk`, `next_ref_chunk` | `[1264,5,7]` | FP32 |
| `action_chunk_executed` | `[1264,5,7]` | FP32 |
| `reward`, `done`, `mc_return` | `[1264,1]` | FP32/bool |

reference chunk 来自 rollout 时冻结策略在已记录 flow noise seed 下生成的完整 chunk，并截取
前 5 步。next reference 按 `t + H` 对齐；episode 末尾无 next policy query 时 mask 为 false，
不伪造跨 episode target。

## 可复现身份

manifest 已记录并验证：

- checkpoint config 与 model safetensors SHA-256；
- tokenizer vocabulary、special tokens 与初始化参数的语义 SHA-256；
- 实际加载到 policy 中的 state/action normalization buffers 及 SHA-256；
- feature 配置、hidden size、projection seed 与 projection tensor SHA-256；
- 每个源 episode、成功标签、reset state 和 transition 数。

当前 combined checkpoint hash：

`2cc52ce4b1ee72b1b69c1a256564b6bd926ace5f14cc893a471541aab22b62c2`

## 验证

- 真实 prefix 重复前向：逐 bit 相等，最大绝对误差 0；
- 所有 floating cache tensor：finite；
- feature/action/reward/next-state 数量：全部为 1264；
- 全项目测试：19 passed；
- episode padding、reward、MC return、done/bootstrap、reference 对齐均有独立测试。

复现命令：

```bash
source third_party/RLinf/.venv-libero/bin/activate
export PYTHONPATH=$PWD/src:$PWD/third_party/RLinf:$PWD/third_party/lerobot
CUDA_VISIBLE_DEVICES=0 python scripts/cache_qvgm_features.py \
  --pickle-dir data/collected_pickle/task7_20k_smoke_dual_v2 \
  --output-dir data/qvgm_buffers/task7_20k_smoke_dual_v2 \
  --batch-size 8
```

脚本默认拒绝覆盖已有缓存；只有显式传入 `--overwrite` 才会重建。
