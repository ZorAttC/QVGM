# LIBERO-Long 复现命令

所有命令从 `/home/caoyuhao/QVGM` 执行，并先设置：

```bash
source third_party/RLinf/.venv-libero/bin/activate
export PYTHONPATH=/home/caoyuhao/QVGM/third_party/RLinf:${PYTHONPATH:-}
export LIBERO_CONFIG_PATH=/home/caoyuhao/QVGM/configs/libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

## 1. SFT

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/train_smolvla_libero_task0.py \
  --config configs/experiments/libero_long_sft_public_recipe_20k.yaml
```

输出：`checkpoints/smolvla_libero_long/orientation_fixed_v2_public_recipe_20k`。dataset 会将 HDF5 agent-view 和 wrist 图像旋转 180°，与 RLinf live environment preprocessing 对齐。

## 2. 采集严格 300 episodes

可以用两个独立 GPU worker；两者写同一目录，计划按全局 index 互斥分片且 episode 原子落盘：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/collect_libero_suite_critic_rollouts.py \
  --model-path checkpoints/smolvla_libero_long/orientation_fixed_v2_public_recipe_20k/checkpoint-final/pretrained_model \
  --output-dir data/collected_pickle/libero_long_sft_rollouts_300_v1 \
  --worker-id 0 --num-workers 2

CUDA_VISIBLE_DEVICES=1 python scripts/collect_libero_suite_critic_rollouts.py \
  --model-path checkpoints/smolvla_libero_long/orientation_fixed_v2_public_recipe_20k/checkpoint-final/pretrained_model \
  --output-dir data/collected_pickle/libero_long_sft_rollouts_300_v1 \
  --worker-id 1 --num-workers 2
```

## 3. RLT 与 feature cache

```bash
python scripts/cache_smolvla_prefix_tokens.py \
  --pickle-dir data/collected_pickle/libero_long_sft_rollouts_300_v1 \
  --output-dir data/qvgm_buffers/libero_long_prefix_tokens_v1 \
  --model-path checkpoints/smolvla_libero_long/orientation_fixed_v2_public_recipe_20k/checkpoint-final/pretrained_model

python scripts/train_rlt_prefix_autoencoder.py \
  --token-dir data/qvgm_buffers/libero_long_prefix_tokens_v1 \
  --output-dir checkpoints/qvgm_rlt/libero_long_rlt2048_v1 \
  --embed-dim 2048 --steps 5000 --batch-size 4 \
  --validation-states 25,26,27,28,29

python scripts/cache_qvgm_features.py \
  --pickle-dir data/collected_pickle/libero_long_sft_rollouts_300_v1 \
  --output-dir data/qvgm_buffers/libero_long_sft_rollouts_300_rlt2048_v1 \
  --model-path checkpoints/smolvla_libero_long/orientation_fixed_v2_public_recipe_20k/checkpoint-final/pretrained_model \
  --rlt-checkpoint checkpoints/qvgm_rlt/libero_long_rlt2048_v1/checkpoint-final.pt \
  --prefix-token-dir data/qvgm_buffers/libero_long_prefix_tokens_v1 \
  --horizon 5 --gamma 0.99
```

## 4. MC → TD → Cal-QL

```bash
python scripts/train_qvgm_critic_mc.py \
  --cache data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache_manifest.json \
  --output-dir checkpoints/qvgm_critic/libero_long_orientation_fixed_v2_rlt2048_mc_v1 \
  --validation-states 25,26,27,28,29 \
  --task-balanced-sampling --steps 2000 --batch-size 256

python scripts/train_qvgm_critic_td.py \
  --cache data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache_manifest.json \
  --init-checkpoint checkpoints/qvgm_critic/libero_long_orientation_fixed_v2_rlt2048_mc_v1/checkpoint-final.pt \
  --output-dir checkpoints/qvgm_critic/libero_long_orientation_fixed_v2_rlt2048_td_dataset_v1 \
  --next-action-source dataset --validation-states 25,26,27,28,29 \
  --task-balanced-sampling --steps 2000 --batch-size 256 --tau 0.005

python scripts/train_qvgm_critic_td.py \
  --cache data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache_manifest.json \
  --init-checkpoint checkpoints/qvgm_critic/libero_long_orientation_fixed_v2_rlt2048_td_dataset_v1/checkpoint-final.pt \
  --output-dir checkpoints/qvgm_critic/libero_long_orientation_fixed_v2_rlt2048_calql_a005_n005_v1 \
  --next-action-source dataset --validation-states 25,26,27,28,29 \
  --task-balanced-sampling --steps 2000 --batch-size 256 --tau 0.005 \
  --calql --cql-alpha 0.05 --cql-random-actions 10 \
  --cql-reference-noise-std 0.05
```

## 5. Q-selection / Q-guidance

对 task id 0–9 分别运行同一 evaluator。例如 task 0：

```bash
python scripts/run_smolvla_libero_sweep.py \
  --task-suite libero_10 --task-id 0 --states 0-49 --seeds 2001 \
  --max-steps 600 --action-steps 5 \
  --model-path checkpoints/smolvla_libero_long/orientation_fixed_v2_public_recipe_20k/checkpoint-final/pretrained_model \
  --critic-checkpoint checkpoints/qvgm_critic/libero_long_orientation_fixed_v2_rlt2048_calql_a005_n005_v1/checkpoint-final.pt \
  --feature-extractor-checkpoint data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_extractor.pt \
  --critic-mode selection --selection-candidates 4 \
  --output-dir outputs/libero_long/q_selection_n4/task_0
```

Q-guidance 把末两行替换为：

```bash
--critic-mode guidance \
--guidance-steps 10 \
--guidance-step-size 0.02 \
--guidance-max-delta 0.05 \
--guidance-optimize-prefix-steps 5 \
--guidance-optimize-action-dims 6 \
--output-dir outputs/libero_long/orientation_fixed_v2_q_guidance_a005_n005_s10_lr002_d005_50states/task_0
```

这里仅优化 chunk 前 5 个 action 的前 6 个连续控制维度，gripper 维度保持离散策略输出不变。

## 6. Q-VGM

先构建 aligned raw observation cache，再训练：

```bash
python scripts/cache_qvgm_policy_observations.py \
  --feature-cache data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache.pt \
  --feature-manifest data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1/feature_cache_manifest.json \
  --output-dir data/qvgm_buffers/libero_long_orientation_fixed_v2_h5_rlt2048_v1

python scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/libero_long_qvgm_residual_velocity.yaml
```

先在相同 `10 tasks × states 0–4` 上评测 checkpoint 500/1000/1500/2000，选择最佳门控
checkpoint 后再扩展到 50 states/task。Q-VGM evaluator 命令不能带 critic 参数，因为蒸馏后的策略在
推理阶段不依赖 critic。

门控结果可用 suite 级审计器严格配对汇总。例如 checkpoint 500：

```bash
python scripts/summarize_libero_suite_paired.py \
  --base-dir outputs/libero_long/orientation_fixed_v2_final_5trials \
  --candidate-dir outputs/libero_long/orientation_fixed_v2_qvgm_step000500_5states \
  --method qvgm --seed 2001 \
  --expected-tasks 0-9 --expected-states 0-4 \
  --output-json reports/libero_long_exp/qvgm_step000500_gate.json \
  --output-md reports/libero_long_exp/qvgm_step000500_gate.md
```

同一工具也可用 `--method guidance` 或 `--method selection` 汇总 SFT 严格配对子集。工具会检查
task/state/seed、5 actions/replan、动作有限性、模型路径及 critic 推理模式，并报告 Wilson CI、配对
bootstrap CI 和 exact McNemar 检验。

完整 `10×50` 单方法结果使用覆盖审计器。例如正式 Q-guidance：

```bash
python scripts/summarize_libero_suite_results.py \
  --input-dir outputs/libero_long/orientation_fixed_v2_q_guidance_a005_n005_s10_lr002_d005_50states \
  --method guidance --seed 2001 \
  --expected-tasks 0-9 --expected-states 0-49 \
  --output-json reports/libero_long_exp/q_guidance_suite.json \
  --output-md reports/libero_long_exp/q_guidance_suite.md
```

该命令只在所有 500 个唯一 `(task,state,seed)` 均存在且协议一致时成功，并输出 suite/per-task
Wilson CI、guidance 预测 Q 改变量与 action delta 审计。最佳 Q-VGM 的正式 10×50 结果使用同一
命令并改为 `--method qvgm`。

四个 Q-VGM 门控报告全部生成后，使用以下命令比较 checkpoint：

```bash
python scripts/compare_qvgm_gates.py \
  --gate checkpoint-500=reports/libero_long_exp/qvgm_step000500_gate.json \
  --gate checkpoint-1000=reports/libero_long_exp/qvgm_step001000_gate.json \
  --gate checkpoint-1500=reports/libero_long_exp/qvgm_step001500_gate.json \
  --gate final=reports/libero_long_exp/qvgm_final_gate.json \
  --output-json reports/libero_long_exp/qvgm_gate_comparison.json \
  --output-md reports/libero_long_exp/qvgm_gate_comparison.md
```

比较器默认要求四份报告使用完全相同的 tasks、states、seed、SFT baseline 和执行 horizon；按真实
闭环成功数排名，不以 latest 作为并列 tiebreak。若最高点估计并列，输出不会给出唯一 10×50
推荐，需要保留并列候选或增加证据。

### 二级门控、无重复扩展与自动收尾

首轮 states 0–4 中 checkpoint 500、1000 和 final 并列，因此使用未参与首轮选择的 states 5–9
执行二级门控。suite 汇总工具的 `--base-dir`、`--candidate-dir` 和 `--input-dir` 均可重复传入；每个
目录必须提供互不重叠的 state 子集，发现重复 `(task,state)` 会直接报错。例如把两个门控子集合并
成 100 条配对证据：

```bash
python scripts/summarize_libero_suite_paired.py \
  --base-dir outputs/libero_long/orientation_fixed_v2_final_5trials \
  --base-dir outputs/libero_long/orientation_fixed_v2_tiebreak_sft_states5_9 \
  --candidate-dir outputs/libero_long/orientation_fixed_v2_qvgm_step001000_5states \
  --candidate-dir outputs/libero_long/orientation_fixed_v2_tiebreak_qvgm_step001000_states5_9 \
  --method qvgm --seed 2001 \
  --expected-tasks 0-9 --expected-states 0-9 \
  --output-json reports/libero_long_exp/qvgm_step001000_gate_states0_9.json \
  --output-md reports/libero_long_exp/qvgm_step001000_gate_states0_9.md
```

二级门控全部完成后运行以下脚本。它生成三个候选的 100 条报告，仅在存在唯一最高闭环成功数时
选择权重；随后只补跑 states 10–49，并与已有 states 0–9 合并审计为正式 500 条结果：

```bash
scripts/finalize_and_launch_libero_long_qvgm.sh
```

若三候选仍并列，脚本以状态码 3 停止，不使用 latest 隐式破局。Q-guidance 的完整覆盖与配对报告
可在 500 条齐全后统一生成：

```bash
scripts/finalize_libero_long_q_guidance.sh
```
