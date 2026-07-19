# 复现说明

以下命令均从 `/home/caoyuhao/QVGM` 执行。

## 环境

```bash
source third_party/RLinf/.venv-libero/bin/activate
export PYTHONPATH=/home/caoyuhao/QVGM/third_party/RLinf:${PYTHONPATH:-}
export LIBERO_CONFIG_PATH=/home/caoyuhao/QVGM/configs/libero
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

## SFT

```bash
python scripts/train_smolvla_libero_task0.py \
  --config configs/experiments/task0_sft_public_recipe_20k.yaml
```

## 最终 Cal-QL critic

该命令从已经完成 MC warm-start 与 H-step TD 的 checkpoint 继续训练：

```bash
python scripts/train_qvgm_critic_td.py \
  --cache data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/feature_cache.pt \
  --manifest data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/feature_cache_manifest.json \
  --init-checkpoint checkpoints/qvgm_critic/task7_qvgm_paper_h5_rlt2048_td_dataset_v1/checkpoint-final.pt \
  --output-dir checkpoints/qvgm_critic/task7_qvgm_paper_h5_rlt2048_calql_a005_n005_v1 \
  --next-action-source dataset --steps 2000 --batch-size 256 \
  --learning-rate 1e-4 --tau 0.005 \
  --cql-alpha 0.05 --cql-random-actions 10 \
  --cql-reference-noise-std 0.05 --calql \
  --within-state-validation-fraction 0.3333333333333333 \
  --seed 1000 --device cuda
```

精确参数也保存在 checkpoint 同目录的 `metrics.json`。若从原始 pickle 全链路重建，应依次执行 `build_qvgm_buffer.py`、`cache_smolvla_prefix_tokens.py`、`train_rlt_prefix_autoencoder.py`、`cache_qvgm_features.py`、`train_qvgm_critic_mc.py`、`train_qvgm_critic_td.py`；每一步都必须保持 H=5、episode-level split 和同一 manifest。

## Q-selection N=4

```bash
python scripts/run_smolvla_libero_sweep.py \
  --states 0-49 --seeds 2001 --task-id 7 \
  --max-steps 240 --action-steps 5 \
  --model-path checkpoints/smolvla_libero_task0/public_recipe_20k/checkpoint-final/pretrained_model \
  --critic-checkpoint checkpoints/qvgm_critic/task7_qvgm_paper_h5_rlt2048_calql_a005_n005_v1/checkpoint-final.pt \
  --feature-extractor-checkpoint data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/feature_extractor.pt \
  --critic-mode selection --selection-candidates 4 \
  --output-dir outputs/phase_19_q_selection/task7_n4_seed2001
```

## Q-guidance

```bash
python scripts/run_smolvla_libero_sweep.py \
  --states 0-49 --seeds 2001 --task-id 7 \
  --max-steps 240 --action-steps 5 \
  --model-path checkpoints/smolvla_libero_task0/public_recipe_20k/checkpoint-final/pretrained_model \
  --critic-checkpoint checkpoints/qvgm_critic/task7_qvgm_paper_h5_rlt2048_calql_a005_n005_v1/checkpoint-final.pt \
  --feature-extractor-checkpoint data/qvgm_buffers/task7_qvgm_paper_h5_rlt2048_v1/feature_extractor.pt \
  --critic-mode guidance --guidance-steps 5 \
  --guidance-step-size 0.005 --guidance-max-delta 0.02 \
  --guidance-max-gradient-norm 1.0 \
  --output-dir outputs/phase_17/final_paired_seed2001/guided_a005_n005_s5_lr0005_d002
```

## Q-VGM 训练与 critic-free 评测

```bash
python scripts/train_qvgm_residual_velocity.py \
  --config configs/experiments/task7_qvgm_residual_velocity.yaml

python scripts/run_smolvla_libero_sweep.py \
  --states 0-49 --seeds 2001 --task-id 7 \
  --action-steps 5 --max-steps 240 \
  --model-path checkpoints/qvgm_policy/task7_residual_velocity_v1/checkpoint-000500/pretrained_model \
  --output-dir outputs/phase_18_qvgm_residual/checkpoint_000500_seed2001
```

Q-VGM 评测命令没有 critic 或 feature-extractor 参数，这是确认部署为 critic-free 的关键检查。

## 验证

```bash
pytest -q
git diff --check
```

为避免覆盖已完成结果，复现实验时建议使用新的 `output_dir`，然后用对应 summarize 脚本生成 paired summary。
