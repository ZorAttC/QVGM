# Task 7 complete Q-VGM residual velocity matching

## Outcome

The complete offline Q-VGM policy update is implemented and exercised on
LIBERO Spatial task 7.  Unlike the Phase 17 test-time baseline, the selected
policy does not load the RLT extractor or critic during inference.

The paired 50-reset-state result at flow seed 2001 is:

| Method | Critic at inference | Success |
|---|:---:|---:|
| Frozen SFT base | no | 39/50 (78%) |
| Test-time Q guidance | yes | 40/50 (80%) |
| Q-VGM residual policy, step 500 | no | 41/50 (82%) |
| Q-VGM residual policy, step 1000 | no | 38/50 (76%) |

For the selected step-500 policy, the paired changes versus SFT are
fail-to-success on reset states 2, 3, and 15, and success-to-fail on state 4.
The net difference is +4 percentage points.  Its paired bootstrap 95% interval
is [-4 pp, +12 pp] and exact two-sided McNemar p is 0.625, so this is a positive
point estimate rather than statistical proof of improvement.

Step 1000 fell below base performance.  The selected checkpoint is therefore
step 500, not the latest training state.  The longer run was stopped after
step 2060 once full-state evaluation had established the over-training trend.

## Fixed data and model inputs

- Fixed rollout buffer: 189 pure-SFT episodes, 31,903 transitions, all 50 reset
  states, 129 successful and 60 unsuccessful episodes.
- Policy observation cache: current agent-view RGB, wrist RGB, proprioception,
  and task text for every transition.
- Critic state: the previously validated frozen 2048D learned RLT feature plus
  8D proprioception.
- Critic: the selected five-head H=5 x 7 Cal-QL ensemble from Phase 17.
- Trainable policy portion: 99,849,312 of 450,046,220 parameters.  Only the
  action expert transformer, action projections, and time MLP are trainable;
  VLM, vision encoder, state projection, RLT, base policy, and critic are frozen.

The observation cache construction validates that every raw state is exactly
equal to the corresponding critic-cache proprio row.  The resulting cache has
31,903 rows and occupies approximately 12 GiB in uint8/mmap-friendly form.

## Residual velocity algorithm

SmolVLA uses

```text
x_t = t * noise + (1 - t) * A
v_base = noise - A
```

At every one of its ten Euler denoising steps, training performs:

1. Detach the current denoising state `x_t`.
2. Evaluate the trainable policy velocity locally at `(x_t, t)`.
3. Use the frozen SFT teacher to look forward to
   `A_base = x_t - t * v_base`.
4. Convert the first 5 x 7 clean actions from SmolVLA z-score coordinates into
   executable LIBERO coordinates, clamp to `[-1, 1]`, and apply five steps of
   projected ensemble-mean Q ascent.
5. Keep the best candidate per sample, explicitly including the unmodified
   bounded base candidate.
6. Convert the improved action back to SmolVLA coordinates and form
   `h_eff = (A_base - A_improved) / t`.
7. Minimize
   `mean_t (1 - t)^p ||(v_theta - v_base) - stopgrad(h_eff)||^2`, with `p=1`.
8. Advance the trajectory using the detached current velocity.

Consequently gradients do not pass through the denoising chain, frozen SFT
teacher, RLT features, critic, Q ascent, or target.  Only the local action
expert velocity receives gradients.

The selected Q operator is the held-out-safe Phase 17 setting:

```text
ascent steps:        5
step size:           0.005
max action delta:    0.02
max gradient norm:   1.0
optimized action:    first 5 steps x 7 dimensions
```

## Training and checkpoint selection

- Effective batch size: 8.
- BF16 action expert, FP32 critic/action-gradient path.
- AdamW, peak learning rate `1e-5`, 250-step warmup.
- Cosine schedule horizon: 5,000 steps; the selected early stop does not
  artificially compress cosine decay into 500 steps.
- Step-500 measured peak VRAM: about 6.85 GiB.
- Resume was tested from step 500 to step 501, including optimizer, scheduler,
  data-sampling generator, and CPU/CUDA/NumPy/Python RNG states.

Selected inference checkpoint:

```text
checkpoints/qvgm_policy/task7_residual_velocity_v1/checkpoint-000500/pretrained_model
```

Model SHA-256:

```text
938c89a0834006b75d593cbbbd451279e924357b20d3df44f952affd06f49557
```

The standard critic-free evaluator command is:

```bash
python scripts/run_smolvla_libero_sweep.py \
  --states 0-49 --seeds 2001 --task-id 7 \
  --action-steps 5 --max-steps 240 \
  --model-path checkpoints/qvgm_policy/task7_residual_velocity_v1/checkpoint-000500/pretrained_model \
  --output-dir outputs/phase_18_qvgm_residual/checkpoint_000500_seed2001
```

No `--critic-checkpoint` or `--feature-extractor-checkpoint` argument is used.

## Verification artifacts

- Step-500 paired matrix and statistics:
  `outputs/phase_18_qvgm_residual/checkpoint_000500_paired_summary.json`
- Step-1000 over-training control:
  `outputs/phase_18_qvgm_residual/checkpoint_001000_paired_summary.json`
- Human-readable 50-state table:
  `reports/phase_18_task7_qvgm_residual_checkpoint500.md`
- Machine-readable checkpoint selection:
  `checkpoints/qvgm_policy/task7_residual_velocity_v1/selection.json`

All 50 selected-policy rollouts produced finite actions.  The exported policy
was independently reloaded and sampled without constructing a critic.  The
project test suite contains 47 tests after this phase.
