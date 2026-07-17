# Phase 14: task 7 diverse critic training and guidance gate

## Scope and leakage controls

- Policy: `checkpoints/smolvla_libero_task0/public_recipe_20k/checkpoint-final/pretrained_model`
- Task: LIBERO-Spatial task 7, `pick up the black bowl on the stove and place it on the plate`
- Critic dataset: 156 episodes, 26,760 transitions, reset states 0--39
- External closed-loop test states: 40--49; none are present in the critic cache
- Internal validation states: `9,18,31,32,34,37,38,39`
- Training states: states 0--39 excluding the eight internal validation states
- Split unit: reset state, so all repeats and perturbation levels for one state stay on the same side

The split contains 20,089 training transitions and 6,671 validation transitions. The
validation set includes successful trajectories, failed trajectories, and outcome-flip
states.

## Training results

### Monte-Carlo critic

Checkpoint: `checkpoints/qvgm_critic/task7_diverse_mc_v1/checkpoint-final.pt`

- 5,000 optimization steps, batch 256, learning rate 3e-4
- Validation MSE: 0.04352
- Conservative Q(success): 0.49427
- Conservative Q(failure): 0.11708
- Q(dataset): 0.25001
- Q(random): 0.16357
- Action gradient norm: 0.00715; all gradients finite

### TD reference critic

Checkpoint: `checkpoints/qvgm_critic/task7_diverse_td_ref_v1/checkpoint-final.pt`

- Warm-started from MC, 2,000 steps, batch 256, learning rate 1e-4
- H-step next action source: frozen policy reference chunk
- Polyak coefficient: 0.005
- Validation TD loss: 0.00673
- Q(success): 0.43261
- Q(failure): 0.06268
- Q(dataset): 0.19305
- Q(random): 0.13584

### Cal-QL critic

Checkpoint: `checkpoints/qvgm_critic/task7_diverse_td_ref_calql_a001_v1/checkpoint-final.pt`

- Warm-started from TD reference, 2,000 steps
- Cal-QL alpha: 0.01, 10 random actions, MC-return calibration floor
- Validation TD loss: 0.00603
- Q(success): 0.44181
- Q(failure): 0.07351
- Q(dataset): 0.20331
- Q(random): -0.07665
- Action gradient norm: 0.00531; all gradients finite

The critic therefore passes value fitting, TD stability, success/failure ranking, and
offline conservative calibration checks.

## Offline Q-ascent checks

The deployment-aligned safe setting optimizes only action step 0 and only the first six
action dimensions. The gripper dimension is frozen because collection did not perturb it.

- Ascent steps: 10
- Step size: 0.02
- Maximum delta: 0.05
- Validation transitions: 6,671
- Improved-Q fraction: 100%
- Mean predicted Q improvement: 0.00633
- Mean absolute action delta: 0.00154
- Maximum absolute action delta: 0.05
- All outputs finite

Metrics: `outputs/phase_14/task7_diverse_calql_offline_guidance_safe.json`

## External closed-loop gate

All runs use seed 0, one executed action per replan, and task-local reset state 40. State
40 was excluded from all critic collection, cache construction, and training.

| Variant | Guidance | Result | Steps | Mean action delta |
|---|---:|---:|---:|---:|
| Paired base recheck | none | success | 172 | 0 |
| Cal-QL, original trust region | 20 x 0.05, max delta 0.2 | failure | 240 | 0.00595 |
| Cal-QL, safe + gripper frozen | 10 x 0.02, max delta 0.05 | failure | 240 | 0.00111 |

The paired base result exactly reproduces the earlier successful state-40 rollout. Both
guided variants fail even though the critic reports positive Q improvement. Thus the
offline Q gradient is not a reliable local policy-improvement direction yet.

## Gate decision

The policy-improvement gate **fails**. Per protocol, evaluation was not expanded to state
41 or all states 40--49, and no guided-policy distillation was started. The additional
episodes fixed gross value ranking and TD stability, but did not establish causal local
action gradients.

The next data iteration should collect paired, locally symmetric perturbations around the
same `(state, policy action)` with explicit positive/negative perturbation directions and
enough repeats to estimate directional effects. Gripper perturbations should either be
collected deliberately or remain permanently excluded from guidance. A ranking or
advantage-difference objective on paired perturbations is better aligned with action ascent
than episode-level return regression alone.
