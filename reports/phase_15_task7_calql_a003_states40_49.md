# Phase 15: Cal-QL α=0.03 on held-out task-7 states 40--49

## Protocol

- Task: LIBERO-Spatial task 7
- Reset states: task-local 40--49 (global IDs 390--399)
- These states were excluded from critic collection, feature cache, and training
- Flow seed: 0
- One executed action per replan
- Maximum episode length: 240 steps
- Base: frozen local SmolVLA 20k checkpoint
- Guided critic: `task7_diverse_td_ref_calql_a003_v1`
- Guidance: 10 ascent steps, step size 0.02, max delta 0.05
- Only action chunk step 0 and action dimensions 0--5 are optimized; gripper is frozen

The Base column uses the existing complete standard task-7 evaluation under the same
checkpoint, seed, reset states, and action/replan protocol. State 40 was also rerun in
Phase 14 and exactly reproduced its Base success at 172 steps.

## Per-state results

| State | Base | Base steps | Cal-QL α=0.03 | Guided steps | Paired change | Mean predicted ΔQ | Mean abs action Δ |
|---:|---:|---:|---:|---:|---|---:|---:|
| 40 | success | 172 | success | 132 | retained, 40 faster | 0.00313 | 0.00127 |
| 41 | failure | 240 | success | 96 | **failure → success** | 0.01387 | 0.00240 |
| 42 | success | 131 | success | 117 | retained, 14 faster | 0.00469 | 0.00152 |
| 43 | success | 173 | failure | 240 | **success → failure** | 0.00459 | 0.00179 |
| 44 | success | 139 | success | 117 | retained, 22 faster | 0.00436 | 0.00127 |
| 45 | success | 127 | success | 116 | retained, 11 faster | 0.00204 | 0.00102 |
| 46 | success | 121 | failure | 240 | **success → failure** | 0.00411 | 0.00130 |
| 47 | success | 124 | success | 125 | retained, 1 slower | 0.00168 | 0.00092 |
| 48 | success | 119 | success | 120 | retained, 1 slower | 0.00234 | 0.00108 |
| 49 | success | 240 | failure | 240 | **success → failure** | 0.00645 | 0.00207 |

## Aggregate result

- Base: **9/10 = 90%**
- Cal-QL α=0.03 guidance: **7/10 = 70%**
- Paired success-rate difference: **-20 percentage points**
- Failure → success: 1 state (41)
- Success → failure: 3 states (43, 46, 49)
- Success retained: 6 states
- Failure retained: 0 states
- Mean predicted Q improvement: 0.00473
- Mean absolute action delta: 0.00146

Among the six states successful under both variants, mean completion length changes from
135.3 Base steps to 121.2 guided steps. Thus guidance sometimes produces substantially
faster successful behavior, but this benefit is outweighed by three success regressions.

## Interpretation

Increasing Cal-QL alpha from 0.01 to 0.03 successfully widened the offline separation
between dataset and random actions and fixed the previously failing guided rollout on
state 40. It also converted the only Base failure, state 41, into a fast success. However,
it did not make guidance uniformly safe: states 43, 46, and 49 regressed despite positive
critic-predicted Q improvement and very small action changes.

Therefore the held-out gate still fails: **real guided success is below Base success**.
This ten-state, one-seed result is an external-state coverage test, not a statistically
precise multi-seed success-rate estimate. The four discordant pairs (one improvement and
three regressions) are too few for a strong significance claim, but they are sufficient to
show that this guidance configuration is not safe for unconditional deployment.

The raw guided rollout metrics are under:

`outputs/phase_15/task7_states40_49_calql_a003_safe/reset_40` through `reset_49`.
