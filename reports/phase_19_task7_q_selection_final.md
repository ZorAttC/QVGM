# Task 7 test-time Q-selection baseline

## Implementation

The paper's test-time Q-selection baseline is implemented using the same
frozen SFT checkpoint, learned RLT extractor, H=5 Cal-QL critic, action space,
and five-head ensemble-mean aggregation as the test-time Q-guidance baseline.

At every replan:

1. Independently sample `N` complete action chunks from the frozen SmolVLA.
2. Clamp the first `5 x 7` executable actions to LIBERO's `[-1, 1]` range.
3. Score every candidate with the five-head critic and take the arithmetic
   ensemble mean.
4. Execute the unmodified argmax candidate's first five actions.

There is no action gradient, projected ascent, policy update, or critic use
outside candidate ranking.  The exact sampled chunk is returned unchanged.

The paper source says only that multiple chunks are sampled and re-ranked; it
does not specify the candidate count.  Candidate count is therefore an
explicit CLI parameter.  We evaluated `N in {4, 8, 16}` over the same complete
50-state paired protocol and use N=4 as the local default.

## Task 7 result

All evaluations use reset states 0-49 once each, flow seed 2001, H=5 execution,
and a 240-step limit.

| Method | Candidates | Predicted ΔQ over candidate 0 | Success |
|---|---:|---:|---:|
| Frozen SFT | 1 | - | 39/50 (78%) |
| Test-time Q selection | 4 | +0.001398 | 41/50 (82%) |
| Test-time Q selection | 8 | +0.002155 | 39/50 (78%) |
| Test-time Q selection | 16 | +0.002710 | 36/50 (72%) |
| Test-time Q guidance | gradient ascent | +0.000549 | 40/50 (80%) |
| Q-VGM residual policy | no test-time critic | - | 41/50 (82%) |

For N=4, the paired changes relative to the single-sample SFT evaluation are:

- fail-to-success: reset states 2 and 3;
- success-to-fail: none;
- paired difference: +4 percentage points;
- paired bootstrap 95% percentile interval: [0 pp, +10 pp];
- exact two-sided McNemar p: 0.5.

This is a favorable point estimate, not statistical proof.  Only two pairs are
discordant.

## Candidate-count finding

The critic's predicted improvement grows monotonically with candidate count,
but environment success does not.  N=16 has the largest predicted Q gain and
the worst success rate.  This is consistent with critic mis-ranking or the
optimizer's curse: searching more policy samples increasingly finds actions
that exploit critic approximation error.

This also explains why test-time selection should report candidate count and
why an arbitrarily large N is not a fair or safe default.  N=4 is selected by
the declared complete-state protocol; N=8 and N=16 remain reported rather than
being discarded.

## Reproduction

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

Artifacts:

- `outputs/phase_19_q_selection/task7_n4_paired_summary.json`
- `outputs/phase_19_q_selection/task7_n8_paired_summary.json`
- `outputs/phase_19_q_selection/task7_n16_paired_summary.json`
- `reports/phase_19_task7_q_selection_n4.md`
- `reports/phase_19_task7_q_selection_n8.md`
- `reports/phase_19_task7_q_selection_n16.md`

Every rollout at all three candidate counts produced finite actions.
