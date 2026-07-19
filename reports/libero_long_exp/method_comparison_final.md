# LIBERO-Long final method comparison

All suite rows use 10 tasks × 50 reset states, seed 2001, 5 actions/replan, and finite executed actions.

| Method | Success | Wilson 95% CI |
|---|---:|---:|
| Q-selection N=4 | 246/500 (49.2%) | [44.8%, 53.6%] |
| Q-guidance | 297/500 (59.4%) | [55.0%, 63.6%] |
| Q-VGM (step000500) | 276/500 (55.2%) | [50.8%, 59.5%] |
| Q-VGM (step001000) | 269/500 (53.8%) | [49.4%, 58.1%] |

## Strict paired SFT subsets

There is no 500-episode SFT sweep. The following effect estimates use only the reset states explicitly shared with the SFT baseline.

| Method | States/task | SFT | Method | Diff | Bootstrap 95% CI | F→S / S→F | McNemar p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q-selection N=4 | 0–4 | 25/50 | 28/50 | +6.0% | [-10.0%, +22.0%] | 10 / 7 | 0.6291 |
| Q-guidance | 0–4 | 25/50 | 29/50 | +8.0% | [-4.0%, +20.0%] | 7 / 3 | 0.3438 |
| Q-VGM (step000500) | 0–9 | 52/100 | 55/100 | +3.0% | [-4.0%, +10.0%] | 8 / 5 | 0.5811 |
| Q-VGM (step001000) | 0–9 | 52/100 | 55/100 | +3.0% | [-6.0%, +12.0%] | 12 / 9 | 0.6636 |
