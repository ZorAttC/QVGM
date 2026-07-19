# Q-VGM checkpoint paired gate comparison

All rows use the same tasks, reset states, seed, SFT baseline, and 5 actions/replan.
The primary ranking is observed closed-loop successes; latest is not a tiebreaker.

| Checkpoint | Success | Paired diff | F→S | S→F | Bootstrap 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| checkpoint-500 | 26/50 (52.0%) | +2.0% | 4 | 3 | [-8.0%, +12.0%] | 1 |
| checkpoint-1000 | 26/50 (52.0%) | +2.0% | 6 | 5 | [-10.0%, +14.0%] | 1 |
| checkpoint-1500 | 24/50 (48.0%) | -2.0% | 4 | 5 | [-14.0%, +10.0%] | 1 |
| final | 26/50 (52.0%) | +2.0% | 5 | 4 | [-10.0%, +14.0%] | 1 |

Highest point estimate: 26/50, checkpoint(s): checkpoint-500, checkpoint-1000, final.
Unique recommendation for 10×50: none (tie; gather more evidence).
