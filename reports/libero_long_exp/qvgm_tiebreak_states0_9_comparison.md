# Q-VGM checkpoint paired gate comparison

All rows use the same tasks, reset states, seed, SFT baseline, and 5 actions/replan.
The primary ranking is observed closed-loop successes; latest is not a tiebreaker.

| Checkpoint | Success | Paired diff | F→S | S→F | Bootstrap 95% CI | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| step000500 | 55/100 (55.0%) | +3.0% | 8 | 5 | [-4.0%, +10.0%] | 0.5811 |
| step001000 | 55/100 (55.0%) | +3.0% | 12 | 9 | [-6.0%, +12.0%] | 0.6636 |
| final | 52/100 (52.0%) | +0.0% | 7 | 7 | [-7.0%, +7.0%] | 1 |

Highest point estimate: 55/100, checkpoint(s): step000500, step001000.
Unique recommendation for 10×50: none (tie; gather more evidence).
