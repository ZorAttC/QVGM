# LIBERO suite paired SFT versus Q-VGM

- Protocol: 10 tasks × 5 reset states, seed 2001, 5 actions/replan.
- SFT: 27/50 (54.0%), Wilson 95% CI [40.4%, 67.0%].
- Q-VGM: 29/50 (58.0%), Wilson 95% CI [44.2%, 70.6%].
- Paired difference: +4.0%; bootstrap 95% CI [-8.0%, +16.0%].
- Failure→success: 6; success→failure: 4; exact two-sided McNemar p=0.753906.
- All recorded actions are finite.

| Task | Episodes | SFT | Q-VGM | Difference |
|---:|---:|---:|---:|---:|
| 0 | 5 | 2 | 1 | -20.0% |
| 1 | 5 | 3 | 4 | +20.0% |
| 2 | 5 | 5 | 4 | -20.0% |
| 3 | 5 | 5 | 5 | +0.0% |
| 4 | 5 | 2 | 2 | +0.0% |
| 5 | 5 | 5 | 5 | +0.0% |
| 6 | 5 | 3 | 3 | +0.0% |
| 7 | 5 | 0 | 2 | +40.0% |
| 8 | 5 | 1 | 2 | +20.0% |
| 9 | 5 | 1 | 1 | +0.0% |
