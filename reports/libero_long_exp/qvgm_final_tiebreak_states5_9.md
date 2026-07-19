# LIBERO suite paired SFT versus Q-VGM

- Protocol: 10 tasks × 5 reset states, seed 2001, 5 actions/replan.
- SFT: 27/50 (54.0%), Wilson 95% CI [40.4%, 67.0%].
- Q-VGM: 26/50 (52.0%), Wilson 95% CI [38.5%, 65.2%].
- Paired difference: -2.0%; bootstrap 95% CI [-10.0%, +6.0%].
- Failure→success: 2; success→failure: 3; exact two-sided McNemar p=1.
- All recorded actions are finite.

| Task | Episodes | SFT | Q-VGM | Difference |
|---:|---:|---:|---:|---:|
| 0 | 5 | 2 | 2 | +0.0% |
| 1 | 5 | 3 | 3 | +0.0% |
| 2 | 5 | 5 | 4 | -20.0% |
| 3 | 5 | 5 | 5 | +0.0% |
| 4 | 5 | 2 | 2 | +0.0% |
| 5 | 5 | 5 | 5 | +0.0% |
| 6 | 5 | 3 | 3 | +0.0% |
| 7 | 5 | 0 | 0 | +0.0% |
| 8 | 5 | 1 | 1 | +0.0% |
| 9 | 5 | 1 | 1 | +0.0% |
