# LIBERO suite paired SFT versus Q-VGM

- Protocol: 10 tasks × 10 reset states, seed 2001, 5 actions/replan.
- SFT: 52/100 (52.0%), Wilson 95% CI [42.3%, 61.5%].
- Q-VGM: 55/100 (55.0%), Wilson 95% CI [45.2%, 64.4%].
- Paired difference: +3.0%; bootstrap 95% CI [-6.0%, +12.0%].
- Failure→success: 12; success→failure: 9; exact two-sided McNemar p=0.663624.
- All recorded actions are finite.

| Task | Episodes | SFT | Q-VGM | Difference |
|---:|---:|---:|---:|---:|
| 0 | 10 | 4 | 4 | +0.0% |
| 1 | 10 | 5 | 6 | +10.0% |
| 2 | 10 | 8 | 6 | -20.0% |
| 3 | 10 | 10 | 9 | -10.0% |
| 4 | 10 | 4 | 3 | -10.0% |
| 5 | 10 | 9 | 9 | +0.0% |
| 6 | 10 | 6 | 5 | -10.0% |
| 7 | 10 | 1 | 4 | +30.0% |
| 8 | 10 | 3 | 5 | +20.0% |
| 9 | 10 | 2 | 4 | +20.0% |
