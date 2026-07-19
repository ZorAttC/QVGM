# LIBERO suite paired SFT versus Q-VGM

- Protocol: 10 tasks × 10 reset states, seed 2001, 5 actions/replan.
- SFT: 52/100 (52.0%), Wilson 95% CI [42.3%, 61.5%].
- Q-VGM: 52/100 (52.0%), Wilson 95% CI [42.3%, 61.5%].
- Paired difference: +0.0%; bootstrap 95% CI [-7.0%, +7.0%].
- Failure→success: 7; success→failure: 7; exact two-sided McNemar p=1.
- All recorded actions are finite.

| Task | Episodes | SFT | Q-VGM | Difference |
|---:|---:|---:|---:|---:|
| 0 | 10 | 4 | 4 | +0.0% |
| 1 | 10 | 5 | 6 | +10.0% |
| 2 | 10 | 8 | 7 | -10.0% |
| 3 | 10 | 10 | 9 | -10.0% |
| 4 | 10 | 4 | 4 | +0.0% |
| 5 | 10 | 9 | 9 | +0.0% |
| 6 | 10 | 6 | 5 | -10.0% |
| 7 | 10 | 1 | 2 | +10.0% |
| 8 | 10 | 3 | 2 | -10.0% |
| 9 | 10 | 2 | 4 | +20.0% |
