# LIBERO suite paired SFT versus Q-guidance

- Protocol: 10 tasks × 5 reset states, seed 2001, 5 actions/replan.
- SFT: 25/50 (50.0%), Wilson 95% CI [36.6%, 63.4%].
- Q-guidance: 29/50 (58.0%), Wilson 95% CI [44.2%, 70.6%].
- Paired difference: +8.0%; bootstrap 95% CI [-4.0%, +20.0%].
- Failure→success: 7; success→failure: 3; exact two-sided McNemar p=0.34375.
- All recorded actions are finite.

| Task | Episodes | SFT | Q-guidance | Difference |
|---:|---:|---:|---:|---:|
| 0 | 5 | 2 | 3 | +20.0% |
| 1 | 5 | 2 | 3 | +20.0% |
| 2 | 5 | 3 | 5 | +40.0% |
| 3 | 5 | 5 | 5 | +0.0% |
| 4 | 5 | 2 | 2 | +0.0% |
| 5 | 5 | 4 | 3 | -20.0% |
| 6 | 5 | 3 | 2 | -20.0% |
| 7 | 5 | 1 | 2 | +20.0% |
| 8 | 5 | 2 | 1 | -20.0% |
| 9 | 5 | 1 | 3 | +40.0% |
