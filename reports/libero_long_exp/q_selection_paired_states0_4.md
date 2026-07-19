# LIBERO suite paired SFT versus Q-selection

- Protocol: 10 tasks × 5 reset states, seed 2001, 5 actions/replan.
- SFT: 25/50 (50.0%), Wilson 95% CI [36.6%, 63.4%].
- Q-selection: 28/50 (56.0%), Wilson 95% CI [42.3%, 68.8%].
- Paired difference: +6.0%; bootstrap 95% CI [-10.0%, +22.0%].
- Failure→success: 10; success→failure: 7; exact two-sided McNemar p=0.629059.
- All recorded actions are finite.

| Task | Episodes | SFT | Q-selection | Difference |
|---:|---:|---:|---:|---:|
| 0 | 5 | 2 | 3 | +20.0% |
| 1 | 5 | 2 | 3 | +20.0% |
| 2 | 5 | 3 | 4 | +20.0% |
| 3 | 5 | 5 | 4 | -20.0% |
| 4 | 5 | 2 | 3 | +20.0% |
| 5 | 5 | 4 | 5 | +20.0% |
| 6 | 5 | 3 | 1 | -40.0% |
| 7 | 5 | 1 | 1 | +0.0% |
| 8 | 5 | 2 | 0 | -40.0% |
| 9 | 5 | 1 | 4 | +60.0% |
