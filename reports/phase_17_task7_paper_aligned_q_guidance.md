# Task 7 paired H=5 Q-guidance evaluation

## Scope and reproduction status

This phase completes the paper-aligned **test-time Q-guidance baseline** from
the Q-VGM experimental setup. It is not the full Q-VGM residual velocity-matching
policy update: the SmolVLA checkpoint remains frozen and the critic is used at
deployment to refine each sampled clean action chunk.

The five requested alignment items are now implemented and exercised:

1. The H=5 Bellman target bootstraps from the fixed dataset's next executed
   action chunk.
2. TD continuation, action ranking, keep-best selection, and action gradients
   use the five-head ensemble mean.
3. Critic training, guidance, and closed-loop execution all use a complete
   5×7 action chunk. Both the resumable sweep and single-episode runner execute
   five actions before replanning and handle termination inside the chunk.
4. The learned 2048D RLT encoder reached held-out reconstruction cosine
   `0.955725` over all 10,550 validation observations, above the paper's `>0.95`
   threshold.
5. Base and guided policies were evaluated as 50 paired rollouts over task 7
   reset states 0–49 with a fresh evaluation seed.

## Fixed offline data and critic

- Fixed pure-SFT rollouts: 189 episodes, 31,903 transitions, 129 successes and
  60 failures, covering all 50 reset states.
- Environment action perturbation probability: `0.0`; actual perturbed action
  steps: `0`. OOD candidates are sampled only inside the Cal-QL loss.
- RLT state: 2048 dimensions; proprio projection: 256 dimensions; joint state:
  2304 dimensions with LayerNorm.
- Critic: five heads, hidden dimensions `1024→512`, H=5×7 action injected at
  every layer.
- TD validation loss before Cal-QL: `0.008124`, with finite nonzero action
  gradients and correct success/failure and dataset/random ordering.
- Cal-QL grid: α `{0.03,0.05,0.07}` × local noise `{0.03,0.05,0.10}`. All nine
  critics passed the declared TD/value/gradient gates.

The original 72-setting guidance grid (5/10 ascent steps, step size 0.01/0.02,
max delta 0.02/0.05) passed finite, keep-best, and max-delta checks, but every
setting exceeded the predeclared `+0.005` action-saturation gate. The gate was
not relaxed. A safety extension at step size `0.005` evaluated another 36
settings; 12 passed. The selected configuration was:

```text
Cal-QL α:           0.05
local action noise: 0.05
ascent steps:       5
step size:          0.005
max delta:          0.02
optimized chunk:    5 steps × 7 action dimensions
```

On the held-out offline episodes it produced mean predicted ΔQ `+0.000731`,
mean |ΔA| `0.000460`, and saturation increase `+0.003643`.

## Paired closed-loop result

- Protocol: 50 reset states, one base and one guided rollout per state, seed 2001.
- Base: 39/50 (78.0%).
- Guided: 40/50 (80.0%).
- Paired difference: +2.0%; 95% paired bootstrap CI [-4.0%, +8.0%].
- Fail→success: [2, 3]; success→fail: [24].
- Exact two-sided McNemar p=1.
- Mean predicted ΔQ=0.00054867; mean |ΔA|=0.000421918.

The point estimate satisfies the held-out gate that guided success must not be
below base (`80% > 78%`). It does **not** establish a statistically significant
improvement: there are only three discordant pairs, McNemar `p=1.0`, and the
paired bootstrap interval includes both modest degradation and improvement.
The defensible conclusion is therefore that this paper-aligned test-time
guidance run preserved base performance and showed a small positive point
estimate, not that Q-guidance has been proven superior on this single task.

| State | Base | Guided | Base steps | Guided steps | Predicted ΔQ | Mean |ΔA| |
|---:|:---:|:---:|---:|---:|---:|---:|
| 0 | ✓ | ✓ | 161 | 169 | 0.000936 | 0.000613 |
| 1 | ✓ | ✓ | 124 | 125 | 0.000201 | 0.000291 |
| 2 | ✗ | ✓ | 240 | 117 | 0.000601 | 0.000478 |
| 3 | ✗ | ✓ | 240 | 185 | 0.001329 | 0.000664 |
| 4 | ✓ | ✓ | 116 | 115 | 0.000527 | 0.000443 |
| 5 | ✓ | ✓ | 117 | 116 | 0.000398 | 0.000390 |
| 6 | ✓ | ✓ | 117 | 117 | 0.000219 | 0.000298 |
| 7 | ✓ | ✓ | 152 | 160 | 0.000714 | 0.000542 |
| 8 | ✓ | ✓ | 117 | 118 | 0.000205 | 0.000294 |
| 9 | ✗ | ✗ | 240 | 240 | 0.000757 | 0.000426 |
| 10 | ✗ | ✗ | 240 | 240 | 0.001595 | 0.000724 |
| 11 | ✓ | ✓ | 118 | 117 | 0.000689 | 0.000528 |
| 12 | ✓ | ✓ | 113 | 113 | 0.000257 | 0.000326 |
| 13 | ✗ | ✗ | 240 | 240 | 0.000093 | 0.000164 |
| 14 | ✓ | ✓ | 115 | 115 | 0.000351 | 0.000344 |
| 15 | ✗ | ✗ | 240 | 240 | 0.000104 | 0.000168 |
| 16 | ✓ | ✓ | 118 | 116 | 0.000407 | 0.000399 |
| 17 | ✗ | ✗ | 240 | 240 | 0.001472 | 0.000665 |
| 18 | ✓ | ✓ | 198 | 198 | 0.000794 | 0.000574 |
| 19 | ✓ | ✓ | 127 | 122 | 0.000219 | 0.000298 |
| 20 | ✓ | ✓ | 121 | 121 | 0.000225 | 0.000304 |
| 21 | ✓ | ✓ | 119 | 118 | 0.000190 | 0.000278 |
| 22 | ✓ | ✓ | 119 | 120 | 0.000220 | 0.000303 |
| 23 | ✓ | ✓ | 124 | 125 | 0.000893 | 0.000592 |
| 24 | ✓ | ✗ | 175 | 240 | 0.001062 | 0.000584 |
| 25 | ✓ | ✓ | 115 | 113 | 0.000307 | 0.000349 |
| 26 | ✓ | ✓ | 115 | 115 | 0.000438 | 0.000404 |
| 27 | ✓ | ✓ | 122 | 122 | 0.001209 | 0.000668 |
| 28 | ✓ | ✓ | 119 | 121 | 0.000539 | 0.000467 |
| 29 | ✓ | ✓ | 110 | 111 | 0.000589 | 0.000466 |
| 30 | ✓ | ✓ | 115 | 114 | 0.000334 | 0.000354 |
| 31 | ✓ | ✓ | 118 | 116 | 0.002066 | 0.000861 |
| 32 | ✓ | ✓ | 121 | 121 | 0.000226 | 0.000307 |
| 33 | ✓ | ✓ | 153 | 158 | 0.000381 | 0.000394 |
| 34 | ✓ | ✓ | 118 | 117 | 0.000355 | 0.000383 |
| 35 | ✓ | ✓ | 117 | 117 | 0.000320 | 0.000361 |
| 36 | ✓ | ✓ | 177 | 156 | 0.000401 | 0.000408 |
| 37 | ✓ | ✓ | 119 | 120 | 0.000512 | 0.000416 |
| 38 | ✓ | ✓ | 114 | 114 | 0.000277 | 0.000333 |
| 39 | ✗ | ✗ | 240 | 240 | 0.000732 | 0.000468 |
| 40 | ✓ | ✓ | 115 | 116 | 0.000630 | 0.000492 |
| 41 | ✗ | ✗ | 240 | 240 | 0.000086 | 0.000167 |
| 42 | ✗ | ✗ | 240 | 240 | 0.000094 | 0.000160 |
| 43 | ✓ | ✓ | 117 | 117 | 0.000293 | 0.000327 |
| 44 | ✓ | ✓ | 117 | 117 | 0.000608 | 0.000482 |
| 45 | ✓ | ✓ | 117 | 115 | 0.000387 | 0.000384 |
| 46 | ✓ | ✓ | 117 | 117 | 0.000498 | 0.000435 |
| 47 | ✓ | ✓ | 117 | 117 | 0.000258 | 0.000322 |
| 48 | ✓ | ✓ | 114 | 115 | 0.000387 | 0.000412 |
| 49 | ✗ | ✗ | 240 | 240 | 0.001048 | 0.000585 |
