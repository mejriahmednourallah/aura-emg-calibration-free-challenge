# fine18c — 18 draws, dense crops, ridge a=1.0/3.0

| | |
|---|---|
| public macro-F1 | **0.81812** |
| CV macro-F1 | 0.7469 |
| submission rows | 348 |
| sha256 | `5894a062e3c4befb1fa5138fdccc22f56fd0527d52f3e6e2abac265440d24feb` |

Dense 0.10 s crop cache (14,356 distinct windows) sampled as 18 draws, one crop per guided run each draw. RBF kernel ridge, alpha 1.0/3.0, gamma in {0.5, 1.0}, per-file MMD source weights, both normalisation views averaged, per-file probability smoothing. This is the branch that produced the score quoted in the repository README.
