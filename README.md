# Aura: Calibration-Free EMG Challenge — reproducible submission code

Competition: **[Aura: Calibration-Free EMG Challenge](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg)** (PiEEG)
Task: 6-class hand-gesture decoding (`rest, fist, open, pinch, point, thumb-up`) from 8-channel sEMG + 6-axis IMU, single 1.4 s windows, no per-user calibration.
Metric: **macro-F1**.

**Best public score: 0.81812** · final rank **146 / 458** · deadline 2026-12-01 00:00 UTC.

---

## Branches

Each branch holds one submitted model: the kernel code that produced it, the exact submission file, and a model card.

| Branch | Public macro-F1 | CV (macro-F1) | What it is |
|---|---|---|---|
| [`fine18c`](../../tree/fine18c) | **0.81812** | 0.7469 | 18 draws on the dense 0.10 s cache, ridge α 1.0/3.0, two views, per-file smoothing |
| [`smoothvar`](../../tree/smoothvar) | **0.81812** | — | smoother variant; **byte-identical submission** to `fine18c` (sha256 `5894a062…`) |
| [`seta-k6-12`](../../tree/seta-k6-12) | 0.81488 | 0.7180 | 12 draws × 2 views on the standard 0.35 s crops |
| [`stdreg`](../../tree/stdreg) | 0.81123 | 0.7237 | standard crops with the α 1.0/3.0 regularisation carried over (19 rows differ from `fine18c`) |

`fine18c` and `smoothvar` score identically because they emit the same 348 predictions — two independent configurations converging on one answer. That saturation is the main finding of the write-up: the model family, not the hyperparameters, sets the ceiling.

---

## Method (shared by all branches)

1. **Per-file channel scaling**, two views: `ch` divides each channel by that file's median window std; `tn` divides by the cross-channel std at each time point. Both use only same-file statistics.
2. **Per-file covariance alignment** (Euclidean whitening by the file's mean window covariance).
3. **Four feature blocks — 1609 dims:** handcrafted EMG/IMU statistics (627), tangent-space covariance (370), multiscale covariance (540), fold-safe OVR-CSP log band powers (72). Blocks are rank-normalised within file.
4. **Closed-form kernel ridge regression** (RBF γ ∈ {.5, 1}), one-hot targets, per-sample ridge penalty, per-file MMD source weights on the diagonal; the two views are trained separately and averaged.
5. **Per-file probability smoothing:** each window blended with its two nearest neighbours in (run-id, multiscale-cov, √p) space, weighted `exp(-D/.5)·(confidence+.05)`.
6. **Training crops:** 0.10 s stride over guided holds, then *draws* — each draw takes one crop per guided run, which reproduces the protocol's class composition (48.7 % rest) and is what makes the ridge well conditioned.

---

## Rules compliance

Built to the host FAQ (discussion `759002`):

- **Not used:** protocol class counts or proportions (no equal-count assignment, rebalancing or priors); v1 test data; the `test_3`/`train_23` overlap; window length, sample count, action order or IDs as cues.
- **Used:** per-file statistics computed from each test file's own unlabelled windows (normalisation, covariance alignment, source weighting, neighbour smoothing) — explicitly permitted.
- Each window is classified independently at inference; smoothing uses only same-file, label-free similarity.

---

## Reproduction

```bash
git checkout fine18c
# on Kaggle: import run.py as a script kernel with
#   competition: vr-calibration-free-emg-challenge-pieeg
#   dataset:     arsen123/aura-emg-batch-csp-source
# or locally:
pip install numpy scipy scikit-learn pandas openpyxl joblib
OPENBLAS_NUM_THREADS=4 python run.py     # writes submission.csv
```

The helper modules in `source/` (on `main`) are the shared feature code; each branch's `run.py` is self-contained and embeds the portable kernel-ridge module.

---

## Attribution

Feature extraction, per-file alignment and the source-weighted kernel-ridge formulation follow the public **Apache-2.0** package [`arsen123/aura-emg-batch-csp-source`](https://www.kaggle.com/datasets/arsen123/aura-emg-batch-csp-source) (code version `55ba023e15e3e17f05bb00e6f65935b1a1e5813fb3d9a3b51dca509800b39d85`), whose own verified submission scored 0.76548. Per the FAQ's provenance requirement: no external datasets and no pretrained models were used in any branch here; all models are trained from the 28 v2 training recordings.

---

## Caveats (please read before reusing the numbers)

- **CV does not rank this leaderboard.** Four local improvements (clip winsorisation +0.0157, per-file α, normalisation granularity, and a pretrained in-context model at CV 0.7588) all lost 0.003–0.015 on the public LB. The CV setup is 702 windows over 12 recordings, so its paired noise floor is ~0.003 while absolute SD is 0.067.
- **The public LB is not a clean measure of decoding skill.** The top of the board sits at 0.97–1.00 while the host states near-perfect scores are unrealistic, and a published analysis documents four protocol leaks (action duration, fixed gesture order, a yaw drift "clock", and a `test_3`/`train_23` duplicate). This code deliberately does not use any of them.
- Honest cross-subject sEMG decoding on this data is hard: the measured cross-recording 10-NN label purity of these features is 0.49.

## Write-up

`retrospectives/` contains the full retrospective: timeline, what worked, a mistake audit, dead paths, and the kill tests that closed them.
