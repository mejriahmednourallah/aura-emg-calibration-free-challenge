# Fragment 1 from Kaggle competition skills — *Aura: Calibration-Free EMG Challenge*

**Competition slug:** `vr-calibration-free-emg-challenge-pieeg`
**Host:** PiEEG · **Type:** Community Prediction Competition · **Prize:** 1,000 USD (1st), certificates (2nd–3rd)
**Retrospective compiled from one working session** (train-side exploration, submission ledger, public-code survey, and the final 10 hours before close). Nothing below is inferred from outside the session; where a value was never observed it is marked **unknown**.

---

## 1. Competition snapshot

| Item | Value |
|---|---|
| Task | 6-class gesture classification from 8-channel sEMG + 6-axis IMU, single 1.4 s windows, **no calibration** |
| Classes | `rest, fist, open, pinch, point, thumb-up` |
| Metric | **Macro-F1** (equal weight per class) |
| Train data | 28 recordings (`train/*.xlsx`, v2 dataset only; v1 forbidden) |
| Test data | 5 files, **348 scored actions** (test_1 60, test_2 58, test_3 110, test_4 60, test_5 60) |
| Excluded from scoring | the **60 test_3 actions overlapping train_23** (host FAQ, discussion `759002`) |
| Sampling | `FS = 256/1.4 ≈ 183 Hz` → **Nyquist 91 Hz** (an early assumption of 250 Hz / 125 Hz Nyquist was wrong) |
| Crop protocol | 75 crops/file = 45 rest + 6 per gesture; a "draw" = one crop per guided run |
| Training-set size | 6 draws → 9,816 rows · 12 draws → 19,632 · 18 draws → 29,448 |
| Deadline | **2026-12-01 00:00 UTC** |
| Teams | **458** |
| **Final rank** | **146 / 458** (public leaderboard at close) |
| **Best submission** | **0.81812** — `ref 59025799` (`fine18c`); duplicated exactly by `ref 59051164` (`smoothvar`) |
| Best CV | **0.7588** (Kumo blend, 702 eval windows) — but that submission scored **0.80281** |
| Best CV of the shipped model | **0.7469** (`fine18c`) |
| Public LB top | **0.97198** (page 1 range 0.88516–0.97198, 33 entries ≥ 0.90) |
| Environment | 4 physical cores, 11 GB RAM, **no local GPU**; Kaggle CPU kernels 4 vCPU / 30 GB; Colab T4 (`aura4`) |
| Stack | Python 3.14 venv `~/.hermes/venvs/aura-emg`; numpy 2.5.5, scipy 1.18.1, sklearn 1.9.1, pandas 3.1.1, torch 2.15.0+cpu; `kaggle` CLI 2.2.5 at `~/.local/bin/kaggle`; Colab torch 2.14.1+cu130; `structured-data-models` 0.3.0 |

**Host rules (verbatim from pinned FAQ `759002`)**

- Not allowed: *"using the protocol's class counts or proportions (forcing 6 repetitions per gesture, equal-count assignment, rebalancing, priors)"*; v1 test data; the train/test overlap; *"window length, sample count or other recording artefacts as gesture cues"*.
- Allowed: *"per-file statistics from test inputs only (no labels), such as per-file normalisation"*; public external datasets / pretrained models if freely available, licensed, and **disclosed in Discussion before the deadline**.
- Validation: top models *"will be tested in a real setup on the Aura device with new users"*; *"each 1.4 s window is classified independently, with no warm-up or calibration"*; ranking is on the **private** leaderboard.

---

## 2. Timeline

Scores are macro-F1. "CV" = 7-fold GroupKFold by recording, evaluation restricted to folds 0–2 (702 windows / 12 recordings) unless stated.

### Phase A — baseline construction (pre-compaction, summarised)

| # | Step | Result | Score Δ |
|---|---|---|---|
| 1 | Pull competition data + public source package (`arsen123/aura-emg-batch-csp-source`, Apache-2.0) | working pipeline | — |
| 2 | Test quota/Hungarian class-count assignment | refuted | CV **0.213** (fail) |
| 3 | Transduction / per-file statistics | small gain | **+0.016** |
| 4 | LabelSpreading | weak | CV 0.606 |
| 5 | Metric learning | weak | CV 0.6116 |
| 6 | Geodesic / tangent-space | better | CV 0.6686 |
| 7 | TabICL | weak, gated model | CV 0.5904 |
| 8 | EfficientNet CNN | very bad | CV 0.0926 |
| 9 | IMU-only | weak | CV 0.4510 |
| 10 | Laplacian | ok | CV 0.682 |
| 11 | Class weighting | neutral | — |
| 12 | Seed averaging | useful | CV 0.7176 |
| 13 | Dense-crop α sweep | base for everything later | CV 0.7180 → public **0.81488** (`58956121`) |
| 14 | First 6 submissions | ledger established | down to 0.77618 |

### Phase B — α ladder (the productive stretch)

| # | Step | Result | Score Δ |
|---|---|---|---|
| 15 | `stdreg` (standard cache + α) | CV 0.7237 | public **0.81123** (`58999276`), +0.0075 over its baseline |
| 16 | TTA by time-shift | **worse monotonically**: 0.7255 → 0.7123 → 0.7100 | refuted |
| 17 | Band sweep (after Nyquist fix: wide 10–90, high 40–90) | 0.6996 / 0.7091 / 0.7093 / 0.6923 / 0.7068 | refuted |
| 18 | OVR-CSP n_top/n_bot sweep | 2/1 = 0.7193 best; 3/1 0.7148; 4/2 0.7108; 2/2 0.7105 | shipped config already optimal |
| 19 | `fine18` (18 draws, α 0.1/0.3) | 0.7331 (self-gated, not submitted) | — |
| 20 | `fine18b` (α 0.3/1.0) | CV 0.7418 | public **0.80508** (`59012077`) |
| 21 | `fine18c` (α 1.0/3.0) | CV **0.7469** | public **0.81812** (`59025799`) ← **ledger best** |
| 22 | `fine18d` (α 3.0/10.0), ungated on request | CV 0.7294 | public **0.78602** (`59033372`) |
| 23 | γ sweep | γ .25/.5 = 0.7442 → **0.80624**; γ 2/4 = 0.7039 | refuted |
| 24 | `gl_a13` (γ .25/.5 × α 1.0/3.0) | CV **0.7536** (best CV at the time) | public **0.80060** (`59051295`) — CV and LB disagreed |
| 25 | `smoothvar` | CV unknown | public **0.81812** (`59051164`) — **byte-identical predictions to fine18c** |
| 26 | bootstrap over recordings | SD **0.0670**, 95% CI [0.591, 0.851]; paired Δ SD **0.0031** | measurement baseline |
| 27 | fold-holdout α test | folds 0–2: +0.0102; folds 3–6: **−0.0001** | α gain is fold-specific |

### Phase C — the long refutation run

| # | Step | Result | Score Δ |
|---|---|---|---|
| 28 | Nyström low-rank KRR | r=500/1000/2000 → 0.577/0.622/0.632 vs exact 0.7193 | refuted (effective rank ≈ n) |
| 29 | `fulldense` (every window once, no draws) | 0.6096 vs 0.7536 | draws act as **class balancing**, not volume |
| 30 | channel-gain augmentation | 0.6796 vs 0.7091 | refuted |
| 31 | hierarchical rest-vs-gesture | 0.5549 vs 0.6983 | refuted |
| 32 | `exp_blockw`, early fusion | 0.7080 / 0.7022 / 0.7064; fusion 0.7022 | refuted |
| 33 | `stride05` (0.05 s crops, 26,830 windows) | 0.7367 vs 0.7469 | refuted |
| 34 | α bracket a15/a20 | 0.7417 / 0.7310 | peak stays 1.0/3.0 |
| 35 | blend setA+fine18c — **first attempt invalid** | 233/348 rows misaligned | public **0.48458** (`59075484`) ✗ |
| 36 | blend rebuilt with aligned ids | no gain over setA | public **0.81488** (`59075510`), identical to setA alone |
| 37 | OOD test (PCA-20 NN distance ratio) | 1.14 overall; test_2 **1.28**; rest 1.10–1.20 | no shift |
| 38 | class-balance analysis | raw pool 14.9% rest vs draws **48.7%**; prior shift = **−0.001** (no-op) | refuted + FAQ-banned |
| 39 | majority vote across 8 submissions | — | public **0.80624** (`59127410`) |
| 40 | `alpha_path_bc` | — | public **0.81373** (`59127005`) |

### Phase D — final session (the 8-idea campaign)

| # | Step | Result | Score Δ |
|---|---|---|---|
| 41 | `exp_clip`: winsorisation clip sweep | 8.0 → 0.7091; **4.0 → 0.7247**; 16.0 → 0.7029; 32.0 → 0.7032; none → 0.7012 | **+0.0157**, 95% CI [+0.0017, +0.0307], **P(>0)=0.985** |
| 42 | `exp_clip2` (tighter) | 4.0 0.7247; 3.0 0.7080; 2.0 0.7105; 1.5 0.7080 | 4.0 is a sharp optimum |
| 43 | `clip4-18` kernel (18 draws, clip 4.0) | CV **0.7457** | public **0.81157** (`59162072`) — **−0.0066 vs 0.81812** |
| 44 | `exp_clip3` (tn clipping; per-window MAD) | tn clip 0.7212; MAD arm produced **NaN** (`invalid value in log`) and was killed | refuted / buggy |
| 45 | `exp_scale` (quantile as file scale) | q=.50 0.7247; **q=.35 0.7302** (+0.0055, P=0.81); q=.25 0.7270; q=.65 0.7144 (P=0.035) | suggestive only |
| 46 | `clipq-18` kernel | CV **0.7413** | not submitted (below fine18c) |
| 47 | `exp_imuclip` | k=3 0.7306; **k=5 and k=8: +0.0000, CI exactly [0,0]** | zero prediction change |
| 48 | `exp_eda3` (deep EDA) | cross-recording 10-NN purity **0.490** (chance ≈0.30); 4 recordings predict **100% rest**; Fisher rest-point 75.4 < pinch-thumbup 82.4 < rest-pinch 196.6 < rest-fist 432.1 | diagnostic phase |
| 49 | within-file decoding test | recs 5/7/12/9: within-file acc **0.767–0.865** vs cross-file **0.49** | looked like alignment failure |
| 50 | artifact characterisation | rec 7: medRMS 137, p95/p50 **1.68**; rec 12: 285/1.78; rec 5: 731/5.69; rec 9: 514/8.19; good rec 26: 735/2.31 | not amplitude, not artifacts |
| 51 | `exp_align` (joint normalisation) | rank 0.7255; zscore 0.6918; whiten killed at 37 min | — |
| 52 | `exp_align2` 2×2 factorial | block×file **0.7257**, block×batch 0.7255 (joint×batch 0.7255) | granularity effect = **0.0002** |
| 53 | **harness bug found** | `b2_ch_val777.npz` holds ch-view features; the `tn` arm was fed ch **test** features | all local 6-draw baselines depressed 0.7091 → true 0.7239–0.7257 |
| 54 | `exp_alpha_perfile` | weak 0.7239; strong(α=3) 0.7106; per-file 0.7138 (−0.0101, P=0.23) | refuted |
| 55 | `apf` kernel (18 draws, alphas kept separate) | fixed 0.7450; per-file 0.7435; picks **{1.0: 0, 3.0: 702}** (CV) and **{1.0: 0, 3.0: 348}** (test) | refuted — nothing wants a weaker ridge |
| 56 | `exp_setup` (recording-setup detection) | per-file 0.7255; **K=2 0.7239; K=3 0.7234; K=4 0.7152** | monotone worse |
| 57 | `std18` kernel | CV 0.7234 then **Killed** (float64 at 29,448 rows) | abandoned |
| 58 | blend fine18c+clip4 | w=0.4 → 0.7391 vs 0.7360 (+0.0031); agreement 94.2% | noise |
| 59 | **saturation audit** | smoothvar vs fine18c: **348/348 identical**; clip4 vs fine18c: **340/348** (6 differ) yet −0.0065 LB | each row ≈ **0.0029** LB |
| 60 | test-file audit | test_2: 62.1% rest, conf 0.948, **zero thumb-up predictions**; others 48–55% rest, conf 1.10–1.46 | test_2 is the weak file |
| 61 | public-code survey | new disclosures: Abinand_kv (74th) setup-detection; Anthoneo J (18th) **Kumo-Tabular**; LonelyLlama external EMG-EPN-612/Ninapro DB5; Rishabh Bafna V2 (OOF ≈0.65); Gobi (arsen package + SHA256 manifest); Swandip Singha (44th) doubts >0.85 legitimacy | one new idea |
| 62 | Kumo-Tabular on CPU, 800 ctx / 1 est | CV **0.5966** | worse than KRR 0.7255 |
| 63 | Kumo on Colab T4, 2500 ctx / 4 est | CV **0.7144** | +0.1178 from context size alone |
| 64 | blend 0.6·KRR + 0.4·Kumo (smoothed) | **CV 0.7588** (+0.0178 vs KRR 0.7411; CI [−0.0205,+0.0613]; **P(>0)=0.772**); agreement 83.2% | campaign-best CV |
| 65 | submitted Kumo blend | changes only **10/348** rows | public **0.80281** (`59176658`) — **−0.0153** |
| 66 | notebook published as `aura-emg-public-pipeline` (0.805) | **0 votes for ~7 h** | — |
| 67 | **notebook retitled** `0.805 Aura EMG honest pipeline (why your CV lies)` (slug moved to `0-805-aura-emg-honest-pipeline-why-your-cv-lies`) | **1 upvote** shortly after | the only upvote movement |
| 68 | close | best **0.81812**, rank **146/458**, 3 submissions unspent | — |

---

## 3. What worked

### 3.1 More training draws (3 → 6 → 12 → 18), with α scaled to match
- **Idea:** sample many "draws" of one crop per guided run, then raise the ridge penalty as the draw count grows.
- **Why it works:** adjacent dense crops overlap ~75 %, so K becomes near-singular; the α that was optimal at 6 draws (0.01/0.03) is far too small at 18. Raising α restores conditioning *and* the draw structure balances classes (draw-sampled training is 48.7 % rest vs 14.9 % in the raw crop pool).
- **How discovered:** an α ladder swept on the dense cache after the 0.10 s stride cache collapsed individual views to 0.47.
- **Attempts:** 5 (0.1/0.3 → 0.3/1.0 → **1.0/3.0** → 3.0/10.0 → 1.5/5.0 → 2.0/6.0).
- **Exact winner:** 18 draws, dense 0.10 s cache, α 1.0/3.0, RBF γ ∈ {.5, 1}, per-file MMD source weights, two views (`ch`, `tn`) averaged, per-file probability smoothing. CV **0.7469**, public **0.81812**.

### 3.2 Two per-file normalisation views
- **Idea:** `ch` divides each channel by the per-file median window std; `tn` divides by the cross-channel std at each time point.
- **Why:** removes electrode-gain differences of up to ~2400× between participants using only same-file statistics (explicitly allowed).
- Averaging both views was part of every good model.

### 3.3 Per-file probability smoothing
- Blend each window with its two nearest neighbours in (run-id, multiscale-cov, √p) space, weighted by `exp(-D/.5)·(confidence+.05)`.
- Worth roughly +0.01 CV on the good configs (e.g. 0.7360 raw → 0.7469 smoothed for fine18c).

### 3.4 Measurement methodology (the most reusable win)
- **Paired bootstrap over recordings**, not the absolute SD. Absolute SD 0.0670 makes everything look like noise; the paired Δ SD is **0.0031**, so a real gain needs only ~0.006. This converted an unreadable campaign into a decidable one.

### 3.5 Public-notebook titling
- A notebook sitting at 0 votes for ~7 h gained its **first upvote** within a short time of adding the score to the title (`0.805 …`). Pattern copied from the account's other notebook (`S6E11 | … | LB 0.95819`, 6 votes). Sample size = 1, but it is the only movement observed.

---

## 4. Mistakes (full audit)

### M1. CV/leaderboard mismatch treated as noise for far too long
- **What happened:** four consecutive CV-positive changes lost on the LB: clip4 CV 0.7457 → **0.81157** (−0.0066); Kumo blend CV **0.7588** → **0.80281** (−0.0153); vote-majority → 0.80624; gl_a13 CV-best 0.7536 → 0.80060.
- **Root cause:** 702 CV windows over only **12 recording units** vs 348 LB rows dominated by test_3 (110/348 = 32 %). CV re-ranks near-ties that the LB scores differently.
- **Time to notice:** the α fold-holdout test found it partly (folds 3–6 gave −0.0001); the Kumo result proved it.
- **Cost:** 3–4 submissions, ~6 h.
- **Fix / rule:** treat CV as a *filter*, never a *selector*, once the top ~10 models agree on >94 % of rows. Consult the LB, then stop.

### M2. Silent harness bug (view mismatch) — the single most expensive error
- **What happened:** `run/b2_ch_val777.npz` contains **ch-view** features only. The local harness used it as the test side for *both* views, so the `tn` arm was trained on tn features and evaluated on ch features.
- **Cost:** every local 6-draw baseline was depressed from a true 0.7239–0.7257 down to **0.7091**. This manufactured two fake "breakthroughs" (clip +0.0157, joint normalisation +0.0164) that both evaporated at 18 draws.
- **Time to notice:** ~8 h (found during a 2×2 factorial intended to test something else).
- **Fix:** rebuild the harness with per-view test features; add an assertion that the eval file's view tag matches the arm.
- **Rule:** *a local harness must reproduce a known kernel score before any delta is believed.*

### M3. Wasted / invalid submissions
| Submission | Problem | Cost |
|---|---|---|
| `59075484` setA+fine18c blend | 233/348 rows misaligned (`fine18c_test.npz['ids']` is in test-file order, not sample order) → **0.48458** | 1 slot |
| `59075510` blend rebuilt | scored exactly setA's 0.81488 → no information | 1 slot |
| `59127410` majority vote | 0.80624 | 1 slot |
| `59162072` clip4 | 0.81157 | 1 slot |
| `59176658` Kumo blend | 0.80281 | 1 slot |
| **Total** | 5 slots spent, 0 improvements | 5 of 5 daily slots |

**Rule:** before submitting a blend, assert `len(set(ids))==len(ids)` **and** `np.array_equal(ids, sample_submission.action_id order)`; and diff the candidate against the incumbent — if <20 rows change, the expected gain is bounded by ±0.006 and it is a coin flip.

### M4. Wrong mechanistic assumptions (each cost 30–90 min)
| Assumption | Reality | Killed by |
|---|---|---|
| "artifacts cause the 4 failing recordings" | rec 7 and 12 are the **cleanest** files (p95/p50 1.68, 1.78, kurtosis ~0.1) yet fail | direct stats |
| "strong ridge collapses those files" | α=3.0 locally keeps them at 0.63/0.93/0.85/0.58 | `exp_alpha_perfile` |
| "per-file α will rescue them" | all **702** eval windows and **348** test rows picked α=3.0 | `apf` kernel |
| "they need setup/alignment borrowing" | K=2 0.7239, K=3 0.7234, K=4 0.7152 — monotone worse | `exp_setup` |
| "clip transfers to 18 draws" | CV 0.7457, public 0.81157 | `clip4-18` |
| "cross-recording purity ≈0.49 means alignment is broken" | rankStd 0.94, zero constant features — features were fine | collapse check |
| "public best is 0.82129" | LB top is **0.97198**; 0.82129 was one team's disclosed run | leaderboard read |

### M5. Tooling / environment errors
| Error | Consequence | Fix |
|---|---|---|
| 12-draw TTA distance matrix ≈3 GB each | `exit=137` OOM | test at 6 draws + float32 |
| `exp_csp` died with no traceback | ~40 min lost | OOM (137); rerun at 6 draws |
| `sw.prepare` recomputed its own CSP basis | the n_top/n_bot sweep would have been a **no-op** | added `prepare_with_W` |
| Nyström used raw `cdist` on squared-Euclidean÷n_dims | `exp(-2500)` underflow → flat **0.1092** at every rank | fixed to plain `cdist` |
| `pkill -f exp_tta.py` | killed the agent's own shell (SIGTERM −15, SIGKILL −9) | `ps`/`awk` + explicit PID |
| `write_file` refused to overwrite `exp_aug.py` | blocked | used a fresh filename |
| whitespace-mismatched patch to remove a gate | silent no-op, pushed twice | explicit substring asserts |
| `std18` built from the `finereg` lineage (no float32 patch) | **Killed** after CV 0.7234 at 29,448 rows | abandoned (CV already below clip4's 6-draw) |
| per-window MAD normalisation | `invalid value encountered in log` → NaN features | killed; MAD can be zero on quiet windows |
| `exp_align` missing `g` key in the test dict | `KeyError: 'g'` twice | `dict(vt, g=…, batch=…)` |
| `source_weighted` imported from `source/` | `ModuleNotFoundError` — it lives in the repo root | correct `sys.path` |
| Colab `colab download` has no `-o` | arg error | positional `remote local` |
| Colab kaggle CLI too old for OAuth `credentials.json` | `ValueError: Missing username in configuration` | `pip install -U kaggle` |
| `TableTensor` rejects `aten.detach` **and** `aten.to_dense` | two failed runs | `out.to_pandas()` |
| `to_pandas()` returns columns in internal order `['1','0']` | would have **silently permuted labels** | pass integer class codes, select columns by name |
| 2500 ctx × 1609 feats on CPU | swap-thrash then silent kill | Colab T4 |
| Colab val file has different recording ids | per-recording breakdown printed `nan` there | cosmetic; CV/blend unaffected |

### M6. Unverified claim carried too long
- "An exact public **0.82129** reproduction is available" — **no public kernel exists**; StringXD's run was private. Time spent searching: ~1 h. Lesson: verify existence of a reproduction artifact before planning work around it.

### M7. Over-engineering
- ~50 experiments were run against a prediction set that turned out to be **saturated**: `smoothvar` and `fine18c` produce **348/348 identical** predictions, and the model differing on only 6 rows lost 0.0065. An early saturation audit (diff every candidate against the incumbent) would have ended half the campaign.

### M8. Misreading the leaderboard scale
- Hours were spent chasing "beat 0.82129" when page 1 ran 0.88516–0.97198 with 33 entries ≥0.90, against a host FAQ saying *"near-perfect scores aren't realistic"* and a measured cross-recording purity of 0.49. The realistic target was the **honest** band, not the raw LB.

---

## 5. Research methods

Ranked by payoff per hour spent.

| Rank | Method | Payoff | Notes |
|---|---|---|---|
| 1 | **Paired bootstrap over the existing eval set** | decisive | turned 0.0670 absolute noise into a 0.0031 decision threshold; made every later result readable |
| 2 | **Prediction-diff audit between candidates** | decisive, ~10 min | exposed saturation (348/348 identical; 6 rows = 0.0065 LB) |
| 3 | **Reading competitor disclosures on the final day** | one real idea | Kumo-Tabular (18th place), setup-detection (74th), external-pretraining (LonelyLlama) |
| 4 | **Error decomposition by recording and margin band** | good | found the 4 all-rest recordings holding 42 % of errors; margin<0.1 = 19 % of windows at 42 % accuracy |
| 5 | **Ablation with equal-n controls** | good | separated augmentation from sample count (channel-gain test) |
| 6 | **Adversarial / OOD validation (PCA-20 NN ratio)** | good, cheap | ruled out covariate shift (1.10–1.28 vs a ≥2 threshold) |
| 7 | **Reading top notebooks** | low | every public notebook ran the same arsen123 package; best honest ones 0.60–0.74 |
| 8 | **Hyperparameter sweeps (α, γ, clip, quantile)** | low after saturation | each found a local optimum already shipped |
| 9 | **Literature search (sEMG pinch/rest confusion)** | low | confirmed onset/offset noise is expected; offered no mechanism |
| 10 | **Late external-model integration (Kumo)** | 0 | best CV, worst LB |

**Wasted time:** searching for a non-existent 0.82129 reproduction; the whiten arm (37 min of 1609² eigendecompositions before being killed); re-running `std18` after its OOM; per-recording breakdowns on Colab with mismatched ids.

---

## 6. Dead paths

| Direction | Evidence it fails | ≤30-min kill test |
|---|---|---|
| Test-time augmentation (time shift) | 0.7255 → 0.7123 → 0.7100 monotone | 1 arm at 6 draws |
| Band selection | 0.6923–0.7093 vs 0.7091 shipped | 3 arms |
| OVR-CSP filter counts | 2/1 best; all others lower | 4 arms, or reuse the fitted `W` |
| Nyström / low-rank KRR | 0.632 @ r=2000 vs 0.7193 exact | 1 run; check effective rank vs n first |
| No-draw (all windows once) | 0.6096 vs 0.7536 | 1 arm |
| Channel-gain augmentation | 0.6796 vs 0.7091 | 1 equal-n arm |
| Hierarchical rest-vs-gesture | 0.5549 vs 0.6983 | 1 arm |
| Feature-block weighting / early fusion | ≤0.7080 | 1 arm each |
| 0.05 s stride crops | 0.7367 vs 0.7469 | 1 kernel (or 1 arm) |
| IMU likelihood-ratio arbitration | 0.56–0.62 globally; +0.0015 (ns) targeted | check the near-tie band size first: only **25** CV windows |
| Clip winsorisation at 18 draws | CV 0.7457, LB 0.81157 | 1 kernel — **but predict the substitution effect first** |
| Scale quantile | q=.35 +0.0055 (P=0.81) | 2 arms |
| IMU winsorisation | **zero** prediction change at k=5, 8 | 1 arm, then diff predictions |
| Normalisation granularity | 0.0002 spread across 4 variants | 2×2 factorial, 4 arms |
| Per-file α | picks α=3.0 for 702/702 windows | read the pick counts before scoring |
| Recording-setup detection | K=2 0.7239 → K=4 0.7152 | 2 arms |
| Log-Euclidean alignment | 0.7081 vs 0.7091 | 1 arm |
| Design-prior shift | −0.001; **and FAQ-banned** | read the FAQ first |
| External pretrained (Kumo) | CV 0.7588 → LB 0.80281 | 1 GPU run + 1 submission, **only** if a prediction-diff shows >50 rows changing |

---

## 7. Faster discovery

Ideal path, ~1 day instead of the campaign.

1. **0:00–0:40 — establish the harness and its oracle.** Build the pipeline from the public Apache-2.0 package; immediately reproduce *one known kernel score* end-to-end. Write the **view-tag assertion** (M2) on day one.
2. **0:40–1:00 — measurement, before models.** Compute the paired-bootstrap SD over recordings (target ≈0.003) and the per-row LB value (1/348 ≈ 0.0029). Write the decision rule: *ship only if paired Δ > 3 SD and the candidate changes >20 rows.*
3. **1:00–3:00 — the one lever that works.** Dense 0.10 s cache → 18 draws → α sweep {0.1/0.3, 0.3/1.0, **1.0/3.0**, 3.0/10.0} → both views → smoothing. Stop at CV 0.7469 / LB 0.81812. **This is ~90 % of the result.**
4. **3:00–3:30 — saturation audit.** Diff every candidate against the incumbent. If 348/348 identical, the model is saturated: switch from *tuning* to *new mechanisms* immediately.
5. **3:30–5:00 — error decomposition.** Per-recording F1, margin bands, confusion pairs, OOD ratio, test-file audits (conf, class presence). This is where a real mechanism would come from.
6. **5:00–6:00 — read the deadline-day disclosures** (not the notebooks). Extract only *new components* (pretrained models, external datasets), never new hyperparameters.
7. **6:00–7:00 — one decorrelated model, tested honestly.** If a genuinely new component changes >50 of 348 rows and improves CV by >3 SD, spend exactly one submission. If it changes <20 rows, skip — the ceiling on that bet is ±0.006.
8. **Stop.** Hold the best score.

Do **not** spend time on: TTA, bands, CSP counts, Nyström, augmentation families, hierarchical two-stage, feature-block weights, quantile/clip micro-tuning, or prior correction (banned).

---

## 8. Reusable patterns

### 8.1 Paired bootstrap decision rule (from `exp_clip`, `exp_scale`, `exp_setup`)
```python
def paired(pred, base, y, groups, n=600, seed=0):
    rng = np.random.RandomState(seed); files = np.unique(groups); out = []
    for _ in range(n):
        pick = rng.choice(files, size=len(files), replace=True)
        sel = np.concatenate([np.flatnonzero(groups == f) for f in pick])
        out.append(f1_score(y[sel], pred[sel], average='macro')
                   - f1_score(y[sel], base[sel], average='macro'))
    d = np.array(out)
    return d.mean(), np.percentile(d, [2.5, 97.5]), (d > 0).mean()
# ship only if the CI excludes 0 AND |delta| > 3 * paired_SD
```

### 8.2 Saturation / prediction-diff audit (from the smoothvar discovery)
```python
assert np.array_equal(ids_a, ids_b)            # same row order!
n_diff = int((pred_a != pred_b).sum())
print(f'{n_diff}/348 rows differ -> LB swing <= {n_diff/348:.4f}')
# 0 -> identical model; <20 -> coin flip; >50 -> a genuinely different candidate
```

### 8.3 Harness oracle check (from M2)
```python
# before trusting ANY local delta:
# 1. eval file must be the SAME view as the arm
assert val_view == arm_view, f'view mismatch: {val_view} vs {arm_view}'
# 2. reproduce a known kernel CV within noise, or the harness is wrong
assert abs(local_cv - known_kernel_cv) < 0.01
```

### 8.4 Isolated-CV sanity of a saved probability matrix
Shuffling the rows must collapse macro-F1 (observed 0.7360 → **0.1411**). Cheap, catches row-order bugs.

### 8.5 Kumo-Tabular (NVIDIA) recipe — the API, exactly as it worked
```python
import sdm, torch, pandas as pd
tab = sdm.TableTensor.from_pandas(df=dfc, stypes=sdm.infer_stypes(dfc, overrides={'target':'categorical'}), device=dev)
q   = sdm.TableTensor.from_pandas(df=dfq, stypes=sdm.infer_stypes(dfq), device=dev)
m   = sdm.models.KumoTabular(task='classification', size='medium', device=dev)
with torch.no_grad():
    pr = m(x_context=tab.drop_columns('target'), y_context=tab['target'],
           x_query=q, num_estimators=4)
P = pr.to_pandas()[[str(c) for c in range(6)]].to_numpy('float32')   # NEVER trust column order
```
- `aten.detach` and `aten.to_dense` are **unsupported** on `TableTensor`.
- `to_pandas()` columns come back as `['1','0']` — pass integer codes, select **by name**.
- 2500 × 1609 context needs a GPU (11 GB / 4 cores swap-thrashes, then dies silently).

### 8.6 Colab plumbing that worked
```bash
colab new -s aura4 --gpu T4
colab exec -s aura4 --timeout 900 -f script.py --env NCONTEXT=2500 --env NEST=4
colab download -s aura4 /content/src/out.npz ./out.npz     # positional args, no -o
# inside the VM: pip install -U kaggle first, else OAuth credentials.json is unreadable
```

### 8.7 Submission preflight checklist (from M3)
- [ ] `len(df) == 348`
- [ ] ids equal to `sample_submission.action_id` **in the same order**
- [ ] no NaN, one row per action
- [ ] class mix sane (observed winner ≈ rest .54 / others .07–.10)
- [ ] **diff vs incumbent printed**, with the implied LB swing
- [ ] message states the CV and what changed

### 8.8 Kaggle title/slug rule (learned painfully)
- `kaggle kernels push` requires **title to slugify to the id**, else HTTP 400 "Your kernel title does not resolve to the specified id".
- To rename an existing notebook, keep the id and push; the slug **moves** with the new title (votes follow only if they existed; ours had 0).

---

## 9. Open questions

1. **Why do recordings 5, 7, 12 and 9 predict 100 % rest at 18 draws while decoding at 0.77–0.86 within-file?** Verified real (row-shuffle drops CV to 0.1411), and ruled out for amplitude, artifacts, feature collapse, α, per-file α, and cluster alignment. Unknown cause. **Test first:** take the kernel's own 18-draw training matrices and check whether those files' windows fall inside the training distribution of *rest* only (per-class MMD), then try per-file covariance re-centring to the **training** rest set.
2. **Would a 5000–9000 row Kumo context close the gap?** 800 → 0.5966, 2500 → 0.7144 suggests it keeps climbing; a T4 could fit more. Untried.
3. **Is the Kumo+KRR blend's CV gain real but mis-weighted?** The public loss came from only 10 changed rows; a *targeted* blend (only where KRR margin < 0.1) was never tested.
4. **test_2 predicts zero `thumb-up`** across 58 actions with the lowest confidence (0.948) and worst OOD ratio (1.28). Whether thumb-up is present there is **unknown**; if it is, that is a concentrated error block.
5. **Do the 0.90+ LB entries survive device verification?** The host says they will be tested live; a 44th-place team publicly doubts them. Unknown.
6. **Would external pretraining (EMG-EPN-612 CC BY 4.0, Ninapro DB5 CC BY-ND 4.0) transfer?** Disclosed by LonelyLlama (63rd); never attempted here.
7. **Why did the notebook's post-rename re-run still show RUNNING at the deadline?** Unknown; its outputs may not have refreshed — the only unreconciled loose end.

---

## 10. Skill candidates

1. **When a local harness disagrees with a known kernel score by more than 0.01, do stop and fix the harness first, because every subsequent delta is measured against a broken baseline** (cost here: two fake +0.016 "breakthroughs").
2. **When validating any candidate, do use a paired bootstrap over recordings rather than the absolute CV SD, because the paired threshold was 0.0031 versus 0.0670 and only the former makes comparisons decidable.**
3. **When two candidate models produce byte-identical predictions on the test rows, do switch from hyperparameter tuning to new mechanisms immediately, because the model is saturated and further tuning cannot move the score.**
4. **When a submission changes fewer than 20 of 348 rows, do skip it unless the paired CV gain exceeds 3 SD, because the entire bet is worth ±0.006 and one row is 0.0029.**
5. **When a tuning gain appears at one draw count, do re-test it at the production draw count before believing it, because regularisation effects substitute for data (clip was +0.0157 at 6 draws and −0.012 at 18).**
6. **When a model is a pretrained in-context classifier, do check context size before concluding it fails, because 800 → 2500 rows moved CV by +0.118 (0.5966 → 0.7144).**
7. **When reading Tensor-like wrappers, do convert via the documented method and select columns by name, because `to_pandas()` returned `['1','0']` and positional indexing would have silently permuted every label.**
8. **When blending test predictions, do assert id order equality against `sample_submission` before writing the CSV, because a misaligned blend scored 0.48458 and burned a slot.**
9. **When the leaderboard top is far above what the host calls realistic, do compare against the honest band and the measured information ceiling rather than the raw rank, because 33 teams were ≥0.90 against a measured 10-NN label purity of 0.49.**
10. **When publishing a notebook for upvotes, do put the score in the title, because 0 votes over 7 hours became 1 vote shortly after the score was added.**
