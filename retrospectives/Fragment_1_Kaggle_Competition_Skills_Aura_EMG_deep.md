# Fragment 1 from Kaggle competition skills — *Aura: Calibration-Free EMG Challenge*
## Deep retrospective (whole session: 2026-11-26 → 2026-11-30)

**Competition slug:** `vr-calibration-free-emg-challenge-pieeg` · **Host:** PiEEG · Community Prediction Competition
**Prize:** 1,000 USD (1st) + certificates (2nd–3rd) · **Deadline:** 2026-12-01 00:00 UTC
**Reconstructed from:** the session transcript recovered via `session_search` (message ids ≈25733 → 38947), including two compaction boundaries and the deadline-day work.
**Supersedes** the shorter fragment produced earlier. Anything not observed in the session is marked **unknown**.

---

## 1. Competition snapshot

| Item | Value |
|---|---|
| Task | 6-class hand-gesture classification from 8-ch sEMG + 6-axis IMU, single 1.4 s windows, no per-user calibration |
| Classes | `rest, fist, open, pinch, point, thumb-up` |
| Metric | **Macro-F1** (each class weighted equally) |
| Train | 28 recordings, `train_1.xlsx … train_28.xlsx`, v2 dataset only |
| Test | 5 files; **348 scored actions** (test_1 60, test_2 58, test_3 110, test_4 60, test_5 60) |
| Raw test shape (per leak notebook) | test files cut into 75 / 75 / 137 / 75 / 75 actions; `test_3` = 137 because it is two sessions glued |
| Excluded from scoring | the 60 test_3 actions overlapping `train_23` (host FAQ) |
| Sampling | `FS = 256 / 1.4 ≈ 183 Hz`; **Nyquist 91 Hz** (an early 250 Hz assumption was wrong) |
| Crop protocol | 75 crops/file = 45 rest + 6 per gesture; one "draw" = one crop per guided run |
| Training size | 6 draws 9,816 rows · 12 draws 19,632 · 18 draws 29,448 |
| Teams | **458** at close (376 entries in the 2026-11-26 LB snapshot) |
| **Final** | rank **146 / 458**, best public **0.81812** |
| Best public | `ref 59025799` (`fine18c`) = **0.81812**; identical predictions from `ref 59051164` (`smoothvar`) = 0.81812 |
| Best CV | **0.7588** (Kumo blend) — that submission scored **0.80281** |
| Best CV of a shipped model | **0.7469** (`fine18c`) |
| LB top at close | **0.97198**; page 1 range 0.88516–0.97198; 33 entries ≥0.90 |
| LB top at session start (2026-11-26 02:33 snapshot) | **1.00000** (Moazzem Hossain), **1.00000** (Nesryyyne), 0.96851 (Pardheev Krishna), 0.94971, 0.94971 |
| Session-start standing | **0.76326**, rank **145** of 376 |
| Machine | 4 physical cores, 11 GB RAM (≈8 GB free), **no GPU**; Kaggle CPU kernels 4 vCPU / 30 GB |
| Stack | venv `~/.hermes/venvs/aura-emg` (Python 3.14): numpy **2.5.5**, scipy **1.18.1**, sklearn **1.9.1**, pandas **3.1.1**, torch **2.15.0+cpu**; `kaggle` CLI **2.2.5**; Colab torch **2.14.1+cu130**; `structured-data-models` **0.3.0** |
| Data download | 192 MB zip → 204 MB on disk, ~1.8 MB/s |

**Host rules (verbatim, FAQ `759002`)**
- Not allowed: *"using the protocol's class counts or proportions (forcing 6 repetitions per gesture, equal-count assignment, rebalancing, priors)"*; v1 test data in any form; the train/test overlap; *"window length, sample count or other recording artefacts as gesture cues"*.
- Allowed: *"per-file statistics from test inputs only (no labels), such as per-file normalisation"*; public external data/pretrained models if licensed and disclosed in Discussion before the deadline.
- Validation: prize-eligible teams share code; top models *"will be tested in a real setup on the Aura device with new users"*; *"each 1.4 s window is classified independently, with no warm-up or calibration"*; ranking on the **private** LB.

---

## 2. Timeline (whole session)

Scores are macro-F1. "CV" = 7-fold GroupKFold by recording, evaluated on folds 0–2 (702 windows / 12 recordings) unless stated.

### Day 1 — 2026-11-26: orientation, the leak survey, and the pivot

| # | Step | Result | Δ |
|---|---|---|---|
| 1 | Located competition (`Desktop/Kaggle/aura-emg`), downloaded 192 MB data, read LB snapshot | start: **0.76326**, rank **145/376**; LB top **1.00000 ×2** | — |
| 2 | Surveyed public notebooks (18 listed) | `FOYSAL` "4 Data Leaks, Perfect Score" (23 votes) explained the 1.00000s | — |
| 3 | Read the leak notebook in full | 4 leaks: (a) duration ⇒ rest vs gesture (gesture ≈3.0 s, rest ≈1.58 s or 0.78 s, 99.95 % on train); (b) fixed protocol `fist×6→open×6→pinch×6→point×6→thumb-up×6`, pattern `RG RG RG S \| RG RG S \| RG S`, 27/28 files identical (exception `train_25`, one 1.91 s `point`); (c) shuffled `action_id`s restorable via `yaw` drift + boundary continuity (94 % of gestures, 23/27 files perfect); (d) **`test_3` contains `train_23` byte-for-byte: 34,208 identical rows, 75 actions labelled exactly** | knowledge |
| 4 | Reproduced leak mechanics ourselves on train only — DC clock | pc1+ **0.386**, ch5− 0.314, ch7− 0.307 (need ≈0.95) | fail |
| 5 | Clock sign consistency | `ch2` positive in **17/28** files, `ch7` in **9/28** ⇒ no stable drift direction | fail |
| 6 | Energy for rest-vs-gesture | raw log-RMS separation z **+0.06**; per-file threshold accuracy mean **0.559** vs chance 0.50; best file 0.700, worst 0.400 | fail |
| 7 | Mains-hum notch to sharpen energy | top peak 0.2007 cyc/row ≈ **43.7 Hz** (1.8 % of power); notching `.200/.240` → acc **0.533**, `top2 data` → **0.500** | no effect |
| 8 | Order recovery: boundary continuity `D`, seriation `P` | mean gesture acc **D 0.391** (median 0.333, max 0.967), `D+.3P` 0.357, `P` 0.333; runtime 85 s/file | insufficient |
| 9 | Diagnosis | crops are dominated by low-frequency movement energy (<5 Hz holds 59 %+15 %+6 % of power); amplitude carries almost nothing after DC removal | pivot |
| 10 | Found `arsen123/aura-emg-batch-csp-source` (Apache-2.0), code version `55ba023e15e3e17f05bb00e6f65935b1a1e5813fb3d9a3b51dca509800b39d85` | verified: its `58588374` = public **0.76548**, previous best 0.75657 | +0.002 over our start |
| 11 | Reproduced its validation | SVC ch .70507/.70987, temporal .68341/.68103, LDA .59939/.60979, LGBM .63121/.64939, B2 blend **.70776/.70800**; CSP ablation .69510→.70507; multiscale .67610→.70507 | baseline established |

### Day 1–2 — first submissions and the draw-structure discovery

| # | Step | Result | Δ |
|---|---|---|---|
| 12 | 6-draw model | CV 0.7091 | public **0.79879** (`58925913`) |
| 13 | 12-draw setA (2 views, standard crops) | CV 0.7180 | public **0.81488** (`58956121`) — first big step |
| 14 | setB (independent draws) | CV 0.7201 | public **0.79382** (`58968348`) — overfit to draw set |
| 15 | K6 + CSP/covariance blend | CV 0.7008 | public **0.77618** (`58923992`) |
| 16 | Dense 0.10 s crops + α 0.1/0.3 (`finereg`) | CV **0.7375** | public **0.80508** (`58991718`) |
| 17 | Realisation | best-CV model ≠ best-public model (0.7375 vs 0.7180 CV; 0.80508 vs 0.81488 public) | selection problem named |
| 18 | pyRiemann/runtime checks; `openpyxl` missing in the fraud-research venv (`ModuleNotFoundError`) | — | env fix |
| 19 | α on the **standard** cache (`stdreg`, 12 draws) | CV 0.7237 | public **0.81123** (`58999276`) |

### Day 2–3 — the α ladder (the productive stretch)

| # | Step | Result | Δ |
|---|---|---|---|
| 20 | TTA by time-shift | 0.7255 → 0.7123 → 0.7100 monotone worse | refuted |
| 21 | Band sweep (after Nyquist correction: wide 10–90, high 40–90) | 0.6996 / 0.7091 / 0.7093 / 0.6923 / 0.7068 | refuted |
| 22 | OVR-CSP counts | 2/1 **0.7193**; 3/1 0.7148; 4/2 0.7108; 2/2 0.7105 | shipped config optimal |
| 23 | `fine18` 18 draws, α 0.1/0.3 | CV 0.7331 | self-gated, not submitted |
| 24 | `fine18b` α 0.3/1.0 | CV 0.7418 | public **0.80508** (`59012077`) |
| 25 | **`fine18c` α 1.0/3.0** | CV **0.7469** | public **0.81812** (`59025799`) ← **best** |
| 26 | `fine18d` α 3.0/10.0, ungated on user request | CV 0.7294 | public **0.78602** (`59033372`) |
| 27 | γ sweep | γ .25/.5 → 0.7442 → public **0.80624** (`59031776`); γ 2/4 0.7039 | refuted |
| 28 | `gl_a13` (γ .25/.5 × α 1.0/3.0) | CV **0.7536** (CV best) | public **0.80060** (`59051295`) |
| 29 | `smoothvar` | unknown CV | public **0.81812** (`59051164`) — **byte-identical to fine18c** |
| 30 | Bootstrap over recordings | absolute SD **0.0670**, CI [0.591, 0.851]; **paired Δ SD 0.0031** | measurement fixed |
| 31 | Fold-holdout α | folds 0–2 +0.0102; folds 3–6 **−0.0001** | α gain is fold-specific |

### Day 3–4 — refutations

| # | Step | Result | Δ |
|---|---|---|---|
| 32 | Nyström KRR | 0.577 / 0.622 / 0.632 (r=500/1000/2000) vs exact 0.7193 | refuted |
| 33 | `fulldense` (no draws) | 0.6096 vs 0.7536 | draws = class balancing |
| 34 | Channel-gain augmentation | 0.6796 vs 0.7091 (equal-n) | refuted |
| 35 | Hierarchical rest-vs-gesture | 0.5549 vs 0.6983 | refuted |
| 36 | `exp_blockw`, early fusion | 0.7080 / 0.7022 / 0.7064; fusion 0.7022 | refuted |
| 37 | `stride05` (26,830 windows) | 0.7367 vs 0.7469 | refuted |
| 38 | α bracket a15/a20 | 0.7417 / 0.7310 | peak stays 1.0/3.0 |
| 39 | Blend setA+fine18c, **first attempt** | 233/348 rows misaligned | public **0.48458** (`59075484`) ✗ |
| 40 | Blend rebuilt with aligned ids | no gain | public **0.81488** (`59075510`) |
| 41 | OOD test (PCA-20 NN ratio) | 1.14 overall; test_2 **1.28** | no shift |
| 42 | Class-balance analysis | raw pool 14.9 % rest; draws **48.7 %**; prior shift **−0.001** | no-op + banned |
| 43 | Majority vote across 8 submissions | — | public **0.80624** (`59127410`) |
| 44 | `alpha_path_bc` | — | public **0.81373** (`59127005`) |

### Day 5 — the final campaign (this context window)

| # | Step | Result | Δ |
|---|---|---|---|
| 45 | Deep EDA: per-recording F1, margins | F1 0.293–0.984 (sd 0.255), corr(kurtosis) **−0.54**, corr(log RMS) −0.16; margin<0.1 = 133 windows (19 %) at 42 % acc | diagnostic |
| 46 | `exp_clip` winsorisation | 8.0 → 0.7091; **4.0 → 0.7247**; 16.0 0.7029; 32.0 0.7032; none 0.7012 | **+0.0157** CI [+0.0017,+0.0307] **P=0.985** |
| 47 | `exp_clip2` | 4.0 0.7247; 3.0 0.7080; 2.0 0.7105; 1.5 0.7080 | sharp optimum |
| 48 | `clip4-18` kernel | CV **0.7457** | public **0.81157** (`59162072`) −0.0066 |
| 49 | `exp_clip3` | tn clip 0.7212; MAD arm NaN | refuted |
| 50 | `exp_scale` | q=.50 0.7247; **q=.35 0.7302** (+0.0055, P=0.81); q=.25 0.7270; q=.65 0.7144 (P=0.035) | suggestive |
| 51 | `clipq-18` | CV 0.7413 | not submitted |
| 52 | `exp_imuclip` | k=3 0.7306; k=5, k=8 **+0.0000, CI [0,0]** | zero change |
| 53 | `exp_eda3` | cross-recording 10-NN purity **0.490** (chance ≈0.30); 4 recordings **100 % rest**; Fisher: rest-point 75.4 < pinch-thumbup 82.4 < rest-pinch 196.6 < rest-fist 432.1 | diagnostic |
| 54 | within-file decoding | recs 5/7/12/9 within-file **0.767–0.865** vs cross-file 0.49 | false lead |
| 55 | artifact stats | rec 7 137 RMS / p95-p50 1.68; rec 12 285/1.78; rec 5 731/5.69; rec 9 514/8.19; good rec 26 735/2.31 | not artifacts |
| 56 | `exp_align` / `exp_align2` | rank 0.7255; zscore 0.6918; whiten killed at 37 min; **block×file 0.7257, block×batch 0.7255** | granularity = 0.0002 |
| 57 | **Harness bug found** | `b2_ch_val777.npz` is ch-only; `tn` arm fed ch test features | baselines 0.7091 → true 0.7239–0.7257 |
| 58 | `exp_alpha_perfile` | weak 0.7239; strong 0.7106; per-file 0.7138 (P=0.23) | refuted |
| 59 | `apf` kernel | fixed 0.7450, per-file 0.7435, picks **{1.0:0, 3.0:702}** / test **{1.0:0, 3.0:348}** | refuted |
| 60 | `exp_setup` (setup detection) | 0.7255 → K=2 0.7239, K=3 0.7234, K=4 0.7152 | refuted |
| 61 | `std18` kernel | CV 0.7234 then **Killed** (float64 @29,448 rows) | abandoned |
| 62 | blend fine18c+clip4 | +0.0031 at w=.4, agreement 94.2 % | noise |
| 63 | **saturation audit** | smoothvar = fine18c **348/348**; clip4 = fine18c **340/348** yet −0.0065 | 1 row ≈ 0.0029 |
| 64 | test audit | test_2 62.1 % rest, conf 0.948, **0 thumb-up**; others 48–55 %, conf 1.10–1.46 | weak file located |
| 65 | public survey | Abinand_kv 74th (setup detection, §2.2 kurtosis), Anthoneo J 18th (**Kumo-Tabular**), LonelyLlama (EMG-EPN-612/Ninapro DB5), Rishabh V2 (OOF ≈0.65), Gobi (arsen + SHA256), Swandip 44th (doubts >0.85) | one new idea |
| 66 | Kumo CPU 800 ctx | CV **0.5966** | worse |
| 67 | Kumo T4 2500 ctx / 4 est | CV **0.7144** | +0.118 from context |
| 68 | blend 0.6·KRR+0.4·Kumo | CV **0.7588** (+0.0178, P=0.772), agreement 83.2 % | best CV |
| 69 | submitted | 10/348 rows changed | public **0.80281** (`59176658`) **−0.0153** |
| 70 | notebook published → 0 votes 7 h → **retitled with score** | `0.805 Aura EMG honest pipeline (why your CV lies)` | **1 vote** |
| 71 | close | **0.81812**, rank **146/458**, 3 slots unspent | — |

---

## 3. What worked

### 3.1 Adopting the audited public baseline (fastest single decision)
- **Idea:** use `arsen123/aura-emg-batch-csp-source` instead of building a pipeline from scratch.
- **Why:** it already implemented per-file gain scaling, covariance alignment, rank-Gaussianisation, four feature blocks and fold-safe CSP — all with a byte-reproducible submission hash.
- **Discovery:** surfaced in a web search while chasing the 0.94–1.00 gap; then verified by reproducing its numbers.
- **Attempts:** 1 (its own `58588374` = 0.76548 vs our 0.76326).
- **Settings:** contiguous guided-only 1.4 s crops; EMG 256 points; IMU 64 interpolated; 627 handcrafted + 370 tangent + 540 multiscale + 72 OVR-CSP features; SVC C=4 in two views, shrinkage LDA, LightGBM, fixed soft-vote weights 3,2,1,1.

### 3.2 Draw structure + α scaling (the only lever that moved the leaderboard)
- **Idea:** sample many draws, each taking one crop per guided run; raise the ridge penalty with draw count.
- **Why:** overlapping dense crops (~75 % overlap) make K near-singular; and one-crop-per-run reproduces the protocol's class composition (draw-sampled training is **48.7 % rest** vs 14.9 % in the raw crop pool).
- **Discovery:** a 0.10 s stride cache collapsed single views to 0.47, which exposed the conditioning problem; α was then swept.
- **Attempts:** 6 (0.1/0.3 → 0.3/1.0 → **1.0/3.0** → 3.0/10.0 → 1.5/5.0 → 2.0/6.0).
- **Settings:** 18 draws, α 1.0/3.0, γ ∈ {.5,1}, two views averaged, per-file MMD source weights, per-file smoothing. CV **0.7469**, public **0.81812**.

### 3.3 Two per-file normalisation views
- `ch`: divide each channel by the per-file median window std. `tn`: divide by the cross-channel std at each time point.
- Removes electrode-gain differences up to ~2400× using only same-file statistics (allowed by the FAQ). Averaging both views is in every good model.

### 3.4 Per-file probability smoothing
- Blend each window with its two nearest neighbours in (run-id, multiscale-cov, √p) space, weighted `exp(-D/.5)·(confidence+.05)`.
- Worth ≈+0.01 CV on good configs (0.7360 → **0.7469** for fine18c).

### 3.5 Paired bootstrap (the measurement fix that made everything else readable)
- Absolute SD **0.0670** ⇒ every difference looks like noise. Paired Δ SD **0.0031** ⇒ a real gain needs ~0.006.
- Appeared first in §"bootstrap over recordings" and was used for every later verdict.

### 3.6 Prediction-diff / saturation audit
- `smoothvar` vs `fine18c`: **348/348 identical**; `clip4` differs on **6 rows** and loses **0.0065**.
- Established 1 row ≈ 0.0029 LB and that the model family was saturated.

### 3.7 Public-notebook titling
- 0 votes over ~7 h as "Aura EMG public pipeline"; **1 vote** shortly after the title became `0.805 Aura EMG honest pipeline (why your CV lies)`.

---

## 4. Mistakes (full audit)

### M1. CV/leaderboard mismatch treated as noise
- **What:** four CV-positive changes lost on the LB — clip4 CV 0.7457→LB **0.81157**; Kumo CV **0.7588**→LB **0.80281**; majority vote →0.80624; gl_a13 CV-best 0.7536→0.80060.
- **Root cause:** 702 CV windows over **12 recording units**; LB rows dominated by test_3 (110/348 = 32 %). CV re-ranks near-ties the LB scores differently.
- **Noticed after:** the fold-holdout test showed α was fold-specific (folds 3–6 −0.0001); the Kumo result made it conclusive.
- **Cost:** 3–4 submissions, ~6 h.
- **Rule:** CV is a filter, not a selector; once candidates agree >94 % on rows, only the LB decides.

### M2. Silent harness bug (view mismatch) — the most expensive error
- **What:** `run/b2_ch_val777.npz` holds **ch** features only; the local harness used it as the test side for **both** views, so the `tn` arm trained on tn features and was evaluated on ch features.
- **Cost:** every local 6-draw baseline depressed from a true **0.7239–0.7257** to **0.7091**; manufactured two fake breakthroughs (clip +0.0157, joint normalisation +0.0164) that both vanished at 18 draws.
- **Noticed after:** ~8 h, while running a 2×2 factorial for a different purpose.
- **Fix:** per-view test features; assert the eval file's view matches the arm.
- **Rule:** a local harness must reproduce a known kernel score before any delta is trusted.

### M3. Wasted / invalid submissions (5 slots, 0 gains)
| ref | file | problem | score |
|---|---|---|---|
| 59075484 | blend_setA_fine18c | 233/348 rows misaligned (`fine18c_test.npz['ids']` is in test-file order `a0003, a0008…`, not sample order) | **0.48458** ✗ |
| 59075510 | blend rebuilt | scored exactly setA alone | 0.81488 |
| 59127410 | vote majority | weaker | 0.80624 |
| 59162072 | clip4 | clip didn't transfer | 0.81157 |
| 59176658 | Kumo blend | 10 rows changed, 5 wrong | 0.80281 |

**Rule:** assert `ids == sample_submission.action_id` order before writing; print the row-diff vs the incumbent; if <20 rows change, expect ±0.006 and skip.

### M4. Wrong mechanistic assumptions
| Assumption | Reality | Killed by |
|---|---|---|
| Duration/energy separates rest vs gesture | centred-RMS threshold **0.559** mean (chance 0.50); separation z **+0.06**; notch makes it 0.533/0.500 | leak-mechanics tests |
| DC drift is a usable clock | pc1+ **0.386**, ch2 sign positive in only 17/28 files | clock test |
| Boundary order recovery ≈94 % (as the notebook claimed) | our solver: mean **0.391**, median 0.333 (max 0.967) | order.py |
| Artifacts cause the 4 bad recordings | recs 7 and 12 are the **cleanest** (p95/p50 1.68, 1.78; kurtosis ~0.1) yet fail | artifact stats |
| Strong ridge collapses them | α=3.0 keeps them 0.63/0.93/0.85/0.58 | `exp_alpha_perfile` |
| Per-file α rescues them | picks {1.0:0, 3.0:**702**}; test {1.0:0, 3.0:348} | `apf` kernel |
| Setup/alignment borrowing helps | K=2 0.7239, K=3 0.7234, K=4 0.7152 | `exp_setup` |
| Clip transfers to 18 draws | CV 0.7457, LB 0.81157 | `clip4-18` |
| Public best was 0.82129 | LB top **0.97198**; 0.82129 was one team's disclosed run | leaderboard read |
| Within-file 0.83 ⇒ alignment failure | feature rank-std 0.94, zero constant features | collapse check |

### M5. Tooling / environment errors
| Error | Consequence | Fix |
|---|---|---|
| 12-draw distance matrix ≈3 GB each | `exit=137` OOM (TTA, CPS, gain, Nyström) | 6 draws + float32 |
| `exp_csp` died with no traceback | ~40 min | OOM; rerun smaller |
| `sw.prepare` recomputed its CSP basis | sweep would have been a **no-op** | `prepare_with_W` |
| `cdist` fed to a squared-Euclidean÷n_dims distance | `exp(-2500)` underflow → flat **0.1092** | plain `cdist` |
| `pkill -f exp_tta.py` | killed the agent's own shell (−15 then −9) | PID-targeted `kill` |
| `write_file` refused overwrite of `exp_aug.py` | blocked | fresh filename |
| whitespace-mismatched gate-removal patch | silent no-op, pushed twice | explicit substring asserts |
| `std18` from the `finereg` lineage (no float32) | **Killed** after CV 0.7234 | abandoned |
| MAD normalisation | `invalid value encountered in log` → NaN | killed; MAD can be 0 on quiet windows |
| `exp_align` test dict lacked `g` | `KeyError: 'g'` twice | `dict(vt, g=…, batch=…)` |
| `source_weighted` imported from `source/` | `ModuleNotFoundError` (it lives in the repo root) | fix `sys.path` |
| Colab `colab download` has no `-o` | arg error | positional args |
| Colab kaggle CLI too old for OAuth | `ValueError: Missing username in configuration` (kaggle.json held only a `competition` key; real auth is `credentials.json` with `access_token/refresh_token`) | `pip install -U kaggle` |
| `TableTensor` rejects `aten.detach` **and** `aten.to_dense` | two failed runs | `out.to_pandas()` |
| `to_pandas()` columns ordered `['1','0']` | would have **silently permuted all labels** | integer class codes + select by name |
| 2500 × 1609 context on CPU | swap-thrash (2.6 GB of 4 GB swap), silent kill | Colab T4 |
| Colab val file has different recording ids | per-recording breakdown printed `nan` there | cosmetic |

### M6. Unverified claim carried too long
- "A public **0.82129** reproduction exists" — **no public kernel does**; the run was private. ~1 h spent. Rule: verify the artifact exists before planning work around it.

### M7. Over-engineering
- ~50 experiments against a **saturated** prediction set (`smoothvar` ≡ `fine18c` on all 348 rows). A saturation audit early would have redirected the whole session.

### M8. Misreading the leaderboard scale at the start
- Day 1 showed two teams at **1.00000** (leak-based). Treating 0.94–1.00 as the target cost time; the host's own FAQ says near-perfect is unrealistic, and the honest public band was ~0.76–0.82.

---

## 5. Research methods (ranked by payoff ÷ time)

| Rank | Method | Payoff | Notes |
|---|---|---|---|
| 1 | **Paired bootstrap over the existing eval set** | decisive | 0.0670 → 0.0031 threshold |
| 2 | **Prediction-diff / saturation audit** | decisive, 10 min | 348/348 identical; 6 rows = 0.0065 |
| 3 | **Reading the leak notebook + verifying its claims** | high (orientation) | 4 leaks quantified; also showed an honest model ≈0.54 gesture accuracy |
| 4 | **Reproducing a public baseline's own CV** | high | gave a trustworthy floor and a code hash |
| 5 | **Error decomposition (per-recording, margin bands)** | good | located 42 % of errors in 4 recordings |
| 6 | **Equal-n ablation controls** | good | separated augmentation from sample count |
| 7 | **Adversarial/OOD validation** | good, cheap | 1.10–1.28 vs ≥2 threshold |
| 8 | **Deadline-day disclosure scan** | 1 real idea | Kumo-Tabular (18th); setup detection (74th) |
| 9 | **Hyperparameter sweeps** | low post-saturation | each landed on the shipped optimum |
| 10 | **Literature search (pinch/rest)** | low | confirmed onset/offset noise, no mechanism |

**Wasted:** hunting a non-existent reproduction; the whiten arm (37 min); rerunning `std18`; Colab diagnostics with mismatched ids; re-deriving the leak's clock/energy/order from scratch (the notebook had already published the numbers).

---

## 6. Dead paths

| Direction | Evidence | ≤30-min kill test |
|---|---|---|
| Leak: duration → rest/gesture | separation z +0.06, threshold acc 0.559 | 1 threshold sweep on crop RMS |
| Leak: DC/frequency clock | pc1+ 0.386, sign unstable (17/28, 9/28) | Spearman vs segment start on one column |
| Leak: boundary order recovery | mean 0.391 vs claimed 0.94 | run the notebook's own solver on 3 files |
| TTA (time shift) | 0.7255→0.7123→0.7100 | 1 arm |
| Bands | 0.6923–0.7093 | 3 arms |
| CSP counts | 2/1 best | 4 arms with a fixed `W` |
| Nyström | 0.632 @ r=2000 vs 0.7193 | check effective rank vs n |
| No-draw | 0.6096 vs 0.7536 | 1 arm |
| Channel-gain aug | 0.6796 vs 0.7091 | 1 equal-n arm |
| Hierarchical two-stage | 0.5549 vs 0.6983 | 1 arm |
| Block weighting / early fusion | ≤0.7080 | 1 arm each |
| 0.05 s stride | 0.7367 vs 0.7469 | 1 kernel |
| IMU likelihood arbitration | 0.56–0.62; targeted +0.0015 (ns) | count the near-tie band: **25** windows |
| Clip winsorisation | +0.0157 @6 draws, −0.012 @18 | predict substitution before running |
| Scale quantile | +0.0055 (P=0.81) | 2 arms |
| IMU clip | **zero** change at k=5/8 | diff predictions, not scores |
| Normalisation granularity | 0.0002 spread | 2×2 factorial |
| Per-file α | 702/702 pick α=3.0 | read pick counts first |
| Setup detection | 0.7239 → 0.7152 as K grows | 2 arms |
| Log-Euclidean | 0.7081 vs 0.7091 | 1 arm |
| Prior shift | −0.001 and FAQ-banned | read the FAQ |
| Kumo alone / blended | CV 0.7144 / 0.7588 → LB 0.80281 | 1 GPU run + 1 submission only if >50 rows change |

---

## 7. Faster discovery (ideal path, ~1 day)

1. **0:00–0:30 — read the leak notebook and the FAQ first.** Write down the 4 leaks and the 4 bans; decide, on the record, to skip leaks (the host tests live single windows).
2. **0:30–1:00 — adopt the audited public package and reproduce one of its submission hashes.** This is the floor (0.76548).
3. **1:00–1:20 — measurement first.** Bootstrap by recording; compute the paired SD (≈0.003) and the per-row LB value (0.0029). Write the ship/stop rule.
4. **1:20–3:30 — the one lever that works:** dense 0.10 s cache → 18 draws → α ∈ {0.1/0.3, 0.3/1.0, **1.0/3.0**, 3.0/10.0} → both views → smoothing. Stop at CV 0.7469 / LB 0.81812.
5. **3:30–3:50 — saturation audit.** Diff candidates; if identical, stop tuning.
6. **3:50–5:30 — error decomposition:** per-recording F1, margin bands, confusion pairs, OOD ratio, test-file audit.
7. **5:30–6:30 — deadline-day disclosures only.** Extract new *components* (pretrained models, external corpora), never new hyperparameters.
8. **6:30–7:00 — one decorrelated candidate, one submission**, gated on >50 changed rows and >3 SD.
9. **Stop and hold.**

---

## 8. Reusable patterns

### 8.1 Paired bootstrap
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
```

### 8.2 Saturation audit
```python
assert np.array_equal(ids_a, ids_b)
n = int((pred_a != pred_b).sum())
print(f'{n}/348 rows differ -> LB swing <= {n/348:.4f}')   # 0 identical, <20 coin flip, >50 real candidate
```

### 8.3 Harness oracle
```python
assert val_view == arm_view            # the bug that cost 8 h
assert abs(local_cv - known_kernel_cv) < 0.01
```

### 8.4 Probability-matrix sanity
Shuffle the rows: macro-F1 must collapse (0.7360 → **0.1411** observed). Catches row-order bugs.

### 8.5 Kumo-Tabular recipe (exactly what worked)
```python
tab = sdm.TableTensor.from_pandas(df=dfc, stypes=sdm.infer_stypes(dfc, overrides={'target':'categorical'}), device=dev)
q   = sdm.TableTensor.from_pandas(df=dfq, stypes=sdm.infer_stypes(dfq), device=dev)
m   = sdm.models.KumoTabular(task='classification', size='medium', device=dev)
with torch.no_grad():
    pr = m(x_context=tab.drop_columns('target'), y_context=tab['target'], x_query=q, num_estimators=4)
P = pr.to_pandas()[[str(c) for c in range(6)]].to_numpy('float32')
```

### 8.6 Colab plumbing
```bash
colab new -s aura4 --gpu T4
colab exec -s aura4 --timeout 900 -f script.py --env NCONTEXT=2500 --env NEST=4
colab download -s aura4 /content/src/out.npz ./out.npz
# in-VM: pip install -U kaggle  (old CLI cannot read OAuth credentials.json)
```

### 8.7 Submission preflight
`len==348` · ids equal to `sample_submission.action_id` in order · no NaN · sane class mix (winner ≈ rest .54) · printed diff vs incumbent · message states CV and what changed.

### 8.8 Kaggle title/slug
`kaggle kernels push` requires the title to slugify to the id (else HTTP 400). Renaming keeps the id; the slug moves with the title.

---

## 9. Open questions

1. **Why do recordings 5, 7, 12, 9 predict 100 % rest at 18 draws while decoding at 0.77–0.86 within-file?** Verified real (row-shuffle → 0.1411); ruled out amplitude, artifacts, feature collapse, α, per-file α and cluster alignment. **Unknown.** Test first: per-class MMD of those files against the training rest set.
2. **Does a 5000–9000-row Kumo context close the gap?** 800→0.5966, 2500→0.7144; untried beyond 2500.
3. **Would a margin-gated Kumo blend (only where KRR margin <0.1) beat the flat 0.6/0.4 blend?** Untested.
4. **Is `thumb-up` present in test_2?** It predicts zero there (62.1 % rest, conf 0.948, OOD 1.28). Unknown.
5. **Do the 1.00000/0.97 entries survive live verification?** Unknown; a 44th-place team publicly doubts >0.85.
6. **Would external pretraining (EMG-EPN-612 CC BY 4.0, Ninapro DB5 CC BY-ND 4.0) transfer?** Never attempted (disclosed by LonelyLlama, 63rd).
7. **Why was the retitled notebook still RUNNING at the deadline?** Unknown; outputs may not have refreshed.

---

## 10. Skill candidates

1. **When a local harness disagrees with a known kernel score by >0.01, stop and fix the harness, because otherwise every delta is measured against a broken baseline** (two fake +0.016 "breakthroughs" here).
2. **When validating any model change, use a paired bootstrap over groups, because the paired SD (0.0031) is 20× tighter than the absolute SD (0.0670) and only the former decides.**
3. **When two candidates produce identical test predictions, switch from tuning to new mechanisms immediately, because the model is saturated and no hyperparameter can move the score.**
4. **When a submission changes <20 of 348 rows, skip it unless the CV gain exceeds 3 SD, because the entire bet is worth ±0.006 (one row = 0.0029).**
5. **When a gain appears at one data scale, re-test at the production scale before believing it, because regularisation substitutes for data (clip +0.0157 @6 draws → −0.012 @18).**
6. **When using a pretrained in-context classifier, scale the context before judging it, because 800→2500 rows moved CV by +0.118.**
7. **When a wrapper tensor rejects `detach`/`to_dense`, convert via its documented method and select columns by name, because `to_pandas()` returned `['1','0']` and positional indexing would silently permute labels.**
8. **When blending, assert id order against `sample_submission` before writing, because a misaligned blend scored 0.48458 and burned a slot.**
9. **When the LB top is far above what the host calls realistic, benchmark against the honest band and the measured information ceiling, because 33 teams were ≥0.90 against a 10-NN label purity of 0.49.**
10. **When publishing for upvotes, put the score in the notebook title, because 0 votes over 7 h became 1 vote after the retitle.**
