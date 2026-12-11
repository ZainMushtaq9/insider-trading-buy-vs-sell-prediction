# Phases 5+6 — Model Selection & Validation — Project 64: Insider Trading — BUY vs SELL Prediction

- **Date:** 8 Dec 2026
- **Worker:** Phases 5+6 worker (parent coordinator 0eb536b7)
- **Scope:** model selection (Phase 5) and training/validation verification (Phase 6), on the
  Phase 2/3/4 record. Originals never modified; no original file was written to.
- **Method:** (a) independent refit of **all four model rows on the ORIGINAL features and on
  the CORRECTED features** (strict `< t` cluster bound) by executing the notebook's own cells
  0–28 in-process (`64-insider-trading-original.ipynb` and `working/64/64-corrected.ipynb`)
  with `~/workspace/venv_nb/bin/python` (scikit-learn 1.9.1, NumPy 2.5.5, XGBoost 3.4.1,
  LightGBM 4.7.0 — the same environment as the Phase 3 local run), using the project's own
  protocol (median imputer + StandardScaler + one-hot inside the pipeline; 3-fold
  TimeSeriesSplit on train only; time split train pre-Oct-2026 40,986 / test Oct+ 31,930;
  seed 42; `n_jobs=2` — results are identical to `n_jobs=-1`, only slower under the
  concurrently running 63 Phase 12 job); (b) Wilson score CIs (z = 1.96), bootstrap
  macro-F1 CIs (2,000 resamples, seed 42, percentile method) and bootstrap ROC-AUC CIs
  (1,000 resamples, seed 42); McNemar tests (continuity-corrected χ² + exact binomial
  two-sided, Bonferroni α = 0.0083 for 6 pairs); (c) audit-computed feature-group
  ablations on the CORRECTED features (fit+test only, all four models — this phase's own
  measurement, not project output); (d) audit-computed calibration (log-loss / Brier /
  ECE-10) from predicted probabilities; (e) same-timestamp sensitivity, per-country
  breakdown, 7-day embargo sensitivity (subset scoring + retrain with the gap), seed
  stability (5 seeds, fit+test only), winner's-curse bootstrap (2,000 resamples),
  scaler-before-CV isolation (follow-up script). No notebook was re-executed; no download.
  Analysis script: `~/workspace/master-research-audit/working/64/phase5_6_analysis.py`
  (elapsed 1,761 s), results `phase5_6_results.json`, refit table
  `phase5_6_refits.csv`, predictions `phase5_6_predictions.npz`, log
  `phase5_6_analysis.log` (+ `phase5_6_analysis_stdout2.log`); scaler isolation
  `phase5_6_scaler_check.py` (results folded into `phase5_6_results.json` under
  `scaler_before_cv_check.isolation`).
- **Headline verdict: every stored number reproduces to 0.0000 — the original 0.8419 and the
  corrected ~0.79 are both real, exactly reproducible measurements — but the original 0.8419
  is a same-batch artefact and the corrected ranking flip is not significant. Scoring the
  ORIGINAL-feature models only on the 12,949 test rows with no same-timestamp prior filing
  gives XGBoost 0.7938, within 0.2 points of the CORRECTED full-test 0.7919: two independent
  routes to ~0.79. On corrected features the no-batch subset scores the same as the full
  test set (deltas ≤ 0.6 points), so the fix works and the corrected headline does not
  depend on batch rows. The corrected winner, LightGBM 0.7935 (Wilson 95% CI 0.789–0.798),
  beats XGBoost 0.7919 by 51 test rows — McNemar p = 0.28, not significant; the CV ranking
  picks XGBoost instead (0.8177 vs 0.8159), and seed 2 flips the test ranking back to
  XGBoost. The honest headline is LightGBM test 0.7935 as a point estimate, with XGBoost
  statistically tied. The model is wildly uneven by country (US 0.9271 vs Japan 0.5848;
  worse than the per-country majority baseline in Brazil), and selection is by test
  accuracy — there is no validation split in this project at all.**

## 0. Read-this-first: what is project output and what is audit-computed

Every number in §§1–2 below is a **project** measurement unless labelled audit-computed:
the §1 refit reproduces the project's own stored values (original notebook + corrected
notebook, Phase 3) to 0.0000 on every metric, including every CV fold — so the refit table
is simultaneously an independent reproduction and the project's own numbers. The
audit-computed layers are: (i) **per-fold CV scores the project never printed** — the
staged `results_summary.csv` records means only, and Phase 3 recorded corrected folds only
for XGBoost/LightGBM; the RandomForest and LightGBM original folds and all four corrected
folds for LR/RF are first measured here; (ii) **the corrected LR/RF full metric rows**
(train 0.8060/0.8133, precision/recall/F1, confusion matrices — Phase 3 reported only
test/CV/ROC-AUC for those two); (iii) **CIs, McNemar, calibration, ablations,
same-batch sensitivity, per-country breakdown, embargo sensitivity, seed stability and the
winner's-curse estimate**, which exist nowhere in the project. They are labelled
audit-computed until Phase 12 folds them into the final notebook.

**Two method notes from this phase's own execution, recorded so Phase 10/12 do not repeat
them.** (1) The first analysis run was killed mid-way after its CI section produced a wrong
number (orig LR accuracy 0.7220): the original and corrected notebooks sort the clean set
differently (original: default quicksort; corrected: `kind="stable"`), so the two test sets
are the same 31,930 rows in a different order — orig vs corr `y_test` agree in only 75.96%
of positions. Every downstream statistic must use its own version's `y_test` / country /
`filed_dt`. The rerun stores per-version arrays (`Y_TEST`, `TEST_COUNTRY`, `TEST_FILED`)
and all sections below use them; the wrong CI values were discarded with that run, and the
refit numbers (computed within each version's own namespace) were unaffected. (2) The rerun
shared the machine with the 63 Phase 12 final-notebook run for its first ~half (RF fits
took 157–224 s vs 105.6 s in Phase 3); the 63 kernel finished before the ablations. Total
elapsed 1,761 s.

## 1. All tried models — reproduced and tabulated (original AND corrected features)

Every row below was reproduced **exactly** (all deltas 0.0000 to 4 decimals, including every
CV fold that the project recorded) by the independent refit. The four rows are therefore no
longer merely "stored-output values" — they are stored values now independently reproduced
bit-for-bit on this machine and library stack (no version effect anywhere, as Phase 3
already found for the original notebook).

### 1.1 Original features — refit (train 40,986 / test 31,930)

| Model | Train acc | CV mean ± std (pop.) | CV folds | CV ROC-AUC (folds) | Test acc | P / R / F1 | Test macro-F1 | Test ROC-AUC | Correct (n=31,930) |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost (300 trees, depth 5, lr 0.05, subsample 0.8) — published best | 0.9011 | **0.8689 ± 0.0117** | 0.8836, 0.8551, 0.8679 | 0.9511 (0.9562, 0.9437, 0.9535) | **0.8419** | 0.8219 / 0.8733 / 0.8468 | 0.8418 | 0.9371 | 26,883 |
| LightGBM (300 iters, 31 leaves, lr 0.05, balanced) | 0.9082 | 0.8682 ± 0.0077 | 0.8767, 0.8581, 0.8698 | 0.9508 (0.9545, 0.9454, 0.9527) | 0.8396 | 0.8003 / 0.9054 / 0.8496 | 0.8389 | 0.9352 | 26,809 |
| RandomForest (300 trees, depth 8, balanced_subsample) | 0.8680 | 0.8389 ± 0.0218 | 0.8615, 0.8095, 0.8458 | 0.9233 (0.9408, 0.9036, 0.9253) | 0.8167 | 0.7550 / 0.9381 / 0.8366 | 0.8139 | 0.9098 | 26,077 |
| Logistic Regression (L2, C=1.0, balanced) | 0.8497 | 0.8223 ± 0.0072 | 0.8145, 0.8205, 0.8318 | 0.9116 (0.9005, 0.9138, 0.9203) | 0.8100 | 0.7614 / 0.9033 / 0.8263 | 0.8083 | 0.8975 | 25,863 |

Deltas vs the staged `results_summary.csv` and the stored notebook outputs: **0.0000 on every
cell** — train, CV mean, every CV fold, test, precision, recall, F1, ROC-AUC, for all four
rows. The RandomForest and LightGBM CV folds are first printed here (the staged CSV records
means only; Phase 3's selection check printed them for LR only). Confusion matrices
reproduce exactly (XGBoost [[12930, 3023], [2024, 13953]]).

### 1.2 Corrected features (strict `< t` cluster bound) — refit

| Model | Train acc | CV mean ± std (pop.) | CV folds | CV ROC-AUC (folds) | Test acc | P / R / F1 | Test macro-F1 | Test ROC-AUC | Correct (n=31,930) |
|---|---|---|---|---|---|---|---|---|---|
| **LightGBM — corrected best** | 0.8923 | 0.8159 ± 0.0137 | 0.8324, 0.7989, 0.8162 | 0.9133 (0.9204, 0.9013, 0.9181) | **0.7935** | 0.7471 / 0.8880 / 0.8115 | 0.7917 | 0.8998 | 25,338 |
| XGBoost | 0.8779 | **0.8177 ± 0.0191** | 0.8354, 0.7911, 0.8265 | 0.9154 (0.9260, 0.8987, 0.9214) | 0.7919 | 0.7675 / 0.8380 / 0.8012 | 0.7915 | 0.8983 | 25,286 |
| Logistic Regression | 0.8060 | 0.7819 ± 0.0121 | 0.7967, 0.7670, 0.7820 | 0.8765 (0.8824, 0.8671, 0.8798) | 0.7606 | 0.7070 / 0.8908 / 0.7883 | 0.7565 | 0.8670 | 24,287 |
| RandomForest | 0.8133 | 0.7771 ± 0.0172 | 0.8007, 0.7603, 0.7703 | 0.8805 (0.9026, 0.8577, 0.8814) | 0.7525 | 0.6827 / 0.9442 / 0.7924 | 0.7430 | 0.8667 | 24,028 |

Deltas vs the Phase 3 corrected run: **0.0000 on every recorded cell** (test/CV/ROC-AUC/F1
for XGBoost/LightGBM; test/CV/ROC-AUC for LR/RF). New here: the corrected LR/RF full rows
(train, precision, recall, F1, macro-F1, confusion matrices — LR [[10054, 5899], [1744,
14233]], RF [[8943, 7010], [892, 15085]]) and the corrected LR/RF CV folds and CV ROC-AUC
folds. Corrected LightGBM confusion matrix [[11151, 4802], [1790, 14187]] reproduces Phase 3
(SELL precision/recall 0.86/0.70, BUY 0.75/0.89); corrected XGBoost [[11897, 4056], [2588,
13389]] (SELL 0.82/0.75, BUY 0.77/0.84).

Notes:
- **The ranking flips, by 0.16 points.** LightGBM 0.7935 vs XGBoost 0.7919 on test (52 rows),
  but XGBoost leads on CV (0.8177 vs 0.8159, 0.18 points) and on CV ROC-AUC (0.9154 vs
  0.9133). The two rankings disagree about the winner — see §5.2/§5.5. The flip is a
  point-estimate ranking, not an established superiority.
- **All four models drop 4.6–6.4 points** from the same-batch fix (LR −4.94, RF −6.42,
  XGB −5.00, LGBM −4.61). The drop is uniform across model families, which is what a
  removed feature signal looks like, not a model-specific artefact.
- **No model reached 90% in either version.** Best original 0.8419, best corrected 0.7935.
- **Baselines (unchanged in both versions):** majority 0.4996, per-country majority 0.7060.
  The corrected best beats the per-country baseline by 8.75 points (was 13.59) — the
  same-batch signal was worth over a third of the model's edge over that baseline.
- **CV fold spread is real:** corrected folds span 4.4 points (XGBoost 0.7911–0.8354), 4.0
  (RF), 3.4 (LGBM), 3.0 (LR). Fold 2 is the weakest fold for **all four** corrected models
  (0.7911 / 0.7989 / 0.7603 / 0.7670) — the middle validation window is the hardest slice of
  train, in both versions (original fold 2 is also weakest for XGB/LGBM/RF).
- **Train–test gaps widen after the fix (§5.4):** LGBM 0.0686 → 0.0988, XGBoost 0.0592 →
  0.0860, RF 0.0513 → 0.0608, LR 0.0397 → 0.0454. The CV–test gaps stay small (0.0213–0.0258
  corrected), so the test score still sits just below CV — no test optimism.
- The "±" values above are the population std of the three folds, computed here from the
  printed folds; the project itself reports CV means only, with no spread at all.

### 1.3 The corrected headline, stated with its uncertainty

LightGBM test accuracy **0.7935** (n=31,930; Wilson 95% CI 0.789–0.798), macro-F1 0.7917
(bootstrap 95% CI 0.787–0.796), ROC-AUC 0.8998 (bootstrap 95% CI 0.897–0.903). XGBoost is
statistically tied at 0.7919 (Wilson 0.787–0.796). The CIs are narrow — n=31,930 — so the
0.8419 → 0.7935 drop (−4.84 points for the best model) is overwhelmingly significant as a
difference between feature versions, while the 0.16-point LGBM–XGB gap inside the corrected
version is not (§5.2).

## 2. Leakage analysis — how much of 0.8419 was same-batch signal

### 2.1 Same-timestamp exposure in test

18,981 of 31,930 test rows (59.4%) have at least one same-timestamp prior filing by the
same issuer; 14,299 (44.8%) have one by the same insider. The test set is therefore
majority batch-exposed — a same-batch sensitivity is not a corner case, it is the
representative case.

### 2.2 Same-batch sensitivity — score on test rows with NO same-timestamp prior filing

| Version / model | Full test acc | No-batch acc (n=12,949) | Δ | Batch-only acc (n=18,981) | No-batch ROC-AUC |
|---|---|---|---|---|---|
| Orig XGBoost | 0.8419 | **0.7938** | **−0.0481** | 0.8748 | 0.8957 |
| Orig LightGBM | 0.8396 | **0.7913** | **−0.0484** | 0.8726 | 0.8949 |
| Orig RandomForest | 0.8167 | 0.7709 | −0.0458 | 0.8480 | 0.8657 |
| Orig LogReg | 0.8100 | 0.7564 | −0.0536 | 0.8466 | 0.8513 |
| Corr XGBoost | 0.7919 | 0.7903 | −0.0017 | 0.7931 | 0.8953 |
| Corr LightGBM | 0.7935 | 0.7910 | −0.0025 | 0.7953 | 0.8962 |
| Corr RandomForest | 0.7525 | 0.7552 | +0.0027 | 0.7507 | 0.8625 |
| Corr LogReg | 0.7606 | 0.7545 | −0.0061 | 0.7648 | 0.8503 |

Reading:
- **On the original features, the headline collapses without batch-mates:** every model
  loses 4.6–5.4 points on batch-free rows, and batch-only rows score 0.85–0.87. The
  original 0.8419 is, to ~5 points, a same-batch score. The original-feature XGBoost
  no-batch accuracy (0.7938) independently reproduces the corrected full-test accuracy
  (0.7919) to within 0.2 points — two different routes to ~0.79, which is the strongest
  cross-check in this audit that the corrected headline is the honest one.
- **On the corrected features, the headline does not depend on batch rows:** no-batch
  deltas are −0.17 to +0.27 points (issuer flag). The strict `< t` fix works as intended —
  the corrected models earn their score on batch-free rows too. Under the stricter
  same-insider flag (n=17,631 no-batch rows) the corrected deltas are −0.26 to −1.22 points
  (LR −0.0122, XGB/LGBM −0.0071, RF −0.0026): a small residual, not leakage — the features
  are strictly past-only now, so the residual is a composition effect (batch rows differ
  in other features too, e.g. they concentrate in particular issuers/countries), and the
  batch-only rows still score slightly higher (XGB 0.8007 vs 0.7848 no-batch).
- The two known leak fields (`acquired_disposed`, `transaction_code`) remain excluded from
  modelling in both versions (Phase 2/3 verified); cluster features for test rows are built
  from strictly earlier filings only, including earlier test rows — legitimate past-only
  history, not leakage. The split itself is clean (no test filing in any train row's
  features; 0 exact duplicates in the clean set, Phase 2).

### 2.3 The corrected leakage story, in one paragraph

Phase 2 measured that 61.7% of all `prior7_buys` counts (77.4% in train) came from filings
at the exact same timestamp; Phase 3's strict-bound rebuild cost XGBoost 5.00 points. This
phase adds the row-level proof: the original models score 0.85–0.87 on batch-exposed test
rows and 0.76–0.79 on batch-free ones, while the corrected models score ~0.79 on both. The
same-batch signal was worth ~5 points of test accuracy and over a third of the edge over
the per-country baseline — and it is gone in the corrected version, by construction and by
measurement.

## 3. Per-country breakdown — audit-computed (Phase 4 open item 4)

No per-country test breakdown existed anywhere in the project, although country is the
dominant structure in the data (BUY share 0.182–0.916). The table below is this phase's
measurement (corrected features; test n=31,930 across 19 countries). Per-country majority
= max(BUY share, 1 − BUY share) for that country's test rows (derived arithmetic from the
reported BUY shares).

### 3.1 Corrected LightGBM (best) — top 5 countries by test volume + US + the weak spots

| Country | Test n | BUY share | Test acc | ROC-AUC | Per-country majority | Model − majority |
|---|---|---|---|---|---|---|
| **US** | 9,746 | 0.181 | **0.9271** | 0.9677 | 0.8188 | +0.1083 |
| KR | 5,780 | 0.675 | 0.7135 | 0.8016 | 0.6747 | +0.0388 |
| HK | 4,955 | 0.604 | 0.7007 | 0.7938 | 0.6040 | +0.0967 |
| JP | 2,755 | 0.512 | 0.5848 | 0.6404 | 0.5122 | +0.0726 |
| CA | 2,677 | 0.729 | 0.8465 | 0.8940 | 0.7292 | +0.1173 |
| GB | 1,390 | 0.905 | 0.9108 | 0.8189 | 0.9050 | +0.0058 |
| BR | 1,243 | 0.341 | 0.6404 | 0.6414 | 0.6589 | **−0.0185** |
| IN | 716 | 0.601 | 0.8492 | 0.9296 | 0.6006 | +0.2486 |

Corrected XGBoost agrees everywhere to within ~1 point (US 0.9237 / 0.9667, KR 0.7064 /
0.7972, HK ~0.70, JP ~0.58, CA ~0.84, GB 0.9101 / 0.8254, BR 0.6814 / 0.6277 — XGBoost is
4 points better than LightGBM in Brazil, the one country where they differ materially).

Reading:
- **The headline is a US story with a long tail of weak countries.** The US is 30.5% of
  test at 0.9271 accuracy / 0.9677 AUC; Japan (2,755 rows) is at 0.5848 / 0.6404 — barely
  above chance — and Brazil (1,243 rows) at 0.6404 / 0.6414. The 0.7935 headline averages
  over a 34-point spread (US 0.9271 vs JP 0.5848).
- **The model is worse than the per-country majority baseline in Brazil** (0.6404 vs 0.6589,
  −1.85 points) and barely above it in the UK (+0.58 points, where the BUY share is 0.905
  so "always BUY" already scores 0.9050). In India it beats the baseline by 24.9 points
  (0.8492 vs 0.6006) — the largest per-country win. A single global headline hides all of
  this; the final paper must carry the per-country table (C64-3).
- **Japan's weakness is structurally explicable, not yet explained:** JP rows are
  large-shareholding (≥5%) reports carrying `shares_owned_after` but often no price/share
  counts (Phase 2/4), so the price/value features the GBDTs lean on are mostly imputed
  there. That is a hypothesis for Phase 12 to test, not a finding of this phase.
- **The same-batch inflation was largest in Canada:** original-feature LightGBM per-country
  accuracy falls from 0.9111 → 0.8465 in CA (−6.46 points), 0.9540 → 0.9271 in the US
  (−2.69), 0.7522 → 0.7135 in KR (−3.87), 0.7455 → 0.7007 in HK (−4.48), 0.6294 → 0.5848
  in JP (−4.46). No country's corrected accuracy is within 2.7 points of its original —
  the inflation was everywhere, not concentrated in one market.
- Small countries (n < 300) are not tabulated as claims: PH (n=271, acc 0.8081, AUC 0.913
  for XGB) and DK (n=68, acc 0.8088) look strong but rest on few rows; the full 19-country
  table is in `phase5_6_results.json` under `per_country`.

## 4. Ablations — audit-computed, corrected features, fit+test only (seed 42)

No ablation exists in the notebook or in REPORT.md (Phase 4 verdict D: no marginal-value
measurement for any feature group). The numbers below are this phase's own measurement (all
four models, same pipeline/protocol, corrected features). They are audit evidence, not
project output, and must be folded into the final notebook/report in Phase 12 if the paper
claims anything about feature value. Single-seed evidence throughout — every delta below is
a one-draw measurement and must be read as ordering evidence, not as an established effect.

| Feature set removed | LR test (Δ) | RF test (Δ) | XGB test (Δ) | LGBM test (Δ) |
|---|---|---|---|---|
| **Full (22 features)** | **0.7606** | **0.7525** | **0.7919** | **0.7935** |
| Cluster (prior7_count, prior7_buys, prior7_insiders, prior30_count) | 0.7185 (−0.0421) | 0.7227 (−0.0298) | 0.7554 (−0.0365) | 0.7590 (−0.0345) |
| lag_days | 0.7608 (+0.0002) | 0.7583 (+0.0058) | 0.7924 (+0.0005) | 0.7922 (−0.0013) |
| country one-hots | 0.7609 (+0.0003) | 0.7619 (+0.0094) | 0.7943 (+0.0024) | 0.7935 (0.0000) |
| Price/value (log_price, log_value, log_value_rel_country) | 0.7511 (−0.0095) | 0.7535 (+0.0010) | 0.7798 (−0.0121) | 0.7789 (−0.0146) |

Reading:
- **The strictly-earlier cluster features are still worth 3.0–4.2 points** for every model
  (LR −4.21, XGB −3.65, LGBM −3.45, RF −2.98; ROC-AUC falls 3.4–5.2 points too). The honest
  cluster signal — past-only, no batch-mates — is real and is the largest single feature
  contribution. Compare with §2: the same-batch portion was worth ~5 points and the honest
  portion ~3.5 points; the cluster idea survives the fix, smaller.
- **Reporting lag adds nothing** (deltas −0.13 to +0.58 points; RF's +0.58 is the largest
  and is one seed's noise). The lag-days feature, a Phase 4 novelty item, is not pulling
  weight on corrected features — though it costs nothing to keep.
- **Country one-hots add nothing** (deltas 0.00 to +0.94 points; removing them *improves*
  RandomForest by 0.94 points and XGBoost by 0.24). The country signal evidently travels
  through `source` (one-hot) and the country-centred `log_value_rel_country`, which remain
  in the model. Do not drop the country features on this evidence alone — single seed, and
  the no-country RF gain is 300 test rows' worth of noise-scale movement — but a
  repeated-seed ablation is the missing measurement (C64-7).
- **Price/value features matter ~1.0–1.5 points for the GBDTs** (XGB −1.21, LGBM −1.46) and
  ~1 point for LR (−0.95), but nothing for RF (+0.10). The trade's own size is the second
  signal family after the clusters — consistent with the corrected importance ranking
  (log_price/log_holding/holding_ratio/log_shares/lag_days on top, Phase 3 §4).
- **Classical GBDT is justified as the method, not as a solution:** the full corrected
  LightGBM beats every ablated variant and both linear/tree baselines, the feature groups
  behave sensibly (clusters ≫ price/value > lag ≈ country), and the pipeline is CPU-only
  and reproducible. But the ceiling is visible in the same table: the best honest
  combination reaches 0.7935 on this split, Japan sits at 0.5848 (§3), and no ablation
  closes the gap to 90%.

## 5. Statistical rigour

### 5.1 Confidence intervals

| Model | Test acc | Wilson 95% CI (accuracy) | Test macro-F1 | Bootstrap 95% CI (macro-F1, 2,000 resamples) | ROC-AUC | Bootstrap 95% CI (ROC-AUC, 1,000 resamples) |
|---|---|---|---|---|---|---|
| **Corrected LightGBM — best** | **0.7935** (25,338/31,930) | **[0.7891, 0.7980]** | **0.7917** | **[0.7873, 0.7963]** | **0.8998** | **[0.8965, 0.9030]** |
| Corrected XGBoost | 0.7919 (25,286/31,930) | [0.7874, 0.7963] | 0.7915 | [0.7871, 0.7958] | 0.8983 | [0.8951, 0.9015] |
| Corrected LogReg | 0.7606 (24,287/31,930) | [0.7559, 0.7653] | 0.7565 | [0.7515, 0.7611] | 0.8670 | [0.8634, 0.8704] |
| Corrected RandomForest | 0.7525 (24,028/31,930) | [0.7478, 0.7572] | 0.7430 | [0.7380, 0.7478] | 0.8667 | [0.8629, 0.8704] |
| Original XGBoost (published) | 0.8419 (26,883/31,930) | [0.8379, 0.8459] | 0.8418 | [0.8378, 0.8457] | 0.9371 | [0.9348, 0.9395] |
| Original LightGBM | 0.8396 (26,809/31,930) | [0.8356, 0.8436] | 0.8389 | [0.8348, 0.8429] | 0.9352 | [0.9330, 0.9375] |

- The intervals are narrow (±0.45 points on accuracy) — n=31,930. The LightGBM and XGBoost
  corrected intervals overlap almost entirely ([0.7891, 0.7980] vs [0.7874, 0.7963]): the
  two models are statistically indistinguishable on this test set, and the original-vs-
  corrected gap (−4.8 points) is ~10× the interval width — the drop is real, the flip is
  not. Bootstrap means are within 0.001 of the point estimates in every row (no resampling
  bias).
- The 90% quality gate is not cleared by any point estimate in either version, and the
  corrected best's interval tops out at 0.7980 — "90% not honestly reachable" is a
  confidence statement here, not just a point-estimate one.

### 5.2 McNemar — pairwise, test, n=31,930

| Comparison | First-only right | Second-only right | χ² (continuity-corrected) | p (exact binomial) | Significant after Bonferroni (α=0.0083)? |
|---|---|---|---|---|---|
| Corr LGBM vs XGB | 1,153 | 1,101 | 1.15 | 0.2827 | **No** |
| Corr LGBM vs LogReg | 2,495 | 1,444 | 279.89 | <0.0001 | Yes |
| Corr LGBM vs RF | 2,832 | 1,522 | 393.54 | <0.0001 | Yes |
| Corr XGB vs LogReg | 2,777 | 1,778 | 218.66 | <0.0001 | Yes |
| Corr XGB vs RF | 3,383 | 2,125 | 286.86 | <0.0001 | Yes |
| Corr LogReg vs RF | 2,151 | 1,892 | 16.46 | <0.0001 | Yes |
| Orig XGB vs LGBM | 840 | 766 | 3.32 | 0.0685 | No |
| Orig XGB vs LogReg | 2,348 | 1,328 | 282.47 | <0.0001 | Yes |
| Orig XGB vs RF | 2,141 | 1,335 | 186.43 | <0.0001 | Yes |
| Orig LGBM vs LogReg | 2,148 | 1,202 | 266.57 | <0.0001 | Yes |
| Orig LGBM vs RF | 1,727 | 995 | 196.31 | <0.0001 | Yes |
| Orig LogReg vs RF | 1,748 | 1,962 | 12.23 | 0.0005 | Yes (RF beats LR) |

- **The corrected ranking flip is NOT statistically significant** (LGBM vs XGB p = 0.28 —
  the models disagree on only 2,254 of 31,930 test rows, split 1,153/1,101). The original
  "XGBoost best" was not significant either (p = 0.069). In both versions the top two are
  tied and everything else is separated: every other pair is significant after Bonferroni,
  including LogReg vs RF in both directions (RF beats LR originally, LR beats RF after the
  fix — the fix reverses that pair too, p < 0.0001 both ways).
- "LightGBM is the best model" is a point-estimate ranking. The paper must not claim
  LightGBM "beats" XGBoost (C64-1).

### 5.3 Seed stability — corrected features, 5 seeds (0, 1, 2, 42, 123), fit+test only

| Model | Seed 0 | Seed 1 | Seed 2 | Seed 42 (project) | Seed 123 | Mean ± SD | Range |
|---|---|---|---|---|---|---|---|
| RandomForest | 0.7529 | 0.7593 | 0.7573 | 0.7525 | 0.7573 | 0.7559 ± 0.0030 | 0.7525–0.7593 |
| XGBoost | 0.7901 | 0.7921 | **0.7965** | 0.7919 | 0.7915 | 0.7924 ± 0.0024 | 0.7901–0.7965 |
| LightGBM | 0.7935 | 0.7935 | 0.7935 | 0.7935 | 0.7935 | **0.7935 ± 0.0000** | 0.7935–0.7935 |

- Test accuracy across five seeds is tight (SD 0.0024–0.0030; ranges 0.64–0.68 points) —
  far tighter than Project 63's (SD 0.0138) — the large test set and the strong country
  structure help. But the range still covers the whole LGBM–XGB gap (0.16 points) several
  times over.
- **The ranking does not survive a seed redraw as a fixed fact:** XGBoost wins seed 2
  outright (0.7965 vs 0.7935) and LightGBM wins or ties the other four seeds. On seed
  means LightGBM still leads (0.7935 vs 0.7924, +0.11 points) — the flip survives as a
  tendency, not as a ranking. Any claim resting on the single seed-42 test ranking —
  including "LightGBM is best" — is a claim about one draw.
- **LightGBM is seed-invariant in this configuration** (0.7935 on all five seeds): the
  hyperparameters use no bagging, no feature sampling and no other stochastic step, so
  `random_state` is inoperative. Seed stability for LightGBM as run is vacuous — a
  repeated-split stability check (different time cuts) is the measurement that would
  actually vary it (C64-11, Phase 10/12).
- Logistic Regression is deterministic (lbfgs) and was run once; no seed loop applies.

### 5.4 Overfit / underfit verdict — the widened train–test gap, investigated

| Version / model | Train | CV | Test | Train–test | Train–CV | CV–test | Verdict |
|---|---|---|---|---|---|---|---|
| Orig LogReg | 0.8497 | 0.8223 | 0.8100 | 0.0397 | 0.0274 | 0.0123 | Small gaps throughout |
| Orig RF | 0.8680 | 0.8389 | 0.8167 | 0.0513 | 0.0291 | 0.0222 | Small gaps throughout |
| Orig XGBoost | 0.9011 | 0.8689 | 0.8419 | 0.0592 | 0.0323 | 0.0270 | Small gaps throughout |
| Orig LightGBM | 0.9082 | 0.8682 | 0.8396 | 0.0686 | 0.0400 | 0.0286 | Small gaps throughout |
| Corr LogReg | 0.8060 | 0.7819 | 0.7606 | 0.0454 | 0.0241 | 0.0213 | Small gaps throughout |
| Corr RF | 0.8133 | 0.7771 | 0.7525 | 0.0608 | 0.0362 | 0.0246 | Small gaps throughout |
| Corr XGBoost | 0.8779 | 0.8177 | 0.7919 | 0.0860 | 0.0602 | 0.0258 | Train gap widened; CV–test small |
| Corr LightGBM | 0.8923 | 0.8159 | 0.7935 | **0.0988** | 0.0764 | 0.0224 | Train gap widened; CV–test small |

- **What widened, and why.** The corrected train–test gap nearly doubles for the GBDTs
  (LGBM 0.0686 → 0.0988, XGB 0.0592 → 0.0860) while the linear model barely moves
  (0.0397 → 0.0454). Decompose LightGBM: its train accuracy fell only 1.59 points
  (0.9082 → 0.8923) while its test accuracy fell 4.61 points — the model keeps memorising
  train almost as well without the batch signal, but generalises worse. The mechanism is
  visible in the hyperparameters: LightGBM runs 300 iterations with 31 leaves and **no
  subsampling, no colsampling, no bagging** — nothing regularises it — while XGBoost has
  subsample 0.8 + colsample_bytree 0.8, and its gap widened less (0.0592 → 0.0860). The
  same-batch features were, in effect, doing some of LightGBM's generalisation work for it:
  they were easy, high-signal features that also transferred to test; without them the
  model leans harder on memorised train patterns.
- **Is it overfitting?** By the project's own 0.10-gap rule (train − CV, as used in Project
  63): corrected LightGBM 0.0764 < 0.10, XGBoost 0.0602 < 0.10 — **NOT OVERFIT by the
  project's rule**. And the honest generalisation signal, CV–test, is small for every
  corrected model (0.0213–0.0258) — the test score sits just below CV, with no optimism
  signature. The widened train–test gap is therefore a model-selection consideration (a
  regularisation sensitivity for LightGBM belongs in Phase 12, C64-4), not a new defect and
  not evidence against the corrected headline.
- No learning curve exists in the project; the notebook's own underfit verdict (CV < 0.80)
  does not trigger for any corrected model except RF (CV 0.7771) and LR (0.7819) — both
  below 0.80, both non-kept models.

### 5.5 Test-used-for-selection assessment — FAIL: selection is by test, and there is no validation split

- **There is no validation split in this project.** The design is train/test only (time
  split 40,986/31,930). Model selection in the corrected notebook (cell 33) is
  `best = max(model_rows, key=lambda r: r["test_accuracy"])` — the winner is chosen by
  **test** accuracy, in code, explicitly — and the 90% quality gate is evaluated on test
  accuracy too. The original notebook's positional selection (Phase 3 C-11) also resolves
  to the test ranking. The test set is therefore spent twice: once to crown the winner and
  once to report its headline. This is the opposite of Project 63, where selection was by
  validation accuracy.
- **The crown depends on which set ranks the models.** On corrected features, CV ranks
  XGBoost first (0.8177 vs 0.8159) while test ranks LightGBM first (0.7935 vs 0.7919) —
  the flip itself is an artefact of ranking by test. Had selection been by CV, the
  corrected "best model" would still be XGBoost and there would be no flip to report.
  The honest correction (Phase 12) is a validation split or CV-based selection, with the
  test set touched once for the final report (C64-2).
- **Mitigating fact, quantified:** the winner's-curse bound is negligible. Bootstrap
  (§5.6) puts the expected optimism from test-selection at **+0.01 points** — because the
  top two models are near-tied, picking the max of them overfits the test set by almost
  nothing. The procedure is wrong; the outcome, this time, is barely affected. Both facts
  must be stated together: a +0.01-point bound does not excuse test-based selection, it
  only bounds its damage here.

### 5.6 Winner's curse — quantified, and negligible

- Bootstrap winner's-curse estimate (2,000 resamples of the test set, 4 models): expected
  max test accuracy over the four models 0.7937 vs expected LightGBM test accuracy 0.7935 —
  **expected optimism had selection been by test is +0.01 points**. (Selection *was* by
  test — §5.5 — so this is the measured size of that bias, not a hypothetical.)
- In 13.8% of bootstrap resamples some *other* model beats LightGBM on test — consistent
  with the McNemar p = 0.28 (§5.2): the LGBM edge is ~1 standard error, it survives
  resampling 86% of the time, and it is not significant. The leading pair (LGBM/XGB) is
  tied; the gap to LogReg/RF (3+ points) is real.

### 5.7 Embargo sensitivity — Phase 4 open item 12 (7-day gap at the split boundary)

| Model (corrected) | Full test (n=31,930) | Embargoed subset, filed ≥ 8 Oct (n=24,157) | Δ | Retrain with gap: train < 24 Sep (n=36,094), test ≥ 8 Oct (n=24,157) |
|---|---|---|---|---|
| LightGBM | 0.7935 | 0.8165 (AUC 0.9153) | **+0.0229** | 0.8101 (F1 0.8265, AUC 0.9128) |
| XGBoost | 0.7919 | 0.8131 (AUC 0.9140) | **+0.0212** | 0.8111 (F1 0.8205, AUC 0.9121) |
| LogReg | 0.7606 | 0.7802 (AUC 0.8811) | +0.0196 | — |
| RandomForest | 0.7525 | 0.7697 (AUC 0.8823) | +0.0172 | — |

(The same pattern holds on original features: +2.2 to +2.5 points on the embargoed subset.)

- **The headline goes UP when the boundary week is dropped, not down.** Dropping the
  7,773 test filings from 1–7 October raises every model by 1.7–2.5 points, and retraining
  with a 14-day gap (train ends 24 Sep, test starts 8 Oct) still scores 0.8101–0.8111 —
  above the full-test headline. There is **no evidence that boundary leakage inflates the
  headline**; if anything the reported 0.7935 is conservative relative to the embargoed
  evaluation. The first week of October is the hardest test week — plausibly because
  early-October rows' cluster features are built from a thinner September history, and
  because the first week contains the 1-October batch spike (the largest single filing
  day in the test window).
- The retrain costs a little versus subset scoring (LGBM 0.8101 vs 0.8165, −0.64 points;
  XGB 0.8111 vs 0.8131, −0.20) — the price of training on 4,892 fewer rows (36,094 vs
  40,986). The gap is a sensitivity analysis, not a replacement headline; the main split
  stays 1 October with no gap, and the embargo numbers are reported alongside it.
- Note the embargo retrain re-ranks the pair again: XGBoost 0.8111 edges LightGBM 0.8101
  with the gap — a third ranking, reinforcing §5.2 (C64-1).

## 6. Calibration (audit-computed — no calibration exists in the project)

No calibration is reported anywhere in either notebook or in REPORT.md: no predicted
probabilities are saved, no log-loss, Brier score, ECE, or reliability diagram exists. The
numbers below are computed post-hoc from refit probabilities on the test set (n=31,930) and
are labelled audit-computed, not project output.

| Model | Log-loss | Brier | ECE-10 | Mean max-prob |
|---|---|---|---|---|
| **Corrected XGBoost** | **0.3809** | **0.1276** | **0.0133** | 0.7928 |
| **Corrected LightGBM** | 0.3818 | 0.1279 | 0.0271 | 0.8108 |
| Corrected LogReg | 0.4658 | 0.1529 | 0.0673 | 0.7852 |
| Corrected RandomForest | 0.4606 | 0.1525 | 0.0714 | 0.7203 |
| Original XGBoost | 0.3094 | 0.1008 | 0.0148 | 0.8493 |
| Original LightGBM | 0.3164 | 0.1025 | 0.0227 | 0.8581 |
| Original LogReg | 0.4709 | 0.1314 | 0.0576 | 0.8321 |
| Original RandomForest | 0.4104 | 0.1313 | 0.0850 | 0.7468 |

- Reference point: chance log-loss ln 2 = 0.693; every model beats chance comfortably.
  XGBoost is the best-calibrated model in both versions (lowest log-loss, Brier and ECE)
  despite ranking 2nd on corrected accuracy — calibration and accuracy disagree about
  which model is "best", which is itself a reason the paper should report both.
- The corrected models are worse-calibrated than the originals in absolute terms
  (log-loss 0.381 vs 0.309 for XGBoost) — expected, since the removed batch signal was
  also the most confidently predictive signal — but their ECEs are essentially unchanged
  (XGB 0.0133 vs 0.0148; LGBM 0.0271 vs 0.0227): the fix costs discrimination, not
  calibration. RandomForest is the worst-calibrated probability model in both versions
  (ECE 0.0714 corrected) and the most underconfident (mean max-prob 0.7203).
- No full-data calibration beyond this test set is computable (no other predictions on
  disk). The final paper must not claim calibrated probabilities; nothing in the project
  supports it, and a reliability diagram is still missing (Phase 12, C64-5).

## 7. Issue list (Phases 5+6)

| # | Severity | Issue | Evidence |
|---|---|---|---|
| C64-1 | **Major** | **The LightGBM-over-XGBoost ranking flip is not statistically significant, and the crown depends on which set ranks the models.** Corrected McNemar LGBM vs XGB p = 0.2827 (discordant 1,153/1,101 — 51 rows); original XGB vs LGBM p = 0.0685, also not significant. CV ranks XGBoost first on corrected features (0.8177 vs 0.8159) while test ranks LightGBM first (0.7935 vs 0.7919); seed 2 flips the test ranking back to XGBoost (0.7965 vs 0.7935); the embargo retrain also ranks XGBoost first (0.8111 vs 0.8101). "Best model" is a point-estimate ranking. | §5.2, §5.3, §5.5, §5.7 |
| C64-2 | **Major** | **Selection is by test accuracy; there is no validation split in the project.** Corrected cell 33 selects `best = max(...)` by test accuracy and the 90% gate is evaluated on test. The winner's-curse bound is tiny (+0.01 points, §5.6) only because the top two are near-tied — the procedure, not the outcome, is the defect. Phase 12 needs a validation split or CV-based selection, with test touched once. | §5.5, §5.6 |
| C64-3 | **Major** | **Per-country performance is wildly uneven and was never reported.** Corrected LightGBM: US 0.9271 (n=9,746) vs Japan 0.5848 (n=2,755) vs Brazil 0.6404 (n=1,243). The model is **worse than the per-country majority baseline in Brazil** (0.6404 vs 0.6589, −1.85 points) and barely above it in the UK (+0.58 points on a 0.9050 baseline). The 0.7935 headline averages over a 34-point spread. | §3 |
| C64-4 | **Minor** | **Train–test gap widened for the GBDTs after the fix** (LGBM 0.0686 → 0.0988, XGB 0.0592 → 0.0860). Explained by LightGBM's lack of regularisation (no subsampling vs XGBoost's 0.8/0.8); inside the project's 0.10 train–CV rule (0.0764) and CV–test stays small (0.0224), so NOT OVERFIT by the rule — but a LightGBM regularisation sensitivity (subsample/bagging, fewer leaves) belongs in Phase 12. | §5.4 |
| C64-5 | **Minor** | No calibration in the project (no log-loss/Brier/ECE/reliability diagram). Audit-computed calibration (§6) now exists but is not project output; XGBoost is best-calibrated (ECE 0.0133) while the kept model LightGBM is second (0.0271) and RandomForest worst (0.0714). Needs folding into the final notebook/report in Phase 12, with a reliability diagram. | §6 |
| C64-6 | **Minor** | Per-fold CV scores were never printed by the project (staged CSV records means only); the corrected LR/RF folds and the original RF/LGBM folds are first measured here (§1). Fold 2 is the weakest fold for all four corrected models. Print per-fold scores in the final notebook (Phase 12). | §1 |
| C64-7 | **Minor** | No ablation existed in the project (now measured, §4): strict cluster features worth 3.0–4.2 points; lag worth ~0; country one-hots worth ~0 (removing them improves RF by 0.94 points); price/value worth 1.0–1.5 points for the GBDTs. All single-seed evidence — a repeated-seed ablation must precede any feature drop (Phase 10/12). | §4 |
| C64-8 | **Minor** | Scaler-fit scope matters (−1.08 CV points if the scaler is fit before CV: LR 0.8114 vs 0.8223, fold 1 −3.51 points; isolated as a scaler-scope effect, not a sparse/dense artefact). The project's in-CV pipeline is correct — the counterfactual shows what the wrong procedure loses — but the finding exposes non-stationary feature scale (cluster counts grow over the quarter) and belongs as a note in the report. | §8 check 3; `phase5_6_scaler_check.py` |
| C64-9 | **Info** | Small same-batch residual on corrected features: batch rows still score slightly higher than no-batch rows (issuer flag: XGB 0.7931 vs 0.7903; insider flag: −0.26 to −1.22 points). A composition effect, not leakage — features are strictly past-only — and the corrected headline does not depend on batch rows (deltas ≤ 0.6 points on the issuer flag). | §2.2 |
| C64-10 | **Info** | Demo remains a 3-sample anecdote (2/3 in both versions, different rows after the stable-sort fix, Phase 3 C-05); correctly not headlined. | Phase 3 §4 |
| C64-11 | **Info** | LightGBM is seed-invariant in this configuration (0.7935 on all 5 seeds) — `random_state` is inoperative with no bagging/feature sampling — so its seed stability as run is vacuous; a repeated-split (different time cuts) check is the measurement that would actually vary it. | §5.3 |
| C64-12 | **Info** | Embargo sensitivity: the headline RISES when the boundary week is dropped (+2.1–2.3 points subset scoring; retrain +1.7–1.8 points) — no boundary-leakage inflation; the first week of October is the hardest test week. Reported alongside the headline, not instead of it. | §5.7 |
| C64-13 | **Info** | The US drives the headline (30.5% of test at 0.9271 accuracy / 0.9677 AUC); Japan and Brazil are the weak spots (§3). Any "global" framing of the headline must carry the per-country table. | §3 |

**Counts: Critical 0, Major 3 (C64-1–C64-3), Minor 5 (C64-4–C64-8), Info 5 (C64-9–C64-13).**

## 8. Eight-check tally (same checks as Projects 61/62/63, computed honestly for 64)

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Test never used for tuning | **FAIL** | Selection is by **test** accuracy (corrected cell 33: `best = max(...)` by test accuracy; 90% gate on test too) and there is **no validation split** in the project. The winner's-curse bound is only +0.01 points (§5.6) because the top two are near-tied — that bounds the damage, it does not excuse the procedure. CV would crown XGBoost, test crowns LightGBM (§5.5). |
| 2 | Feature selection uses no test info / leakage | **PASS (corrected) — FAIL (original, quantified)** | Original features: ~5 points of the headline is same-batch signal (§2.2: no-batch XGB 0.7938 vs full 0.8419). Corrected features: no-batch ≈ full (deltas ≤ 0.6 points), strict `< t` bound verified. The two leak fields are excluded in both versions (Phase 2/3). The corrected headline passes this check. |
| 3 | Scaling / imputation fit on train only | **PASS** | Median imputer + StandardScaler inside the pipeline, refit per CV fold (verified by code read and by exact refit); train-only medians/top-lists (Phase 3 C-09). Counterfactual quantified in this phase: fitting the scaler before CV would cost LR **−1.08 CV points** (0.8114 vs 0.8223; fold 1 −3.51). Isolation (`phase5_6_scaler_check.py`): pre-scaled sparse 0.8114 = pre-scaled dense 0.8113 = scaler-full-train/one-hot-per-fold 0.8113, vs per-fold 0.8223 — the delta is the scaler-fit scope (non-stationary cluster-feature scale), not a sparse/dense artefact. The project's procedure is the correct one. |
| 4 | CV correctly implemented | **PASS, with a reporting note** | 3-fold TimeSeriesSplit on train only; preprocessor inside the pipeline, refit per fold; folds reproduce exactly in the independent refit (§1). Notes: (a) the project reports CV means only — no spread and no per-fold scores (measured here, C64-6); (b) fold 2 is the weakest fold for all four corrected models. Test sits *below* CV for every model in both versions — no optimism signature. |
| 5 | Validation independent where required | **PARTIAL** | The CV on train is the only independent validation the comparison has — and it disagrees with test on the corrected winner (XGB by CV, LGBM by test). There is no validation split at all, and the test set is spent on selection (§5.5). Unlike Project 63, no val split was ever used correctly or otherwise. |
| 6 | Duplicates cannot leak between splits | **PASS** | Time split: no row can be in both sets; 0 exact duplicates in the clean set (Phase 2); no test filing enters any train row's features (all test filings are later in time). The within-timestamp batch structure is not a cross-split leak — it is handled by the strict fix and measured in §2. |
| 7 | Results come from actual predictions | **PASS** | Independent refits from the notebook's own cells reproduce every reported number exactly: all four rows on both feature versions, deltas 0.0000 on train/CV/folds/test/precision/recall/F1/ROC-AUC (§1). Nothing is a typed-in number in the *results* (the cell-30 literals of Phase 3 C-02 are verified accurate and now computed in-notebook in the corrected version). |
| 8 | Reported performance reproducible | **PASS, qualified** | Local run: bit-exact on refit (§1, check 7); the published Kaggle run's stored outputs reproduce exactly too (Phase 3, 0 differing cells, no version effect). Qualifications: (a) the corrected numbers are this audit's (Phase 3 + this phase), not published; (b) the published headline 0.8419 is reproducible but same-batch-inflated — it must be disclosed as such, never presented as the honest headline (C64-1/§9). |

**Check tally: 4 PASS (2, 3, 4, 6 — with the check-2 original-version failure and the check-3/check-4 reporting notes stated), 1 qualified PASS (8), 1 PARTIAL (5), 1 FAIL (1).** (Check 2 is counted as PASS for the corrected headline that the paper will use; its original-version failure is the central finding of §2.)

## 9. Which headline numbers the final paper may use

**May use (with the stated qualifications):**
- LightGBM (corrected features): test accuracy **0.7935** (n=31,930; Wilson 95% CI
  0.789–0.798), macro-F1 **0.7917** (bootstrap 95% CI 0.787–0.796), ROC-AUC **0.8998**
  (bootstrap 95% CI 0.897–0.903), CV **0.8159** (folds 0.8324, 0.7989, 0.8162), CV ROC-AUC
  0.9133, train 0.8923 — **labelled as the corrected (strict `< t` cluster features)
  result**, with the majority baseline 0.4996, the per-country baseline 0.7060, the NOT
  OVERFIT verdict by the project's 0.10 train–CV rule (gap 0.0764), and the demo 2/3 stated
  alongside. This is the project's honest headline, now independently reproduced.
- XGBoost (corrected): test **0.7919** (Wilson 0.787–0.796), CV 0.8177, ROC-AUC 0.8983 —
  **statistically tied with LightGBM** (McNemar p = 0.28). The honest ranking statement is
  "LightGBM has the highest point estimate on test; XGBoost has the highest point estimate
  on CV; no pairwise difference between them is significant".
- The original XGBoost 0.8419 (Wilson 0.838–0.846, ROC-AUC 0.9371) **only as the disclosed
  same-batch-inflated figure**, with the same-batch sensitivity alongside it (no-batch
  0.7938) and the corrected 0.7919 as the honest number. Never as the headline.
- The same-batch-free headline **0.7903** (corrected XGBoost on the 12,949 batch-free test
  rows) / **0.7910** (corrected LightGBM) as a sensitivity check alongside 0.7919/0.7935 —
  never as a replacement headline.
- The embargo sensitivity (subset +2.1–2.3 points; retrain 0.8101–0.8111) as a sensitivity
  check alongside the headline — never as a replacement headline.
- The per-country table (§3), the ablation ordering (§4) and the calibration numbers (§6)
  as audit evidence, clearly attributed as such until folded into the final notebook in
  Phase 12.
- The seed-stability summary (XGBoost test mean 0.7924 ± 0.0024 over 5 seeds, range
  0.7901–0.7965; RF 0.7559 ± 0.0030; LightGBM seed-invariant at 0.7935) alongside the
  seed-42 headline, never instead of it.
- Licence: CC BY 4.0, Credit PandorLabs (pandorlabs.com) (Phase 2 §6, verified) — the
  attribution line must appear in the final paper (Phase 4 open item 8).
- **Corrected contribution sentence** (supersedes Phase 4 §5, which uses the inflated
  0.8419 — see C64-1/§9): "On the PandorLabs Global Insider Trading Filings sample
  (137,513 filings, 25 countries, 13 August–10 November 2026), after removing
  non-directional filings and unusable dates to a clean set of 72,916 filings (19
  countries), a LightGBM classifier (300 iterations, 31 leaves, learning rate 0.05)
  trained on filings before 1 October 2026 (40,986 rows) with strictly-earlier 7/30-day
  issuer-cluster features and reporting lag classifies BUY vs SELL on 31,930 later filings
  at 0.7935 test accuracy (Wilson 95% CI 0.789–0.798, ROC-AUC 0.8998, F1 0.8115) — the
  first classifier built on this dataset — while the originally published 0.8419 (XGBoost)
  is disclosed as inflated by same-timestamp batch filings, no model reached 90%, the test
  window is a single 90-day quarter, per-country accuracy ranges from 0.9271 (US) to
  0.5848 (Japan), and the model classifies the direction of already-filed trades rather
  than predicting future returns, so it says nothing about whether any trade is
  profitable."

**Must NOT use:**
- The original 0.8419 as the headline, or without the same-batch disclosure and the
  corrected 0.7919/0.7935 alongside it.
- "LightGBM beats XGBoost" / "LightGBM is the best model" as an established result —
  McNemar p = 0.28, CV ranks XGBoost first, seed 2 flips the ranking (C64-1, §5.2/§5.3).
- "Leakage-free" as an absolute — the main split has no embargo gap (the embargo
  sensitivity is §5.7, not the headline split), and the corrected features are past-only
  by construction, which is the precise claim (Phase 4 banned claim 19).
- Any per-country generalisation claim — the model is worse than the per-country majority
  baseline in Brazil and near it in the UK (C64-3, Phase 4 banned claim 12).
- The no-country / no-lag ablations as a basis for dropping features — single-seed
  evidence (C64-7).
- Calibrated probabilities — no calibration exists in the project (C64-5); XGBoost is the
  best-calibrated model, not the kept one.
- Any accuracy ≥ 90%, "state-of-the-art", "beats prior work", profitable-trades/returns/
  investment-advice wording, "detects unlawful insider trading", "predicts what insiders
  will do", or "US BUY = open-market purchase" (Phase 4 banned claims 1–19 all stand;
  the 0.8419→0.7935 correction strengthens claims 5, 14 and 17, it does not weaken any).

## 10. Open items for later phases

1. Add a validation split (or select by CV) and drop test-based selection and the test
   90% gate; re-crown the best model under the new rule (Phase 12; fixes C64-1/C64-2;
   check 1 FAIL / check 5 PARTIAL).
2. Fold the §1 per-fold CV table, §5.1 CIs, §6 calibration (with a reliability diagram),
   §4 ablations and §3 per-country breakdown into the final notebook/report (Phase 12;
   fixes C64-5/C64-6/C64-7).
3. Investigate Japan (0.5848) and Brazil (below baseline): test whether JP's missing
   price/share fields or BR's reporting lag explain the weakness; consider per-country
   models or scoping the headline claim (Phase 12; fixes C64-3; Phase 4 open item 4
   follow-up).
4. LightGBM regularisation sensitivity (subsample/bagging, fewer leaves, lower learning
   rate) given the widened train–test gap (Phase 12; fixes C64-4).
5. Repeated-seed ablations (3–5 seeds) for cluster/lag/country/price-value before any
   feature is dropped, and a repeated-split (different time cuts) stability check for
   LightGBM, whose seed stability is vacuous as run (Phase 10/12; fixes C64-7/C64-11).
6. Correct REPORT §7.5 (clean-set table + lag narrative + strongest-correlation claim),
   the "only filings published earlier" wording everywhere, the clean-set country count
   (19, not 25), and the README licence line (CC BY 4.0, Credit PandorLabs) — Phase 12/22
   (Phase 2 P2-2/P2-5/P2-9; Phase 3 C-07; Phase 4 open item 8).
7. Adopt or report the embargo-gap variant: either keep the 1-October split with the
   §5.7 sensitivity alongside it, or adopt the embargo split (train < 24 Sep, test ≥ 8
   Oct) as the main split in the final notebook (Phase 12; C64-12).
8. Open-market-only target variant (US code P and equivalents) — still untested (Phase 4
   open item 7).
9. Kaggle Code-tab live-browser check for the "first model on this dataset" claim; Zhao
   arXiv ID/year discrepancy; starter.ipynb code read (Phase 4 open items 1–3).
10. No returns/market-data evaluation exists by design; REPORT.md §10 item 3 ("Add market
    context") remains the correct next step, and §6.7 stays banned until it is done
    (Phase 4 open item 11).
