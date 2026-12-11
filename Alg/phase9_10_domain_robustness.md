# Phases 9+10 — Domain Review & Statistical Robustness — Project 64: Insider Trading — BUY vs SELL Prediction

- **Date:** 8 Dec 2026
- **Worker:** Phases 9+10 worker (parent coordinator 0eb536b7)
- **Scope:** Phase 9 domain-expert review (what the numbers mean for classifying the
  direction of already-filed insider-trading disclosures from 19 countries, and what
  they do not mean for returns, profitability, investment advice, unlawful-trading
  detection, or predicting what insiders will do) and Phase 10 robustness/sensitivity
  (error analysis, label-mixture worst-case bound, per-class CIs, calibration,
  test-selection effect, validation design, open items, verbatim overreaching
  sentences in REPORT.md).
- **Sources read first:** `audit_logs/audit_log_64.md` (Phases 1–6);
  `working/64/phase2_dataset_audit.md`; `working/64/phase3_code_audit.md`;
  `working/64/phase4_novelty.md`; `working/64/phase5_6_model_validation.md` (§§1–10);
  `kaggle-original/64-insider-trading/github/REPORT.md` (full text);
  `github/README.md`; `results_summary.csv` (both copies);
  `working/63/phase9_10_domain_robustness.md` (structure pattern).
- **Machine discipline:** all new numbers below come from (a) the Phase 5+6 stored test
  predictions (`phase5_6_predictions.npz` — audit-computed refits of all four models on
  original AND corrected features, verified against the stored confusion matrices);
  (b) a standalone recomputation of test-side covariates (country, reporting lag,
  `transaction_code`) from the cached `insider_filings_2026q3.csv` by replaying the
  documented cleaning + stable sort + time split — alignment with the stored
  `y_test_corr` is **1.0000** (asserted in the script), so every subgroup number below
  is joined to the right row; (c) Wilson CIs and bootstrap CIs computed in this phase
  (2,000 resamples for F1, 400 for AUC, seed 42; the fast rank-AUC implementation was
  checked against the Phase 5+6 intervals, agreeing to ≤0.001).
  **No notebook was re-executed; no model was refit; no original file was modified.**
  Analysis script: `~/workspace/master-research-audit/working/64/phase9_10_analysis.py`,
  log `phase9_10_analysis.log`, results `phase9_10_results.json`.
- **Headline verdict: the corrected model is a competent direction-sorter of already-filed
  disclosures whose headline (LightGBM test 0.7935, macro-F1 0.7917, n=31,930) is a US
  story with a long tail of weak countries — it sorts American filings at 0.9271 and
  Japanese filings at 0.5848, misses 30% of true SELLs while missing only 11% of true
  BUYs, and collapses on slow-reported filings (0.6654 on the slowest third of test,
  SELL recall 0.430 there) — and it says nothing at all about returns, profitability,
  investment advice, unlawful trading, or what any insider will do next, because no
  market data exists in the project and the direction it classifies is already recorded
  in the filing itself.**

## 0. Settled facts used as the starting point (Phases 2–6, not re-litigated here)

- Dataset Kaggle `pandorlabs/global-insider-trading-filings` (PandorLabs); 137,513
  filings, 25 countries, 26 regulators, 13 Aug–10 Nov 2026; CC BY 4.0, Credit
  PandorLabs (verified, Phase 2 §6). Clean set 72,916 (BUY 47.05% / SELL 52.95%)
  after dropping 61,910 OTHER / 1,517 missing `filed_at` / 1,170 bad transaction dates.
  **The clean set covers 19 countries, not 25** (Phase 2 P2-9): AT/AU/BG lose all rows
  to unparseable transaction dates; CH/NL lose all rows to missing `filed_at`.
- Time split train pre-Oct-2026 (40,986, BUY 0.4472) / test Oct+ (31,930, BUY 0.5004)
  — a single 90-day window, a single fixed cut.
- **Original (published) headline is same-batch-inflated:** XGBoost test 0.8419,
  ROC-AUC 0.9371, F1 0.8468, CM [[12930, 3023], [2024, 13953]]. The cluster features
  counted same-timestamp filings as "prior" (61.7% of all `prior7_buys`, 77.4% in
  train; 43.5% of rows have a same-timestamp prior filing by the same insider — the
  same disclosure event split across rows).
- **Corrected headline (strict `< t` cluster bound, Phase 3):** LightGBM test **0.7935**
  (Wilson 95% CI [0.7891, 0.7980], ROC-AUC 0.8998, F1 0.8115), XGBoost 0.7919 — the
  flip is NOT significant (McNemar p = 0.2827; CV ranks XGBoost first, 0.8177 vs
  0.8159; seed 2 flips the test ranking). No model reached 90% in either version.
- Majority baseline 0.4996; per-country majority baseline 0.7060. Corrected best beats
  the per-country baseline by 8.75 points (was 13.59) — the same-batch signal was worth
  over a third of the edge over that baseline.
- Same-batch sensitivity (Phase 5+6 §2.2): original-feature XGBoost scores 0.7938 on
  the 12,949 batch-free test rows vs 0.8419 full — two independent routes to ~0.79.
  Corrected models score the same on batch-free rows (deltas ≤ 0.6 points).
- Per-country (Phase 5+6 §3, corrected LightGBM): US 0.9271 (n=9,746) vs Japan 0.5848
  (n=2,755) vs Brazil 0.6404 (n=1,243, **below** the per-country majority baseline by
  1.85 points). US BUY share 0.182 vs GB 0.916.
- Reporting lag median 3 days, Brazil median 25 days (test-set medians recomputed in
  this phase: US 2, BR 24, KR 20, JP 7, HK 3, CA 2, GB 1).
- Ablations (Phase 5+6 §4, audit-computed, single seed): strict cluster features worth
  3.0–4.2 points; lag ~0; country one-hots ~0; price/value 1.0–1.5 points for the GBDTs.
- Calibration (Phase 5+6 §6, audit-computed): XGBoost best (log-loss 0.3809, Brier
  0.1276, ECE-10 0.0133), LightGBM 0.3818 / 0.1279 / 0.0271, RF worst (ECE 0.0714).
- Embargo sensitivity (Phase 5+6 §5.7): headline RISES when the boundary week is dropped
  (+2.1–2.3 points subset; retrain with gap 0.8101–0.8111) — no boundary-leakage
  inflation; the first week of October is the hardest test week.
- Seed stability (Phase 5+6 §5.3): XGB mean 0.7924 ± 0.0024 over 5 seeds; LightGBM
  seed-invariant at 0.7935 (its `random_state` is inoperative — no bagging/sampling).
- Literature (Phase 4): the field asks the RETURNS question (purchases >6%/yr abnormal
  returns, Jeng et al. 2003; sales ~zero, Lakonishok & Lee 2001) — the direction task
  is new only as a proxy with no direct economic meaning. No prior work classifies
  buy-vs-sell direction on any dataset. "First model on this dataset" verified by
  search only (Kaggle Code-tab live check still pending); the dataset is ~1 month old,
  so "first" is a first-mover fact.
- **Correction made in this phase to a Phase 4 concern (see §4.2 / §11):** Phase 4 §3.6
  warned that US BUY mixes grants (code A) and option exercises (code M) with
  open-market purchases. Measured against the data, that mixture **does not exist in
  the modelled US BUY class as coded**: every US BUY row in the raw file (4,906) and
  in the clean set (4,774) carries `transaction_code` P, and every US row with code A
  (8,068), M (6,778), F (6,619) or J (1,459) is `trade_type` OTHER and is removed by
  the OTHER drop. The publisher's note describes the raw Form 4 code universe; the
  publisher's own `trade_type` normalisation already excludes grants/exercises from
  BUY. The residual mixture question is non-US codes (Philippines code A: 413 BUY
  rows) and is undecoded, not US.

---

# PART A — PHASE 9: DOMAIN REVIEW

## 1. Domain verdict (one sentence)

**On 72,916 cleaned insider-trading filings from 19 countries over a single 90-day
window, a LightGBM classifier with strictly-earlier issuer-cluster features sorts
already-filed BUY vs SELL disclosures at 0.7935 test accuracy (n=31,930; Wilson 95%
CI 0.789–0.798; macro-F1 0.7917) — a competent, honestly-measured direction
classification that is mostly a US result (0.9271) with near-chance performance in
Japan (0.5848) and below-baseline performance in Brazil, and not evidence about
returns, profitability, investment advice, unlawful trading, or what any insider will
do, because the direction it predicts is already recorded in the filing and no market
data exists in the project.**

## 2. What 0.7935 / 0.8998 actually mean

### 2.1 What they mean — as a direction-classification task

- The task the numbers describe is: *given a filing that has already been published,
  with its price, value, share counts, holding, reporting lag, country, source and
  role, and the same issuer's strictly-earlier filings, predict the `trade_type` label
  (BUY/SELL) the publisher already attached to it*. The corrected LightGBM does this
  at 0.7935 on the test set (n=31,930) with macro-F1 0.7917 and ROC-AUC 0.8998. The
  three numbers agree within 0.2–10.6 points of each other in the way a binary
  classifier's should when the classes are near-balanced in test (BUY 0.5004) but the
  per-class errors are not (§3): accuracy 0.7935 and macro-F1 0.7917 differ by only
  0.18 points, while ROC-AUC 0.8998 sits 10.6 points above accuracy — the AUC is a
  ranking measure across all thresholds, and the 0.5-threshold errors that dominate
  the confusion matrix (§3) do not show up in it. The honest headline format is:
  "test accuracy 0.7935 (n=31,930; Wilson 95% CI 0.789–0.798); macro-F1 0.7917
  (bootstrap 95% CI 0.787–0.796); ROC-AUC 0.8998 (bootstrap 95% CI 0.897–0.903);
  per-class F1 0.77 (SELL) – 0.81 (BUY)".
- The ordering of difficulty is stable across all four models: SELL is the weak class
  for every corrected model (recall 0.630–0.746 vs BUY recall 0.838–0.944), and the
  per-country ordering is stable too (US best, Japan/Brazil worst — §3.2). That
  stability across four classifiers is the most robust finding in the project — it
  survives the model choice, while the headline accuracy and the model ranking do not
  (LGBM vs XGB p = 0.28; CV ranks XGB first).
- The ablation (Phase 5+6 §4) gives the mechanism: the strictly-earlier cluster
  features are still worth 3.0–4.2 points for every model — the honest cluster signal
  is real and is the largest single feature contribution — and price/value features are
  worth 1.0–1.5 points for the GBDTs. The corrected top features are
  log_price/log_holding/holding_ratio/log_shares/lag_days (Phase 3 §4): the trade's
  own size, timing and holding, not recent cluster activity (`prior7_buys` falls from
  1st, gain 0.1419, to 7th). The model is, in domain terms, mostly a **trade-size and
  issuer-context sorter** — which is exactly what the clean-set group means show
  (BUY filings smaller in price/value, slightly larger in share count; Phase 2 §8,
  corrected values).
- The 0.7935 is 8.75 points above the per-country majority baseline (0.7060) and 29.4
  points above the global majority baseline (0.4996). The per-country baseline is the
  honest comparator: it already encodes the dominant structure in the data (BUY share
  0.182–0.916), so the 8.75-point margin — not the 29.4-point one — is the model's
  real edge, and §3 shows that edge is unevenly distributed: +24.9 points in India,
  +10.8 in the US, +0.6 in the UK, −1.9 in Brazil.
- Macro-F1 must lead, not accuracy (§7): accuracy (0.7935) is flattered by the US
  (30.5% of test at 0.9271) and by majority-class tracking in skewed countries (GB
  accuracy 0.9108 with macro-F1 0.53), while macro-F1 (0.7917) weights the two
  classes equally and therefore carries the SELL failure (F1 0.772) at full weight.

### 2.2 What they do NOT mean

1. **No returns claim is supportable.** The project contains no market data — no
   post-filing prices, no benchmark, no abnormal returns, no portfolio. The literature
   it sits next to measures abnormal returns after purchases (>6%/year, Jeng et al.
   2003; sales ~zero) and this project measures none of it. A direction classifier
   cannot say whether any trade was profitable, whether the market moved after it, or
   whether following the model's labels would make money. REPORT.md §10 item 3 ("Add
   market context") is the correct next step, still undone. **Positive finding: no
   returns, profit, "profitable trades", "trading signal" or investment-advice wording
   appears anywhere in REPORT.md or README.md** — the Phase 4 banned claims 7–8 are
   absent from the report, and the demo names three Korean issuers with true labels
   only, never as recommendations. The overreach in the report is elsewhere (§17).
2. **No investment-advice claim is supportable.** The model outputs BUY/SELL labels
   for trades that have already happened and already been filed. Labelling a past
   filing "BUY" is not a recommendation to buy anything, and no sentence in the paper
   should be readable as one. The final paper should still carry an explicit
   not-investment-advice disclaimer, because the label names collide with trading
   language — a reader who skims the headline will misread it without one.
3. **No unlawful-trading claim is supportable.** Detecting unlawful insider trading is
   a different task (Neupane & Griva 2025, lawful vs unlawful on complaint-matched
   samples). This model cannot detect illegality, cannot be described as a
   surveillance, compliance or enforcement tool, and REPORT.md correctly never makes
   that claim.
4. **No claim about what insiders will do.** The model classifies trades that have
   already been filed; it forecasts no future behaviour, no future filing, and no
   future trade. REPORT.md §3's "the direction of the next filing is hard to predict"
   is the one sentence that leans into forecast framing (§17, O-6) — the task as built
   is contemporaneous classification, not forecasting, and the wording must say so.
5. **No claim about why insiders trade.** Insider direction depends on private motives
   — liquidity needs, tax timing, personal circumstances — that no filing field can
   see (REPORT.md §8 says this correctly). The model uses the trade's size, timing and
   issuer context; it cannot distinguish a liquidity sale from an information sale,
   and its SELL errors (§3) are consistent with exactly that blindness.
6. **No per-country generalisation claim.** The headline averages over a 34-point
   spread (US 0.9271 vs JP 0.5848). The model is worse than the per-country majority
   baseline in Brazil (−1.85 points) and barely above it in the UK (+0.58 points), and
   its SELL recall is 0.061 in the UK and 0.235 in Japan. Any "global" framing of the
   headline must carry the per-country table (§3.2, §12).
7. **No claim that the model "predicts" in the deployment sense.** A filing arrives
   with its direction already encoded in fields the project proves are leaks
   (`acquired_disposed`, `transaction_code`); the model predicts a label the filing
   system already knows. The economically interesting question — what the trade
   implies — is unmeasured. The direction task is a proxy with no direct economic
   meaning (Phase 4 §3.2), and the final paper must state that plainly rather than
   presenting the empty task space as a gap in the literature.
8. **No claim beyond the 90-day window.** One quarter (13 Aug–10 Nov 2026), one fixed
   cut, no second time period, no test on the full ~5M-filing dataset. No seasonal or
   annual pattern can be estimated, and the cluster features are truncated at the
   sample start (no pre-August history — §4.4).

### 2.3 Is 0.7935 a plausible result for classifying already-filed direction?

Yes — and the plausibility cuts both ways. A high-0.70s score is exactly what a
tree ensemble should reach on filing-time fields for a near-balanced binary label
with a strong country structure: well above the 0.7060 per-country baseline (the
model adds real signal — clusters 3.0–4.2 points, price/value 1.0–1.5 points), well
below the 90% gate (no model in either feature version comes close), and almost
exactly reproduced by two independent routes (corrected full-test 0.7919 vs
original-feature no-batch 0.7938). Nothing about 0.7935 smells fabricated: the
train–test gap is 0.0988 (memorisation, honestly disclosed), CV agrees (0.8159), the
5-seed mean is 0.7924 ± 0.0024 for XGBoost, the per-class and per-country structure
is stable across all four models, and the full 8-row table reproduces to 0.0000 on
independent refit. Plausibility is not verification of the *papering* — the report's
text overreaches in 31 sentences (§17) and still headlines the inflated 0.8419 — but
there is no internal reason to disbelieve the corrected headline's magnitude. The
one number that would have smelled wrong is the published 0.8419, and the audit has
shown why: ~5 points of it was same-batch signal.

### 2.4 What it would take to claim anything about returns, profitability, or investment value

Five things, none of which exists, in increasing order of strength:

1. **Market data joined to the filings.** Post-filing prices for each issuer (and a
   market benchmark) so that abnormal returns can be computed in event time — the
   REPORT.md §10 item 3 experiment. Without it, no returns sentence is writable.
2. **Tradability from the filing date, not the transaction date.** Returns must be
   measured from when the filing becomes public (median lag 3 days, Brazil 25 days,
   Korea 20 days) — a strategy that trades on the transaction date is not executable
   from filings, and Jeng et al.'s >6%/year purchase returns were measured from the
   trade date. The lag structure (§4.3) is itself a tradability constraint.
3. **A returns-based evaluation of the model's own predictions.** Do the filings the
   model calls BUY actually precede positive abnormal returns, and the ones it calls
   SELL precede zero/negative returns — split by the model's confidence, and against
   the per-country baseline's implied portfolio? A direction accuracy of 0.7935 does
   not imply a positive abnormal return: the model's errors concentrate in SELLs
   (§3), and the literature's signal is in purchases, not sales.
4. **A portfolio construction with costs.** Position sizing, holding period, transaction
   costs, and the fact that the model's BUY precision is only 0.747 (one in four
   predicted BUYs is really a SELL) — a portfolio built on these labels would carry
   that error rate into every position.
5. **An out-of-sample period with a frozen model.** A second quarter, preferably a
   different market regime, evaluated once — the current 0.7935 is a single-quarter,
   single-cut number, and the embargo sensitivity (§5.7 of Phase 5+6) shows the first
   week of October alone moves the headline by 2+ points.

## 3. Per-class relevance — which confusions matter

Confusion matrices below are **verified** from the Phase 5+6 stored test predictions
(`phase5_6_predictions.npz`): the corrected LightGBM matrix reproduces Phase 3
exactly (assert passed in the script), as do the corrected XGBoost, LR and RF
matrices and the original XGBoost matrix. Rows = true class, columns = predicted.
Class 1 = BUY, class 0 = SELL. Test supports: SELL 15,953, BUY 15,977 (near-balanced).

### 3.1 Corrected LightGBM test (n=31,930; 6,592 errors, 20.6%) — verified

| True \ Pred | SELL | BUY | Errors | Recall |
|---|---|---|---|---|
| SELL (15,953) | **11,151** | 4,802 | 4,802 | 0.6990 |
| BUY (15,977) | 1,790 | **13,953** | 1,790 | 0.8880 |

| Class | Precision [95% CI] | Recall [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|
| SELL | 0.8617 [0.856, 0.868] | 0.6990 [0.692, 0.706] | 0.7719 [0.766, 0.777] |
| BUY | 0.7471 [0.741, 0.753] | 0.8880 [0.883, 0.893] | 0.8115 [0.807, 0.816] |

**The error structure is asymmetric, and the asymmetry is the story.** False BUYs
(SELL→BUY, 4,802) outnumber false SELLs (BUY→SELL, 1,790) by **2.68×**. The model
misses 30.1% of true SELLs while missing only 11.2% of true BUYs. SELL is the weak
class by every measure: recall 0.699 vs 0.888, F1 0.772 vs 0.811 — and the gap is
real, not noise: the recall CIs ([0.692, 0.706] vs [0.883, 0.893]) do not overlap,
and the F1 CIs do not overlap either.

**Ranked by consequence (as a classification task — §3.3 explains why neither error
maps to a trading loss):**

1. **False BUY (4,802) is the failure that matters.** Nearly one in three SELL filings
   is called a BUY. The model's BUY precision is only 0.747 — one in four filings it
   calls BUY is really a SELL. In the literature's terms this is the expensive
   direction to get wrong: the field's signal is in purchases, not sales (Lakonishok
   & Lee 2001; Jeng et al. 2003), so a BUY call the model makes is the call a reader
   would act on — and a quarter of those calls are wrong. The correction made it
   worse, not better: the original XGBoost had 3,023 false BUYs vs 2,024 false SELLs
   (1.49×); the strict cluster fix removed batch signal that had been *correctly*
   separating SELLs, and the asymmetry nearly doubled (2.68×).
2. **SELL is the weakest class and the single largest drag on the headline.** 4,802 of
   the 6,592 errors (73%) are missed SELLs. Unlike Project 63's Bacterial Blight,
   the failure is not a labelling story (§11: the US BUY mixture is 0 rows as coded)
   — it is a model failure on the given labels: SELL filings are harder to recognise
   from filing-time fields, consistent with the literature's finding that sales carry
   little information (sales are driven by liquidity/tax/personal motives the filing
   cannot see — REPORT.md §8's own explanation, which is correct as far as it goes).
3. **BUY recall is high but its precision is the price.** BUY recall 0.888 with
   precision 0.747: the model leans toward BUY whenever a filing is ambiguous — the
   mirror image of the SELL failure. Every corrected model shows the same lean (XGB
   BUY recall 0.838 / precision 0.767; LR 0.891 / 0.707; RF 0.944 / 0.683). The
   lean is a property of the features and the labels, not of LightGBM.
4. **No class collapses — but "roughly balanced" is false.** REPORT.md §7.2 says
   "Errors are roughly balanced, with no class collapsing" (§17, O-17). On the
   corrected matrix the errors are 4,802 vs 1,790 — not roughly balanced by any
   reading. The "no class collapsing" half stands (SELL recall 0.699 is weak, not
   collapsed); the "roughly balanced" half must go.

### 3.2 All four models agree on the confusion structure (corrected features)

| Model | Errors | False BUY | False SELL | Ratio | SELL recall | BUY recall |
|---|---|---|---|---|---|---|
| LightGBM | 6,592 | 4,802 | 1,790 | 2.68× | 0.6990 | 0.8880 |
| XGBoost | 6,644 | 4,056 | 2,588 | 1.57× | 0.7458 | 0.8380 |
| Logistic Regression | 7,643 | 5,899 | 1,744 | 3.38× | 0.6302 | 0.8908 |
| RandomForest | 7,902 | 7,010 | 892 | 7.86× | 0.5606 | 0.9442 |

Every model misses SELLs far more than BUYs. RandomForest is the extreme: it calls
94.4% of BUYs correctly but only 56.1% of SELLs — it is nearly a "usually BUY"
classifier (BUY precision 0.683). LightGBM's asymmetry (2.68×) sits between
XGBoost's (1.57×, the most balanced) and the linear/tree baselines'. The
SELL-weakness ordering is a property of the task, and the choice between LGBM and
XGB is partly a choice about which error asymmetry to accept: LightGBM buys higher
BUY recall (0.888 vs 0.838) at the cost of 746 more false BUYs; XGBoost buys higher
SELL recall (0.746 vs 0.699) at the cost of 798 more false SELLs. The paper reports
neither trade-off.

### 3.3 Per-country error structure — US vs Japan vs Brazil

| Country | n | BUY share | Acc [95% CI] | SELL recall | BUY recall | Model − majority |
|---|---|---|---|---|---|---|
| US | 9,746 | 0.181 | 0.9271 [0.922, 0.932] | 0.956 | 0.798 | +0.1083 |
| CA | 2,677 | 0.729 | 0.8465 [0.832, 0.860] | 0.594 | 0.940 | +0.1173 |
| IN | 716 | 0.601 | 0.8492 [0.821, 0.874] | 0.780 | 0.895 | +0.2486 |
| CN | 620 | 0.619 | 0.8306 [0.799, 0.858] | 0.644 | 0.945 | +0.2113 |
| FR | 658 | 0.654 | 0.8313 [0.801, 0.858] | 0.605 | 0.951 | +0.1778 |
| GB | 1,390 | 0.905 | 0.9108 [0.895, 0.925] | **0.061** | 1.000 | +0.0058 |
| HK | 4,955 | 0.604 | 0.7007 [0.688, 0.713] | 0.482 | 0.844 | +0.0967 |
| KR | 5,780 | 0.675 | 0.7135 [0.702, 0.725] | 0.327 | 0.900 | +0.0388 |
| JP | 2,755 | 0.512 | 0.5848 [0.566, 0.603] | **0.235** | 0.918 | +0.0726 |
| BR | 1,243 | 0.341 | 0.6404 [0.613, 0.667] | 0.709 | **0.507** | **−0.0185** |
| BE | 100 | 0.430 | 0.4400 [0.35, 0.54] | — | — | −0.1300 |

Reading:

- **The US is the only country where both classes work.** SELL recall 0.956 and BUY
  recall 0.798 — the US is the mirror image of everywhere else: the model recognises
  American SELLs (the majority class there, 81.9%) and misses American BUYs. The US
  drives the headline (30.5% of test at 0.9271) and is also the only country where
  the per-class balance is reversed.
- **Japan is a one-class model.** BUY recall 0.918, SELL recall 0.235: the model calls
  nearly every Japanese filing a BUY and is right whenever the filing is a BUY
  (51.2% of JP test rows). Japan's accuracy 0.5848 is only 7.3 points above its
  majority baseline, and its AUC 0.6404 [0.621, 0.662] is the second-worst. The
  structural hypothesis (Phase 5+6 §3) is that JP rows are large-shareholding (≥5%)
  reports carrying `shares_owned_after` but often no price/share counts, so the
  price/value features the GBDTs lean on are mostly imputed there — still a
  hypothesis for Phase 12 to test, not a finding.
- **Brazil is the mirror of Japan — and the only country where the model loses to the
  baseline.** BUY recall 0.507 (the model misses half of Brazilian BUYs) against SELL
  recall 0.709; accuracy 0.6404 vs per-country majority 0.6589 (−1.85 points). XGBoost
  is 4 points better than LightGBM in Brazil (0.6814 vs 0.6404, AUC 0.6277 vs
  0.6414) — the one country where the two models differ materially, and it is the
  country where the kept model is worst relative to its baseline. Brazil's median lag
  is 24 days (test) — the lag confound (§4.3) and the Brazil failure are the same
  story told twice: 1,241 of 1,243 Brazilian test rows sit in the high-lag tercile.
- **The UK is majority-tracking, not modelling.** Accuracy 0.9108 looks strong, but
  SELL recall is 0.061 (8 of 132 SELLs found) and BUY recall is 1.000 — the model
  calls essentially every UK filing a BUY, which scores 0.9050 by itself. Its
  macro-F1 is 0.53 [0.50, 0.57] and its AUC 0.8189 [0.775, 0.860]: the ranking is
  decent, the 0.5-threshold behaviour is "always BUY". The +0.58-point margin over
  the baseline is 8 test rows.
- **Korea is Japan with more data.** SELL recall 0.327, BUY recall 0.900, accuracy
  0.7135 vs baseline 0.6747 (+3.9 points). The SELL failure there is a lag story
  (§4.3): KR fast-filed rows score 0.9448, slow-filed rows 0.6507.
- **Belgium (n=100) is below chance for both GBDTs** (0.44, AUC 0.47; majority
  baseline 0.57). Small-n — the Wilson interval [0.35, 0.54] includes 0.50 — but it
  is the only country where both kept models score below a coin flip, and it should
  be reported or the country dropped from any per-country claim, not silently
  averaged into the headline.
- **The small countries with high accuracy are majority-tracking too.** ES (n=210,
  acc 0.8905, AUC 0.6889) and FI (n=166, acc 0.7771, AUC 0.5415) have near-chance
  AUCs: their accuracy comes from the BUY share (0.89 / 0.77), not from
  discrimination. Accuracy without AUC or macro-F1 is misleading in exactly these
  cells — one more reason macro-F1 must lead (§7).

### 3.4 Which errors matter financially — and why neither maps to a trading loss

- **False BUY (4,802) is the error a reader would act on, if anyone acted.** The
  literature's signal is in purchases: a BUY call is the only call with a
  returns-relevant interpretation, and 25.3% of the model's BUY calls are wrong
  (precision 0.747). If the labels were ever used as a screen for "interesting"
  filings, the false-BUY rate is the contamination rate of that screen.
- **False SELL (1,790) is the error that hides information.** A BUY filing the model
  calls SELL is a purchase the screen misses — and purchases are the informative
  class. The model misses 11.2% of them; XGBoost misses 16.2% (2,588), RandomForest
  only 5.6% (892) — at the cost of calling 7,010 SELLs BUY.
- **Neither maps to a trading loss, because there is no trade.** A false BUY is not a
  losing purchase: no money is spent, no price is observed after the filing, and the
  filing's own direction is already public. The confusion matrix measures
  label-recovery error on already-public information, not P&L. Any sentence that
  prices these errors — "false BUYs would lose money", "the model would have bought
  the wrong stocks" — would be inventing a trading rule the project never ran and a
  returns series the project never measured. The honest financial statement is:
  *the error asymmetry (2.68× more false BUYs) tells you the model's BUY calls are
  its least trustworthy output, and that is where any future returns evaluation must
  start* (the BUY-precision arm of §2.4 item 3).
- **The asymmetry also has a mechanical reading.** The model leans BUY because the
  test set is 50.0% BUY while the train set is 44.7% BUY and the features that
  separate the classes (trade size, cluster buys) point BUY-ward for the
  high-cluster, high-value rows that dominate the test window. The lean is not tuned
  (no threshold tuning was applied — the standard 0.5 rule) and not calibrated
  (§13: the model over-estimates P(BUY) by ~5 points in the middle bins).

## 4. Confounds

### 4.1 The same-batch effect — restated as a domain confound

The same-batch effect is not only a leakage defect (Phases 2/3/5+6); it is a domain
confound: **a single disclosure event split across rows**. 43.5% of clean rows have a
same-timestamp prior filing by the same insider (390,187 filings); 30,810 rows
(42.3%) sit at exact midnight timestamps (batch publication). A Form 4 with several
transaction lines, or one DART batch, becomes several rows that share a timestamp,
an issuer, an insider — and usually a direction. Counting a batch-mate's BUY as
"recent buying predicts more buying" is near-contemporaneous information, not
history, and the original headline (0.8419) was, to ~5 points, a score on that
confound: original models score 0.85–0.87 on batch-exposed test rows and 0.76–0.79
on batch-free ones. The corrected features remove it by construction (strict `< t`)
and by measurement (corrected no-batch deltas ≤ 0.6 points). Two residuals remain:
(a) under the stricter same-insider flag the corrected deltas are −0.26 to −1.22
points — a composition effect, not leakage (Phase 5+6 §2.2, C64-9); (b) the
*definition* of a filing is still batch-contaminated: the unit of analysis is a
transaction line, not a disclosure event, and no event-level deduplication exists.
The §15 design should consider an event-level sensitivity (collapse same-timestamp,
same-insider, same-issuer lines into one event and re-score).

### 4.2 The BUY-label mixture — measured, and it does not materialise for the US

Phase 4 §3.6 warned that US BUY mixes grants (code A) and option exercises (code M)
with open-market purchases. **Measured in this phase, that mixture is 0 rows in the
modelled US BUY class as coded** (§0): every US BUY row in the raw file (4,906) and
in the clean set (4,774) carries `transaction_code` P; every US row with code A
(8,068), M (6,778), F (6,619) or J (1,459) is `trade_type` OTHER and is removed by
the OTHER drop. The publisher's dataset-page note describes the raw Form 4 code
universe; the publisher's own `trade_type` normalisation already excludes
grants/exercises from BUY. Consequences: (i) the Phase 4 banned claim 16 ("US BUY
means open-market purchase") is **overturned for the US as coded** — US BUY *is*
open-market purchase in this sample, and the final paper may say so with the counts
beside it; (ii) the open-market-only target variant (Phase 4 open item 7) is, for the
US, a no-op — the experiment that matters instead is the *non-US* normalisation:
Philippines code A contributes 413 BUY rows, and the Korean/Chinese numeric codes
were not decoded in this audit, so the mixture question survives only outside the US
and only as an undecoded-codes limitation; (iii) the §11 worst-case bound for the
mixture is vacuous (0 rows — the floor equals the headline), which is itself the
finding. The final paper must disclose the publisher's note *and* the measurement:
"the dataset page notes US BUY can include grants/exercises; in this sample the
publisher's `trade_type` already excludes them (0 US BUY rows carry codes A/M)".

### 4.3 Country as the dominant structure

Country is not a covariate in this project; it is the structure. BUY share runs
0.182 (US) to 0.916 (GB) in the raw data; the per-country majority baseline (0.7060)
is 20.6 points above the global majority (0.4996); country one-hots add ~0 in
ablation (Phase 5+6 §4) only because the country signal travels through `source`
(one-hot) and the country-centred `log_value_rel_country`, which remain in the model.
The per-country error structure (§3.3) shows what that means in practice: the model
tracks each country's majority class (SELL in the US, BUY in GB/KR/JP) and its
discrimination *within* a country is what the AUC measures — 0.9677 in the US,
0.6404 in Japan, 0.6414 in Brazil. A single global headline (0.7935) averages over
countries whose BUY shares differ by 73 points and whose AUCs differ by 33 points.
Any deployment framing — "the model" as one object — is misleading: there are
effectively 19 country-models sharing one threshold, and the threshold is wrong for
most of them (GB SELL recall 0.061 is a threshold failure as much as a feature
failure; REPORT.md §10 item 4 proposes per-country thresholds, correctly).

### 4.4 Reporting lag — a feature that adds ~0, a confound that moves 23 points

The `lag_days` feature is worth ~0 in ablation (Phase 5+6 §4: deltas −0.13 to +0.58
points). But accuracy varies **23 points across lag terciles** (this phase, corrected
LightGBM, cutpoints 2 / 5 days):

| Lag tercile (feature lag, clipped 0–90) | n | Accuracy [95% CI] | SELL recall | BUY recall |
|---|---|---|---|---|
| Low (0–1 days) | 8,797 | 0.8962 [0.890, 0.902] | 0.854 | 0.936 |
| Mid (2–4 days) | 10,616 | 0.8596 [0.853, 0.866] | 0.838 | 0.889 |
| High (5–90 days) | 12,517 | 0.6654 [0.657, 0.674] | 0.430 | 0.856 |

The headline excluding the slowest third is 0.8762 (n=19,413); the slowest third
alone is 0.6654; same-day filings score 0.8731 (n=2,931) and filings lagged >30 days
score 0.6256 (n=3,472). The effect is **not** composition alone: within Korea,
accuracy falls 0.9448 (fast) → 0.6507 (slow) with SELL recall collapsing 0.658 →
0.289 while BUY recall holds at 0.87–0.99; within the US it falls 0.9337 → 0.8783;
within Hong Kong 0.8243 → 0.6516. The high-lag tercile is 39.2% of the test set
(12,517 rows) and is dominated by KR (35.5%), JP (20.4%), HK (15.3%) and BR (9.9%).
Reading: lag marks a subpopulation shift the model does not capture — slowly
reported filings are systematically different filings (different countries, different
filing regimes, plausibly different trader types), and the model, which barely uses
the lag feature, has no way to adjust for it. Lag is therefore a confound twice
over: as a *feature* it is inert, and as a *population marker* it is the strongest
single moderator of accuracy in the project. Two consequences: (i) the headline
0.7935 is propped up by fast-filed rows — the model is a 0.88 model on filings
reported within 4 days and a 0.67 model on the rest; (ii) any returns evaluation
(§2.4) must be lag-aware, because a slow filing's information is stale by
construction — Brazil's 25-day median lag means the "signal" there is a month old
before it exists.

### 4.5 The 90-day window truncates the cluster features at the sample start

The sample starts 13 August 2026 with no pre-August history. Under the strict
`< t` rule, only 34,358 clean rows (47.1%) have *any* strictly-earlier prior filing
in 7 days (vs 57,271 / 78.5% as implemented) and only 16,243 (22.3%) have any
strictly-earlier prior BUY (vs 31,486 / 43.2%). The first weeks of the sample
therefore have systematically thinner cluster features than the later weeks — an
edge effect that is unmeasured in the project (Phase 4 verdict I) and that interacts
with the split: the train set (Aug–Sep) contains the thin-history weeks, the test
set (Oct–Nov) does not. The embargo sensitivity (headline *rises* when the boundary
week is dropped) is consistent with the first test week being hard for a different
reason (thin September history feeding early-October cluster features, plus the
1-October batch spike — Phase 5+6 §5.7), but no experiment separates the
start-truncation effect from the boundary effect. The §15 design must include a
burn-in sensitivity (drop the first 7/30 days of the sample and re-score) alongside
the embargo gap.

## 5. Geographic / device scope, and the demo

- **19 countries modelled, 25 in the raw file, 1 quarter, 1 cut.** The clean set is
  19 countries; the five dropped countries (AT/AU/BG/CH/NL) are never named in REPORT
  §6, which presents "25 countries" as the coverage of the work. The modelled
  population is: filings from 19 countries' regulators, 13 Aug–10 Nov 2026, as
  normalised by PandorLabs. No second quarter, no full ~5M-filing dataset, no
  external validation. The model has never seen a filing from December 2026 or later,
  from a dropped country, or from a market regime outside Q3–Q4 2026.
- **Currencies are not comparable and the model knows it.** Price/value are in local
  currency (21 currencies); the notebook uses `log_value_rel_country`
  (country-median-centred) instead of raw value — the correct choice, and the reason
  the country signal survives the ablation that drops country one-hots.
- **The demo is a 3-sample anecdote, and the corrected demo is different rows.**
  Original demo (REPORT.md §9): KR 오이솔루션 / 솔트룩스 / 벡트로보틱스, 2/3, with
  P(BUY) 0.7012 / 0.9720 / 0.0532. Corrected demo (Phase 3 §4, stable sort): BR HAGA
  S.A. BUY/SELL 0.7566 WRONG; CA Etruscus Resources BUY/BUY 0.9777 and 0.9774 —
  still 2/3, different rows, which itself proves the fragility (193 test rows share
  the earliest test timestamp; the "first 3" depend on sort order). The Wilson 95% CI
  on 2/3 is [0.21, 0.94] — the demo cannot measure anything, and REPORT.md §9's
  "The demo is representative, not cherry-picked: 2 of 3 correct sits close to the
  full-test accuracy of 0.8419" is wrong twice over: 2/3 = 0.667 sits 17.5 points
  below 0.8419 (and 12.7 points below the corrected 0.7935), and the 0.8419 it cites
  is the inflated headline (§17, O-29). The demo's only legitimate role is a plain
  display of three predictions, reported as it ran.

## 6. The "mild overfit" verdict's domain meaning

- **What "not overfit" means here (corrected):** LightGBM train 0.8923, CV 0.8159,
  test 0.7935. Train–CV gap 0.0764 — inside the project's 0.10 rule — so the verdict
  is NOT OVERFIT by its own rule (Phase 5+6 §5.4). Train–test gap 0.0988 sits just
  under the same 0.10 line, and CV–test gap 0.0224 is small: the test score sits just
  below CV, with no optimism signature. The corrected headline is therefore an honest
  generalisation estimate, not a memorisation artefact.
- **What widened, and why.** The corrected train–test gap nearly doubles for the GBDTs
  (LGBM 0.0686 → 0.0988, XGB 0.0592 → 0.0860) while the linear model barely moves
  (0.0397 → 0.0454). LightGBM's train accuracy fell only 1.59 points while its test
  accuracy fell 4.61 points: it keeps memorising train almost as well without the
  batch signal but generalises worse. The mechanism is visible in the
  hyperparameters: LightGBM runs 300 iterations with 31 leaves and **no subsampling,
  no colsampling, no bagging** — nothing regularises it — while XGBoost has
  subsample 0.8 + colsample_bytree 0.8 and its gap widened less. The same-batch
  features were, in effect, doing some of LightGBM's generalisation work for it.
  A regularisation sensitivity for LightGBM belongs in Phase 12 (C64-4).
- **No underfit either — for the kept models.** CV 0.8159/0.8177 sits above the
  project's 0.80 underfit check for both GBDTs. But the check *does* trigger for the
  non-kept models (LR CV 0.7819, RF CV 0.7771) — the report never applies its own
  underfit rule to them. The honest reading: the GBDTs are neither over- nor
  underfit by the project's rules; the linear/tree baselines are underfit by the
  same rules, which is consistent with the task needing non-linear interactions
  (country × size × cluster).
- **Capacity ceiling vs data ceiling — still unseparated.** Two ceilings are conflated
  in REPORT.md §8 ("the honest ceiling"): a *model-family* ceiling (filing-time
  tabular features cannot see the insider's motive) and a *data* ceiling (90 days,
  truncated cluster history, no market data, SELL-heavy label noise of unknown size).
  The ablations separate them partially: no feature group closes the gap to 90%
  (best honest combination 0.7935; removing clusters *costs* 3–4 points), so the
  ceiling is not a missing feature group — it is the task. What would separate them
  fully is the §15 design's sequence-model comparator (REPORT.md §10 item 5) and the
  returns arm (§2.4), neither of which exists.

## 7. Which metric should lead, and why

**Macro-F1 must lead; accuracy must never lead alone; ROC-AUC must never lead.**

1. The classes are near-balanced in test (BUY 0.5004) but the per-class performance
   is not (SELL F1 0.772 vs BUY F1 0.811; SELL recall 0.699 vs BUY 0.888), and the
   cost of error is not equal across classes: a false BUY is the error a reader
   would act on (§3.4). Accuracy weights the two classes by their test shares and
   hides the SELL failure; macro-F1 (0.7917) weights them equally, which matches the
   task ("classify BUY vs SELL").
2. Accuracy is flattered by the US and by majority-tracking: GB accuracy 0.9108 with
   macro-F1 0.53 and SELL recall 0.061; ES accuracy 0.8905 with AUC 0.6889; FI
   accuracy 0.7771 with AUC 0.5415. In those cells accuracy is a majority-baseline
   echo, not a model measurement. Macro-F1 exposes all three.
3. ROC-AUC (0.8998) overstates the usable performance: it is a ranking measure across
   all thresholds, while the deployed rule is the 0.5 threshold that produces 4,802
   false BUYs. GB's AUC 0.8189 against its SELL recall of 0.061 is the cleanest
   demonstration: the model ranks GB rows well and still never calls a SELL. AUC is
   a secondary, threshold-free diagnostic — never the headline, never the selection
   metric.
4. The 90% quality gate is a point-estimate statement, not a confidence statement:
   the corrected best's Wilson interval tops out at 0.7980 — "90% not honestly
   reachable" is a confidence statement here, not just a point-estimate one
   (Phase 5+6 §5.1) — but the gate was evaluated on test accuracy (§14), which is
   the wrong set to gate on.
5. The honest headline format is: "macro-F1 0.7917 (bootstrap 95% CI 0.787–0.796,
   n=31,930); test accuracy 0.7935 (Wilson 95% CI 0.789–0.798); ROC-AUC 0.8998
   (bootstrap 95% CI 0.897–0.903); per-class F1 0.77 (SELL) – 0.81 (BUY); per-country
   accuracy 0.58–0.93".

## 8. TRIPOD+AI / CLAIM-style standards check

This is a model-development report on a public filing collection, not a clinical or
financial-advice model — so TRIPOD+AI (2024) and CLAIM (2024) apply by analogy, and
the finance-specific half of the checklist (López de Prado 2018 purged CV/embargo;
returns-based evaluation) is the binding standard for the economic claims. The
distinction matters: the project should not be failed for lacking a trading backtest
it never claimed, but it must not borrow financial credibility from checklist items
it cannot satisfy.

### 8.1 Reproducibility half — mostly met, with the defects already recorded

| Item (TRIPOD+AI / CLAIM) | Verdict | Evidence |
|---|---|---|
| Title/abstract identify model development, data, setting | Partial | REPORT §1/§2 state dataset, classes, split, metrics — but the abstract headlines the inflated 0.8419 (§17, O-2) and the title claims "only information available at filing time" while the cluster features used same-timestamp filings (O-1) |
| Data source, eligibility, dates | Met | Kaggle collection, PandorLabs; 137,513 rows, 90-day span; per-country counts reproduced exactly (Phase 2 §1) |
| Outcome definition | **Not met in substance** | "Outcome" = publisher-normalised `trade_type`; the label definition (US BUY = code P only, §4.2) was never stated, and the direction label is already encoded in the filing's own fields |
| Predictors defined, timing, measurement | Partial | 22 features listed (REPORT §5.7); cluster-feature timing is misstated ("only earlier filings") — the defining defect of the project (C-01) |
| Sample size / flow | Met | Full flow 137,513 → 72,916 → 40,986/31,930, replayed with 0 mismatches (Phase 2 §4/§5) |
| Missing data | Partial | Key fields 0 missing; money fields still carry 6,447–11,363 missing values each, handled by median imputation — but REPORT §6 says "100% ready" (O-12) |
| Model development: algorithms, hyperparameters, tuning | Partial | All 4 models + hyperparameters stated; selection by **test** accuracy (C64-2) — the opposite of the clean procedure; no tuning is reported at all (hyperparameters are stated, not searched) |
| Internal validation | Partial | 3-fold TimeSeriesSplit on train only (correct); but single seed 42 for the headline; no validation split; no purge/embargo gap; CV means only, no per-fold spread in the project (audit adds it) |
| Performance measures + uncertainty | Partial | Accuracy/macro-F1/per-class reported; **no CIs in the project** (audit adds them: Phase 5+6 §5.1, §12 here); calibration absent from the project (audit-computed §13) |
| Code / data availability | Partial | Notebook + results CSV present; no model file in the project folder; data via Kaggle (public, CC BY 4.0); staged `results_summary.csv` mixes computed and literal rows in the original (C-02, fixed in the corrected notebook) |
| Limitations disclosed | Partial | REPORT §8 discloses the motive-blindness limitation honestly — but §§2/4/5/7/8 contain the 31 overreaching sentences catalogued in §17, and the per-country and lag-tercile failures are undisclosed |

### 8.2 Finance-validity half — not met, and mostly not applicable to this design

| Item | Verdict | Evidence |
|---|---|---|
| Returns / economic evaluation | **Absent** | No market data, no abnormal returns, no portfolio — the economic question is unanswered by design (Phase 4 verdict F: Weak) |
| Tradability / filing-date execution | **Absent** | Returns would have to be measured from the filing date (median lag 3 days, BR 25, KR 20); no such analysis exists |
| Purged CV / embargo | Partial | Time split + TimeSeriesSplit CV follow the walk-forward family (López de Prado 2018); no purge/embargo gap in the main split — the embargo sensitivity is audit-computed, not project output |
| Subgroup / fairness analysis (country, lag, regime) | **Partially measurable now** | No subgroup analysis in the project; this phase supplies per-country (§3.3, §12) and lag-tercile (§4.4) tables for the first time |
| Decision thresholds / utility / net benefit | Absent | No threshold analysis; the 0.5 rule is untuned; per-country thresholds are proposed (§10 item 4) but the error counts cited are stale (O-31) |
| Failure / error analysis | Partial in project; now complete in audit | REPORT §7.2 gives the confusion matrix but calls the errors "roughly balanced" (O-17) and never names the false-BUY asymmetry; this phase supplies the counts (§3) and all four matrices |
| Explainability | Weak | Gain-based importance only (and the published table is the inflated one); no SHAP/permutation importance, no per-country explanation, no calibration analysis — while the insider-ML literature already uses SHAP alongside GBDT |
| Intended use, target population | Contradicted in framing, absent in substance | The report never claims investment advice (good) but never states an intended use either — "predicting the direction of an insider trade" (§1) is a task description, not a use case; the only honest use is a benchmark for this dataset |

**Net assessment:** as a *reproducible benchmarking report* the work is above the
field's median (exact counts, disclosed defects, CV discipline, honest demo intent,
no returns overreach); as a *financial model* it scores near zero on the validity
half — which is fine, because it is not one, provided the final paper says so in the
same breath as its numbers. The standards failure in the current REPORT.md is not
the absence of a backtest; it is that §§2/4/5/7/8 borrow absolute and honest-evaluation
language ("honest headline", "honestly evaluated", "only earlier filings", "no future
information leaks in", "100% ready") while the headline itself is the inflated
number and the evaluation selected its winner on the test set.

## 9. Honest scope sentence (for the final paper)

> On the PandorLabs Global Insider Trading Filings sample (137,513 filings, 25
> countries, 13 August–10 November 2026), after removing non-directional filings and
> unusable dates to a clean set of 72,916 filings (19 countries), a LightGBM
> classifier (300 iterations, 31 leaves, learning rate 0.05) trained on filings before
> 1 October 2026 (40,986 rows) with strictly-earlier 7/30-day issuer-cluster features
> and reporting lag classifies BUY vs SELL on 31,930 later filings at 0.7935 test
> accuracy (Wilson 95% CI 0.789–0.798) and 0.7917 macro-F1 (bootstrap 95% CI
> 0.787–0.796), ROC-AUC 0.8998 — the first classifier built on this dataset (published
> November 2026) — while the originally published 0.8419 (XGBoost) is disclosed as
> inflated by same-timestamp batch filings, no model reached 90%, XGBoost is
> statistically tied at 0.7919 (McNemar p = 0.28), per-country accuracy ranges from
> 0.9271 (US) to 0.5848 (Japan) with the model below the per-country majority baseline
> in Brazil, SELL recall is 0.699 against BUY recall 0.888, accuracy falls to 0.6654
> on the slowest-reported third of test filings, and the model classifies the
> direction of already-filed trades rather than predicting future returns, so it says
> nothing about whether any trade is profitable.

---

# PART B — PHASE 10: ROBUSTNESS / SENSITIVITY

## 10. Error-analysis summary (detail in §3)

- **Errors are asymmetric, not balanced.** Corrected LightGBM test: 6,592 errors;
  false BUY 4,802 (73% of all errors) vs false SELL 1,790 (27%). The top error is a
  single cell, SELL→BUY, at 15.0% of the whole test set. Every model shows the same
  asymmetry (ratios 1.57×–7.86×), and it *grew* with the correction (original XGB
  1.49× → corrected LGBM 2.68×).
- **Errors flow downhill into BUY.** The model leans BUY whenever a filing is
  ambiguous: BUY recall 0.888 against precision 0.747; RandomForest is the extreme
  (BUY recall 0.944, SELL recall 0.561). The lean is a property of the features and
  the labels, and the choice between LGBM and XGB is partly a choice about which
  error asymmetry to accept (§3.2).
- **Errors concentrate in the weak countries and the slow filings.** Japan (SELL
  recall 0.235), the UK (0.061), Korea (0.327) and the high-lag tercile (SELL recall
  0.430) are where the SELL failure lives; the US is the one country where SELL
  recall is high (0.956) and BUY recall is the weak side (0.798).
- **No error is a labelling error on the available evidence.** The one measured
  label-definition risk (US BUY mixture) is 0 rows as coded (§4.2, §11); the
  remaining 6,592 errors are genuine model errors on the given labels. What the
  project never did: no error review of individual filings, no sampled manual review
  of the false-BUY cluster, no analysis of whether errors track issuer size or
  insider role beyond the group means, no per-country threshold analysis (REPORT.md
  §10 item 4 proposes it with stale counts), no SHAP/permutation explanation of
  *which* features drive the SELL→BUY confusion. The 22-feature model could be
  partly learning "which country/regime this filing came from" rather than "which
  direction" — measured as an opportunity (§4.3), not yet tested as a mechanism, and
  the observed behaviour (US SELL recall 0.956 vs JP 0.235) argues the country
  structure dominates the error pattern.

## 11. Label-noise sensitivity and the worst-case bound

### 11.1 The measured label-definition risk — and a correction to Phase 4 §3.6

The only *measured* label-definition mechanism in this project is the BUY-label
mixture: whether the BUY class contains grants/exercises as well as open-market
purchases. The arithmetic (this phase, from the cached CSV):

| Quantity | Value |
|---|---|
| US BUY rows in the raw file, by `transaction_code` | **4,906 — all code P** (open-market purchase) |
| US BUY rows in the clean set, by code | **4,774 — all code P** |
| US BUY rows in the test set, by code | **1,766 — all code P** |
| US rows with code A (grant) / M (exercise) / F / J | 8,068 / 6,778 / 6,619 / 1,459 — **all `trade_type` OTHER** |
| Non-US code-A BUY rows (Philippines) | 413 of 413 PH code-A rows are BUY (undecoded — what code A means in PH is unknown) |

Two consequences follow. First, **Phase 4 §3.6's mixture concern does not materialise
in the modelled US BUY class**: the publisher's `trade_type` normalisation already
excludes grants/exercises from BUY, so the open-market-only target variant (Phase 4
open item 7) is a no-op for the US — the experiment that matters is decoding the
non-US codes, not rebuilding the US target. Second, the worst-case bound for the
mixture is vacuous, and the vacuity is the finding: there are 0 mixture rows to strip,
so the hostile floor equals the headline (table below). The *unmeasured* part of label
risk — ordinary mislabelling (a filing normalised to the wrong direction by the
publisher, with no code to betray it) and the undecoded non-US codes — is unbounded
by this audit: no regulator cross-check exists, so the true label-error rate is
unknown and this bound does not cover it. The bound below is therefore a bound on the
*measured* mechanism only, stated explicitly.

### 11.2 Worst-case bound (headline) — mixture mechanism

| Floor | Accuracy | Macro-F1 | Reading |
|---|---|---|---|
| Headline (as measured) | 0.7935 (25,338/31,930) | 0.7917 | — |
| Hostile floor (strip all mixture-test rows the model got right) | **0.7935** (25,338/31,930) | **0.7917** | Unchanged — there are 0 US BUY grant/exercise rows in test, so there is nothing spurious to strip |
| Strip-all (remove all mixture rows regardless) | **0.7935** (25,338/31,930) | **0.7917** | Identical — the denominator does not move either |
| Opposite reading (mixture rows are true BUYs) | 0.7935 | 0.7917 | Identical — the labels are as coded |

So the coherent worst case for the *measured* label-mixture mechanism is: **the
headline cannot be deflated at all by this mechanism — the bound is degenerate, and
the Phase 4 mixture warning is refuted for the US as coded**. This is the opposite
of Project 63's label-noise story (where the noise moved the headline upward by up
to 1.7 points): here the measured mechanism moves nothing, and the paper must say
so rather than carrying a mixture caveat the data does not support. What the paper
*must* still carry is the unmeasured part: the publisher's note ("US BUY includes
grants/exercises") is true of the raw Form 4 code universe and false of this sample's
BUY class *because* the publisher's normalisation excludes them — a distinction the
final paper has to state in one sentence with the counts, or a reader who checks the
dataset page will think the paper hid the mixture.

### 11.3 What cannot be bounded at all: ordinary mislabelling + the same-batch residual

- **Ordinary mislabelling** (a filing normalised to the wrong direction, or a filer
  typo in price/value that flips the model's reading) is unmeasured and unbounded:
  the dataset page itself warns "a few filings contain filer typos in price or
  value". The 0-row mixture bound covers the code-defined mechanism only.
- **Same-batch residual:** the corrected features are strictly past-only, but the
  *unit of analysis* is still a transaction line, not a disclosure event — the same
  event split across rows can still share a direction through the issuer's other
  (strictly earlier) lines. The corrected no-batch deltas (≤ 0.6 points, Phase 5+6
  §2.2) bound the row-level effect; the event-level effect is unmeasured (§15 item 5).
- **Sensitivity summary table**

| Sensitivity | Measurement | Effect on headline |
|---|---|---|
| Label mixture, measured mechanism (US BUY grants/exercises) | 0 rows in raw / clean / test US BUY (all code P) | **Zero**; floor = headline = 0.7935 (bound vacuous — the Phase 4 concern is refuted for the US) |
| Label mixture, unmeasured mechanism (non-US codes; PH code A 413 BUY rows) | Codes undecoded | Unbounded; must be stated as a limitation |
| Label noise, unmeasured mechanism (ordinary mislabelling / filer typos) | No regulator cross-check exists | Unbounded; must be stated as a limitation |
| Same-batch, original features | No-batch XGB 0.7938 vs full 0.8419 | −4.81 points (the published headline's inflation) |
| Same-batch, corrected features | No-batch ≈ full (deltas ≤ 0.6 points) | ≤ 0.6 points; the fix works |
| Reporting lag tercile (see §12) | Low 0.8962 / mid 0.8596 / high 0.6654 | Headline excluding slowest third: 0.8762; slowest third alone: 0.6654 |
| Test-selection (see §14) | Winner's curse +0.01 pts; CV-selection cost 0.16 pts | Negligible in magnitude; the procedure is still wrong |
| Embargo, boundary week (Phase 5+6 §5.7) | Subset +2.1–2.3 pts; retrain +1.7–1.8 pts | Headline rises — no boundary inflation; first test week is hardest |

## 12. Per-class confidence intervals and subgroup analysis

### 12.1 Corrected LightGBM per-class CIs (test n=31,930) — Wilson z=1.96; F1 bootstrap 2,000 resamples, seed 42

| Class | Support | Recall [95% CI] | Precision [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|---|
| SELL | 15,953 | 0.6990 [0.692, 0.706] | 0.8617 [0.856, 0.868] | 0.7719 [0.766, 0.777] |
| BUY | 15,977 | 0.8880 [0.883, 0.893] | 0.7471 [0.741, 0.753] | 0.8115 [0.807, 0.816] |

Reading: on n≈16,000 per class, one filing is 0.006 points of recall, and the
intervals say so directly — the SELL/BUY recall gap (0.699 vs 0.888) is 19 points
with CIs that do not overlap: the asymmetry is real, not sampling noise. The F1 CIs
do not overlap either ([0.766, 0.777] vs [0.807, 0.816]). With n=31,930 the headline
is nailed down to ±0.45 points; the uncertainty that matters is not sampling
uncertainty but the subgroup spread (§12.2–12.3), which the headline CI hides.

### 12.2 Per-class CIs, all models (corrected features)

| Model | SELL recall [95% CI] | BUY recall [95% CI] | SELL F1 [boot CI] | BUY F1 [boot CI] | Macro-F1 [boot CI] |
|---|---|---|---|---|---|
| LightGBM | 0.699 [0.692, 0.706] | 0.888 [0.883, 0.893] | 0.772 [0.766, 0.777] | 0.811 [0.807, 0.816] | 0.792 [0.787, 0.796] |
| XGBoost | 0.746 [0.739, 0.752] | 0.838 [0.832, 0.844] | 0.782 [0.776, 0.786] | 0.801 [0.796, 0.806] | 0.792 [0.786, 0.796] |
| Logistic Regression | 0.630 [0.623, 0.638] | 0.891 [0.886, 0.896] | 0.725 [0.719, 0.730] | 0.788 [0.783, 0.793] | 0.757 [0.752, 0.761] |
| RandomForest | 0.561 [0.553, 0.568] | 0.944 [0.941, 0.948] | 0.694 [0.688, 0.699] | 0.792 [0.788, 0.797] | 0.743 [0.738, 0.748] |

Reading: every model's SELL recall CI sits below every model's BUY recall CI — the
SELL weakness is not a one-model artefact. But the macro-F1 CIs of LightGBM and
XGBoost overlap almost entirely ([0.787, 0.796] vs [0.786, 0.796]): no per-class
ranking *between the top two models* is supportable beyond "XGBoost is more
balanced, LightGBM leans BUY". The LogReg/RF macro-F1 CIs sit 3–5 points below,
separated from the GBDTs — the gap to the baselines is real.

### 12.3 Subgroup analysis — per-country and lag tercile (verified in this phase)

Per-country accuracy (corrected LightGBM) with Wilson 95% CIs and bootstrap
macro-F1 / AUC CIs (400 resamples), countries with n ≥ 600:

| Country | n | BUY share | Accuracy [95% CI] | Macro-F1 [95% CI] | ROC-AUC [95% CI] | Model − majority |
|---|---|---|---|---|---|---|
| US | 9,746 | 0.181 | 0.9271 [0.922, 0.932] | 0.877 [0.869, 0.885] | 0.968 [0.964, 0.971] | +0.1083 |
| CA | 2,677 | 0.729 | 0.8465 [0.832, 0.860] | 0.787 [0.770, 0.805] | 0.894 [0.880, 0.906] | +0.1173 |
| IN | 716 | 0.601 | 0.8492 [0.821, 0.874] | 0.842 [0.814, 0.870] | 0.930 [0.912, 0.947] | +0.2486 |
| CN | 620 | 0.619 | 0.8306 [0.799, 0.858] | 0.806 [0.772, 0.841] | 0.900 [0.872, 0.925] | +0.2113 |
| FR | 658 | 0.654 | 0.8313 [0.801, 0.858] | 0.793 [0.756, 0.831] | 0.860 [0.824, 0.895] | +0.1778 |
| GB | 1,390 | 0.905 | 0.9108 [0.895, 0.925] | 0.535 [0.500, 0.569] | 0.819 [0.775, 0.860] | +0.0058 |
| HK | 4,955 | 0.604 | 0.7007 [0.688, 0.713] | 0.667 [0.653, 0.680] | 0.794 [0.782, 0.806] | +0.0967 |
| KR | 5,780 | 0.675 | 0.7135 [0.702, 0.725] | 0.618 [0.605, 0.631] | 0.802 [0.792, 0.813] | +0.0388 |
| JP | 2,755 | 0.512 | 0.5848 [0.566, 0.603] | 0.524 [0.506, 0.543] | 0.640 [0.621, 0.662] | +0.0726 |
| BR | 1,243 | 0.341 | 0.6404 [0.613, 0.667] | 0.605 [0.579, 0.632] | 0.641 [0.607, 0.670] | **−0.0185** |

Reading: the accuracy CIs of the US [0.922, 0.932] and Japan [0.566, 0.603] do not
overlap — the country gap is real, not sampling noise. But within the weak group,
JP [0.566, 0.603] and BR [0.613, 0.667] overlap, so the "second-worst" ordering of
Japan vs Brazil is established only in point estimates. GB's accuracy CI [0.895,
0.925] overlaps the US CI's lower half while its macro-F1 CI [0.500, 0.569] sits
35 points below the US macro-F1 CI — the accuracy/macro-F1 divergence *is* the
finding for GB. No demographic, regime or insider-level subgroup exists in the data
(Phase 2 §9), so no subgroup analysis beyond per-country and lag-tercile is
possible. The per-country table above *is* the subgroup analysis the data supports.

Lag-tercile subgroup (corrected LightGBM; cutpoints 2 / 5 days on the feature lag):

| Lag tercile | n | Accuracy [95% CI] | SELL recall | BUY recall |
|---|---|---|---|---|
| Low (0–1 days) | 8,797 | 0.8962 [0.890, 0.902] | 0.854 | 0.936 |
| Mid (2–4 days) | 10,616 | 0.8596 [0.853, 0.866] | 0.838 | 0.889 |
| High (5–90 days) | 12,517 | 0.6654 [0.657, 0.674] | 0.430 | 0.856 |

The low–high gap is 23.1 points with CIs that do not overlap ([0.890, 0.902] vs
[0.657, 0.674]). Within-country confirmation (§4.4): KR 0.9448 → 0.6507, US 0.9337
→ 0.8783, HK 0.8243 → 0.6516. The test set's lag composition therefore flatters or
deflates the headline by construction: a test window with faster reporting would
score higher with the same model. No other subgroup (weekday, month, relationship,
insider role) was analysed in this phase — the lag and country tables exhaust what
the task asked for, and the role/weekday splits are open items for Phase 12 only if
a hypothesis attaches to them.

## 13. Calibration (audit-computed — NOT project output; extended from Phase 5+6 §6)

**Status in the project: missing.** No predicted probabilities are saved, no log-loss,
Brier score, ECE, or reliability diagram exists in either notebook or in REPORT.md.
The numbers below are this phase's audit computation from the Phase 5+6 stored
refit probabilities on the test set (n=31,930; the ECE/log-loss values reproduce
Phase 5+6 §6 to <0.001). Reference point: chance log-loss ln 2 = 0.693; every model
beats chance comfortably. XGBoost is the best-calibrated model (lowest log-loss,
Brier and ECE) despite ranking 2nd on corrected accuracy — calibration and accuracy
disagree about which model is "best", which is itself a reason the paper should
report both.

| Model | Log-loss | Brier | ECE-10 | ECE-5 | Mean max-prob |
|---|---|---|---|---|---|
| XGBoost | **0.3809** | **0.1276** | **0.0133** | **0.0124** | 0.7928 |
| LightGBM | 0.3818 | 0.1279 | 0.0271 | 0.0266 | 0.8108 |
| Logistic Regression | 0.4658 | 0.1529 | 0.0673 | 0.0673 | 0.7852 |
| RandomForest | 0.4606 | 0.1525 | 0.0714 | 0.0635 | 0.7203 |

Reliability detail — LightGBM, 10 bins (predicted P(BUY) vs observed BUY fraction;
n per bin shown, so the reader sees n=31,930 supports 10 bins comfortably):

| Bin (P(BUY)) | n | Mean P(BUY) | Observed BUY frac | Gap (pred − obs) |
|---|---|---|---|---|
| [0.0, 0.1] | 7,813 | 0.020 | 0.012 | +0.008 |
| [0.1, 0.2] | 876 | 0.146 | 0.115 | +0.031 |
| [0.2, 0.3] | 894 | 0.254 | 0.246 | +0.008 |
| [0.3, 0.4] | 1,306 | 0.353 | 0.385 | −0.032 |
| [0.4, 0.5] | 2,052 | 0.455 | 0.424 | +0.031 |
| [0.5, 0.6] | 4,164 | 0.560 | 0.506 | **+0.053** |
| [0.6, 0.7] | 3,480 | 0.636 | 0.578 | **+0.058** |
| [0.7, 0.8] | 1,815 | 0.751 | 0.702 | **+0.049** |
| [0.8, 0.9] | 2,171 | 0.852 | 0.797 | **+0.056** |
| [0.9, 1.0] | 7,359 | 0.964 | 0.960 | +0.005 |

Reading: LightGBM is **systematically over-confident toward BUY in the middle bins**
— it over-estimates P(BUY) by ~5 points across [0.5, 0.9], the bins where the
4,802 false BUYs live. The extremes are nearly calibrated (top bin 0.964 vs 0.960;
bottom bin 0.020 vs 0.012). The 5-bin version is the honest one for comparison
(ECE-5 0.0266 vs ECE-10 0.0271 — the ECE is nearly binning-independent here):
[0.0, 0.2] n=8,689, pred 0.033 vs obs 0.023; [0.2, 0.4] n=2,200, 0.313 vs 0.329;
[0.4, 0.6] n=6,216, 0.525 vs 0.479; [0.6, 0.8] n=5,295, 0.675 vs 0.620; [0.8, 1.0]
n=9,530, 0.939 vs 0.923. The middle-bin over-confidence is the calibration
signature of the §3 lean: the model says BUY more strongly than the base rates
warrant, exactly where it is wrong most often.

XGBoost's reliability is the mirror image: its middle bins are nearly calibrated
([0.5, 0.6] pred 0.547 vs obs 0.538; [0.6, 0.7] 0.646 vs 0.642; [0.7, 0.8] 0.749 vs
0.729) and its top bin is slightly under-confident (0.961 vs 0.974). That is why
XGBoost's ECE (0.0133) is half LightGBM's (0.0271) at essentially identical accuracy
— and why the kept model is the worse-calibrated of the top two. The final paper
must not claim calibrated probabilities; nothing in the project supports it, and a
reliability diagram is still missing (Phase 12, C64-5).

Per-class calibration (mean P(true class) on test rows of that class) — LightGBM:
SELL 0.725 vs BUY 0.774; XGBoost: SELL 0.743 vs BUY 0.741; LogReg: SELL 0.638 vs BUY
0.773; RF: SELL 0.639 vs BUY 0.695. LightGBM is least sure exactly where it fails
most (true SELLs, mean P(SELL) 0.725) — which is the honest behaviour for a hard
class, and the reason no probability from this model should be presented as a
trading confidence. (Per-class one-vs-rest Brier is the same quantity for both
classes in a binary task — 0.1279 for LightGBM — so it is not tabulated per class.)

Per-country calibration (ECE-10, corrected LightGBM): US 0.0014, CA 0.0023, GB
0.0029, HK 0.0035, IN 0.0042, KR 0.0055, FR 0.0056, CN 0.0059, JP 0.0064, BR 0.0169
(XGBoost agrees everywhere to ≤0.003). Brazil is the worst-calibrated country for
both models (0.017) — the country where the model also loses to the baseline. The
per-country ECEs are all small in absolute terms; the calibration problem is global
(the middle-bin BUY over-confidence), not country-specific.

## 14. Test-selection effect — quantified

### 14.1 What happened

There is **no validation split in this project.** The design is train/test only
(time split 40,986/31,930). Model selection in the corrected notebook (cell 33) is
`best = max(model_rows, key=lambda r: r["test_accuracy"])` — the winner is chosen by
**test** accuracy, in code, explicitly — and the 90% quality gate is evaluated on
test accuracy too. The original notebook's positional selection (Phase 3 C-11) also
resolves to the test ranking. The test set is therefore spent twice: once to crown
the winner and once to report its headline. This is the opposite of Project 63,
where selection was by validation accuracy. Phase 5+6 check 1 is a FAIL; check 5
is PARTIAL (CV is the only independent validation, and it disagrees with test on
the winner).

### 14.2 What the test-selection cost, in headline points

| Quantity | Value |
|---|---|
| Headline under test-selection (LightGBM) | 0.7935 |
| Headline under CV-selection (XGBoost, CV 0.8177 vs 0.8159) | 0.7919 |
| **Cost of the wrong selection rule, as measured** | **0.16 points (51 test rows)** |
| Winner's-curse bound, had selection been by test (Phase 5+6 §5.6, bootstrap 2,000 resamples) | **+0.01 points** (expected max 0.7937 vs expected LGBM 0.7935) |
| Bootstrap resamples where some *other* model beats LightGBM on test | **13.8%** (Phase 5+6 §5.6) |
| Seed-2 test ranking (Phase 5+6 §5.3) | XGBoost wins outright (0.7965 vs 0.7935) |
| Embargo-retrain ranking (Phase 5+6 §5.7) | XGBoost wins (0.8111 vs 0.8101) |

Reading: the procedure is wrong and the outcome, this time, is barely affected —
because the top two models are near-tied, picking the max of them overfits the test
set by almost nothing (+0.01 points), and the CV-selection headline differs from the
test-selection headline by only 0.16 points. Both facts must be stated together: a
+0.01-point bound does not excuse test-based selection, it only bounds its damage
here. The reported Wilson interval [0.7891, 0.7980] is therefore optimistic by at
most ~0.01 points — negligible against the interval's own ±0.45-point width, and
negligible against the 34-point country spread and the 23-point lag spread, which
are the uncertainties that actually matter for this headline.

### 14.3 What the 90% test gate cost (the real selection effect)

The gate (REPORT §5/§8: kept models must clear 90% on the held-out test) cost
nothing in the kept-model decision — no model clears 90% in either feature version,
so the gate retains the best honest model and reports it as-is, exactly as the
fallback prescribes. But the gate's *framing* cost is real: it is evaluated on the
test set, so the gate itself is a second use of test data for a decision, and it
presents "90% not honestly reachable" as a property of the task when it is a
property of these features on this 90-day sample (Phase 4 banned claim 13; §17,
O-3/O-26/O-27). The honest correction (Phase 12) is a validation split or CV-based
selection, with the test set touched once for the final report and the gate
evaluated on validation — the design in §15.

### 14.4 What the flaw costs the paper

The paper *can* present 0.7935 / 0.7917 as approximately unbiased estimates of the
selected model's performance — the winner's-curse bound is +0.01 points and the
CV–test gap is small (0.0224). What it cannot present is (a) "LightGBM is the best
model" as an established result (McNemar p = 0.28; CV ranks XGBoost first; seed 2
flips the ranking; P(other beats LGBM) = 0.138); or (b) the 0.7935 as the product of
a clean selection procedure (it is the max of four models on the same set it is
reported on). The fix is the design in §15.

## 15. Validation-split / nested-CV design (NOT executed — design only)

A design that would fix the test-based selection (C64-2), the missing validation
split, the unmeasured start-truncation (§4.5), the event-level batch residual
(§4.1), the lag confound (§4.4), the missing sequence-model comparator (REPORT.md
§10 item 5) and the unanswered economic question (§2.4) together. Nothing below was
run; it is specified here for Phase 12.

**Precondition (must happen first): the corrected notebook is the base.** All design
steps below start from the Phase 3 corrected notebook (strict `< t` cluster bound,
stable sort, zero-holding → NaN, computed selection table) — never from the original
notebook, whose features are same-batch-contaminated.

**Design — time-based nested CV with a locked holdout:**

1. **Splits (once, frozen before any model runs):** keep the 1-Oct-2026 cut as the
   outer boundary, and carve a **validation split out of train**: train-fit on filings
   before 1 Sep 2026, validation on 1–30 Sep 2026 (a full month, ~15k rows — large
   enough for per-country validation on US/KR/HK/JP/CA). The test set (Oct+) is
   locked and touched exactly once, at the end, for the selected model only. Report
   the per-country and lag-tercile composition of all three splits and reject the
   draw if any country's validation share differs from its train share by > 3 points
   (the composition check the current split never had).
2. **Embargo gap at the boundary (mandatory, both boundaries):** a 7-day embargo gap
   between fit and validation (train-fit ends 24 Aug, validation starts 1 Sep) and
   between validation and test (validation ends 24 Sep, test starts 1 Oct). Phase
   5+6 showed the headline RISES when the boundary week is dropped — the design
   must still include the gap, because the embargo is a validity requirement (no
   same-issuer filings straddling the boundary), not a score optimisation; the
   embargo sensitivity is reported alongside the headline, not instead of it.
3. **Inner loop (model selection, fit+validation only):** 3-fold TimeSeriesSplit CV
   on the fit set (same as now) **plus** selection by validation macro-F1 (primary)
   with accuracy as secondary — never by test. All four models, plus a mandatory
   LightGBM regularisation arm (subsample/bagging, fewer leaves — C64-4, given the
   widened train–test gap) and a mandatory sequence-model comparator (a model over
   each issuer's filing sequence, REPORT.md §10 item 5 — the comparator is mandatory,
   and it is what decomposes the 0.7935-vs-0.90 gap into model gap vs task gap).
   Report per-fold scores and the sample std (fixes C64-6). The scaler stays inside
   a `Pipeline` in every fold (already correct — Phase 5+6 §8 check 3).
4. **Burn-in sensitivity (inside the inner loop):** one arm drops the first 30 days of
   the sample (13 Aug–11 Sep) from fit, so the cluster features are never built on
   truncated history — this tests the §4.5 start-truncation effect directly instead
   of asserting it. Report the validation macro-F1 with and without the burn-in.
5. **Event-level batch sensitivity (inside the inner loop):** one arm collapses
   same-timestamp, same-insider, same-issuer lines into one event (direction by
   majority, size summed) and re-scores — this tests whether the transaction-line
   unit of analysis flatters the headline beyond the row-level no-batch sensitivity
   (Phase 5+6 §2.2), which cannot see it.
6. **Lag handling (inside the inner loop):** add one arm with lag-stratified
   evaluation (report validation macro-F1 by lag tercile, §4.4) and one arm that
   drops the `lag_days` feature entirely (the ablation says it is worth ~0 — confirm
   on validation, and confirm the tercile table does not move). The lag-tercile table
   is a required output of every arm, not an optional extra.
7. **Open-market-only target variant (once, on the frozen splits):** rebuild the
   target as open-market-only using the decoded non-US `transaction_code` values
   (Philippines code A is the known case, 413 BUY rows; the Korean/Chinese numeric
   codes need decoding first — §4.2). For the US the variant is a no-op by
   measurement (all US BUY is code P) and is reported as such, not run as if it
   could move the headline.
8. **Outer evaluation:** refit the selected model on fit+validation; evaluate *once*
   on the locked holdout (Oct+). Report macro-F1 (primary), accuracy, per-class F1
   with bootstrap CIs, the per-country table with Wilson CIs, the lag-tercile table,
   and audit-computed calibration (log-loss / Brier / ECE from the stored
   probabilities, with a 5-bin reliability diagram — n=31,930 supports 10 bins, §13,
   but the 5-bin version is the honest comparison). The quality gate (macro-F1 ≥
   0.90, restated from the current accuracy gate) is evaluated on the holdout only,
   and all models are holdout-evaluated and reported — no gate suppresses any model.
9. **Returns / market-data evaluation arm (separate track, same frozen splits):**
   join post-filing prices and a market benchmark to the holdout filings; compute
   abnormal returns from the *filing* date (not the transaction date) for the
   model's BUY calls vs its SELL calls vs the per-country baseline's implied calls,
   split by the model's confidence and by lag tercile. This is the experiment that
   decides whether §2.4's questions have answers; until it exists, no returns
   sentence is writable. It needs market data the project does not have — flag it as
   the blocking dependency, not as a Phase 12 notebook task.
10. **Stability:** repeat steps 1–8 with two more outer draws (validation = August,
    test = September; validation = September, test = October is the main draw — i.e.
    a rolling-origin evaluation with three origins); report the mean, SD and range
    of holdout macro-F1 across origins *for every model*, not just the winner — this
    measures the split-draw variance that no current number captures, and it decides
    whether LightGBM or XGBoost is kept. Expected cost: ~3× the current compute
    (classical training is minutes; the sequence comparator dominates).
11. **Reporting rule:** the holdout numbers are reported once, with their origin; the
    inner-CV and validation numbers are the selection evidence; the two are never
    mixed. Every number is labelled with its data scale and its split in the same
    table. The "first model on this dataset" claim carries the dataset-date qualifier
    and the Code-tab check (§16, D64-8).

**What this design does not fix:** ordinary mislabelling (needs a regulator
cross-check, §11.3); the single-quarter scope (needs a second quarter of filings,
§2.4 item 5); the SELL-information problem (needs market data to tell a liquidity
sale from an information sale — no design fix exists from filing fields alone).

## 16. Open items (Phases 9+10; D64-* are new, others carried)

| # | Item | Owner phase |
|---|---|---|
| D64-1 | **Major — REPORT.md headlines the inflated 0.8419 / XGBoost-best** (§§2/7/8/9 + README). Rewrite every headline number to the corrected LightGBM 0.7935 (macro-F1 0.7917), with XGBoost tied at 0.7919 and the 0.8419 disclosed as same-batch-inflated with the no-batch 0.7938 alongside it. | Phase 12 / 22 |
| D64-2 | **Major — "past-only / only earlier filings / no future information leaks in" false as implemented** (§§2/4/5 + README; C-01/P2-1). Rewrite every occurrence to the strict `< t` wording with the same-batch disclosure; the absolute "no future information" must go (Phase 4 banned claim 19 stands). | Phase 12 / 22 |
| D64-3 | **Major — REPORT.md §7.5 clean-set table wrong** (lag +8.70 vs +2.17 days; strongest correlation −0.077 log_value vs +0.055 log_shares). Replace with the Phase 3 corrected-notebook clean-set table (cell 24 output). | Phase 12 / 22 |
| D64-4 | **Major — per-country unevenness unreported** (US 0.9271 vs JP 0.5848; BR below baseline; GB SELL recall 0.061; BE below chance). Add the §12.3 per-country table to the report; scope every "global" sentence to carry it. | Phase 12 / 22 |
| D64-5 | **Major — selection by test, no validation split** (C64-2 carried; quantified in §14: cost 0.16 pts under CV selection, winner's curse +0.01). Implement the §15 design; re-crown the best model under CV/validation selection. | Phase 12 |
| D64-6 | **Major — lag-tercile collapse unreported** (high-lag third 0.6654, SELL recall 0.430; KR 0.9448→0.6507 within-country). Add the §4.4/§12.3 lag tables; the headline must carry the lag composition. | Phase 12 / 22 |
| D64-7 | Minor — "90% was not honestly reachable" unscoped (§§2/8). Scope to "with these filing-time features on this 90-day sample". | Phase 12 / 22 |
| D64-8 | Minor — "first model on this dataset" lacks the dataset-date qualifier (§§2/4/9); Kaggle Code-tab live-browser check still pending (Phase 4 open item 1). Add "(dataset published November 2026)" everywhere; do the Code-tab check. | Phase 12 / 22 |
| D64-9 | Minor — §7.2 "roughly balanced" errors wrong on the corrected matrix (4,802 vs 1,790, 2.68×). Rewrite from the corrected matrix (§3.1). | Phase 12 / 22 |
| D64-10 | Minor — §7.3/§7.4 cluster-importance story is the inflated version (0.2549, prior7_buys 0.1419, 78.5%/43.2%). Replace with corrected values (prior7_buys 7th; strictly-earlier 47.1%/22.3%; ablation 3.0–4.2 pts). | Phase 12 / 22 |
| D64-11 | Minor — "100% ready" (§6) overstates (money fields still carry 6,447–11,363 missing values; P2-8). Qualify to the key fields. | Phase 12 / 22 |
| D64-12 | Minor — calibration absent from the project; audit adds it (§13) — XGB best-calibrated (ECE 0.0133), kept LGBM 0.0271 with middle-bin BUY over-confidence. Fold log-loss/Brier/ECE + a reliability diagram into the final notebook/report. | Phase 12 |
| D64-13 | Minor — demo 2/3 presented as representative (§9); corrected demo rows differ (BR/CA) and the Wilson CI is [0.21, 0.94]. Rewrite §9 from the corrected demo; label it an anecdote. | Phase 12 / 22 |
| D64-14 | Minor — "25 countries" framing (§§1/3/6); clean set is 19 countries, never stated (P2-9). State the 19-country clean set wherever 25 appears. | Phase 12 / 22 |
| D64-15 | Info — BUY-label mixture concern (Phase 4 §3.6) does NOT materialise for the US as coded (100% code P; §4.2/§11). Correct the Phase 4 record; the remaining mixture question is non-US codes (PH code A, 413 BUY rows) — decode them. | Phase 12 |
| D64-16 | Info — "mild overfit" verdict (§8): corrected train–CV gap 0.0764 is inside the 0.10 rule, train–test 0.0988 sits just under it; LR/RF CV below the 0.80 underfit check. Restate the verdict with corrected numbers. | Phase 12 / 22 |
| D64-17 | Info — Belgium (n=100) below chance (0.44) for both GBDTs. Report or drop from per-country claims; do not silently average it in. | Phase 12 |
| D64-18 | Info — no returns/profit/advice/unlawful-detection wording found in REPORT.md or README.md (positive finding, §2.2). Add an explicit not-investment-advice disclaimer anyway, because the BUY/SELL label names collide with trading language. | Phase 22 |
| OI-19 | Carried: investigate Japan (0.5848) and Brazil (below baseline) — test whether JP's missing price/share fields or BR's reporting lag explain the weakness; consider per-country models or scoping the headline (Phase 5+6 open item 3; REPORT.md §10 item 6). | Phase 12 |
| OI-20 | Carried: LightGBM regularisation sensitivity (subsample/bagging, fewer leaves) given the widened train–test gap (Phase 5+6 open item 4; C64-4). | Phase 12 |
| OI-21 | Carried: repeated-seed ablations (3–5 seeds) for cluster/lag/country/price-value before any feature is dropped, and a repeated-split stability check for LightGBM, whose seed stability is vacuous as run (Phase 5+6 open item 5; C64-7/C64-11). | Phase 12 |
| OI-22 | Carried: adopt or report the embargo-gap variant (Phase 5+6 open item 7; C64-12); licence attribution line "Dataset: PandorLabs, Global Insider Trading Filings, CC BY 4.0 (pandorlabs.com)" in the final paper (Phase 4 open item 8); README licence line (P2-5). | Phase 12 / 22 |
| OI-23 | Carried: Zhao arXiv ID/year discrepancy; starter.ipynb code read; GitHub repo verification (Phase 4 open items 2/3/9). | Phase 12 / 22 |
| OI-24 | Carried: returns/market-data evaluation arm (Phase 4 open item 11; §15 item 9) — the blocking dependency for any economic claim; sequence-model comparator (REPORT.md §10 item 5; §15 item 3). | Phase 12 |

## 17. Overreaching sentences in REPORT.md — quoted verbatim with section numbers

Method: every sentence below was read in the on-disk `github/REPORT.md` and is quoted
exactly; the "why it overreaches" column cites the phase record that disproves or
qualifies it. README.md repeats seven of these (listed in the short table after
O-31, not double-counted). **31 sentences.**

**Positive finding first:** no returns, profit, "profitable trades", "trading
signal", investment-advice, "detects unlawful insider trading", or "predicts what
insiders will do" wording appears anywhere in REPORT.md or README.md — the Phase 4
banned claims 7–10 are absent from the report. The overreach is concentrated in the
headline numbers, the past-only wording, the §7.5 table, and the unscoped 90%
ceiling — not in financial advice the report never gives.

| # | REPORT.md location | Verbatim sentence | Why it overreaches | Corrected wording |
|---|---|---|---|---|
| O-1 | §1 Title | "Predicting the direction of an insider trade — purchase or sale — from 137,513 filings across 25 countries, using only information available at filing time." | Two faults: the modelled set is 19 countries, not 25 (P2-9); and "only information available at filing time" is false for the cluster features as implemented — same-timestamp filings were counted as "prior" (C-01). | "Classifying the direction of an already-filed insider trade — purchase or sale — from 137,513 filings across 25 countries (72,916 cleaned filings, 19 countries), using filing-time fields and strictly-earlier issuer-cluster features." |
| O-2 | §2 Abstract | "Honest headline result: XGBoost test accuracy = 0.8419 (ROC-AUC 0.9371, precision 0.8219, recall 0.8733, F1 0.8468)." | The headline is the same-batch-inflated number (Phase 5+6 §2.2): the corrected headline is LightGBM 0.7935 (ROC-AUC 0.8998, F1 0.8115). "Honest headline" attached to the inflated number is the report's central error. | "Corrected headline result: LightGBM test accuracy = 0.7935 (Wilson 95% CI 0.789–0.798; ROC-AUC 0.8998, precision 0.7471, recall 0.8880, F1 0.8115); XGBoost is statistically tied at 0.7919. The originally published 0.8419 (XGBoost) is disclosed as inflated by same-timestamp batch filings." |
| O-3 | §2 Abstract | "That is a useful result, but 90% was not honestly reachable on this target: insider direction is noisy, and the model beats the majority baseline (0.4996) by about 34 points and the per-country majority baseline (0.7060) by about 14 points." | Three faults: "90% was not honestly reachable on this target" is unscoped (Phase 4 banned claim 13 — scoped: with these features on this 90-day sample); the margins are the inflated ones — corrected: 29.4 points over majority, 8.75 over per-country majority. | "That is a useful result, but 90% was not honestly reachable with these filing-time features on this 90-day sample: insider direction is noisy, and the model beats the majority baseline (0.4996) by about 29 points and the per-country majority baseline (0.7060) by about 9 points." |
| O-4 | §2 Abstract | "The new features are reporting lag (days between transaction and filing) and 7/30-day cluster features built only from filings published earlier than the current filing, so no future information leaks in." | "Built only from filings published earlier" is false as implemented (C-01: 61.7% of `prior7_buys` is same-timestamp), and "no future information leaks in" is an absolute the project cannot claim (Phase 4 banned claim 19; no embargo gap). | "The new features are reporting lag (days between transaction and filing) and 7/30-day cluster features built only from filings published strictly earlier than the current filing (strict `< t` bound), so no same-timestamp or future information enters them; no embargo gap was applied at the split boundary." |
| O-5 | §2 Abstract | "This is the first machine-learning model built on this dataset: the starter notebook shipped with it was descriptive only, with no model at all." | Stands only with the qualifier (Phase 4 §3.1): the dataset was published November 2026, so "first" is a first-mover fact, and the Kaggle Code-tab live check is still pending. As written it reads as an unqualified priority claim. | "This is the first machine-learning model built on this dataset (published November 2026): the starter notebook shipped with it was descriptive only, with no model at all." |
| O-6 | §3 Gap | "Insider filings are public, but the direction of the next filing is hard to predict." | "The next filing" frames the task as forecasting future filings; the model classifies trades that have already been filed (Phase 4 §3.2; §2.2 item 4). | "Insider filings are public, but the direction of a filed trade is hard to recover from filing-time fields alone." |
| O-7 | §3 Gap | "By the time a filing is public, the trade is days or weeks old — so any signal must come from the filing's own fields and from what earlier filings by the same issuer already showed." | "What earlier filings … already showed" repeats the past-only description of the cluster features, which counted same-timestamp filings as prior (C-01). | "By the time a filing is public, the trade is days or weeks old — so any signal must come from the filing's own fields and from what strictly-earlier filings by the same issuer already showed." |
| O-8 | §3 Gap | "The real question this project measures is: once the leaks are removed, how much of the direction can past-only signals — reporting lag and recent cluster activity — actually predict?" | "Past-only signals" — the cluster features were not past-only as implemented (C-01); and reporting lag is worth ~0 in ablation (Phase 5+6 §4), so naming it first among the signals overstates its role. | "The real question this project measures is: once the leaks are removed, how much of the direction can strictly-earlier signals — recent cluster activity and the trade's own size and timing — actually predict?" |
| O-9 | §4 Innovation 1 | "First model on this dataset. The starter notebook that ships with the data is descriptive only — counts, shares and plots, no model. This is the first classifier trained and honestly evaluated on these filings." | "Honestly evaluated" is false for the published evaluation: the headline was same-batch-inflated and the winner was selected on the test set (C64-2). The "first" half stands with the O-5 qualifier. | "First model on this dataset (published November 2026). The starter notebook that ships with the data is descriptive only — counts, shares and plots, no model. This is the first classifier trained on these filings, evaluated on a time split with strictly-earlier cluster features." |
| O-10 | §4 Innovation 3 | "Past-only cluster features. For each filing, the project counts what the same issuer did in the 7 and 30 days before it — prior filings, prior buys, prior distinct insiders — using only filings published earlier than the current one. The strongest feature in the final model is `prior7_buys` (importance 0.1419): recent buying by the same issuer predicts more buying." | Two faults: "using only filings published earlier" is false as implemented (C-01); and `prior7_buys` at 0.1419 is the *inflated* importance — on corrected features it falls to 7th (Phase 3 §4) and its honest value is the 3.0–4.2-point ablation, not the gain share. | "Strictly-earlier cluster features. For each filing, the project counts what the same issuer did in the 7 and 30 days before it — prior filings, prior buys, prior distinct insiders — using only filings published strictly earlier than the current one. The cluster features are worth 3.0–4.2 points of test accuracy (ablation); on the original features their importance was inflated by same-timestamp batch filings." |
| O-11 | §5 Methodology step 7 | "All cluster features use only earlier filings." | False as implemented (C-01). The sentence is the methodology's statement of the central defect. | "All cluster features use only strictly-earlier filings (filed_dt < t)." |
| O-12 | §6 Dataset table | "72,916 rows, BUY 47.05% / SELL 52.95%, 0 missing values in the key fields, 0 duplicates — 100% ready" | "100% ready" overstates: money fields still carry 6,447–11,363 missing values each (Phase 2 P2-8), handled by median imputation. True only for the five key fields. | "72,916 rows, BUY 47.05% / SELL 52.95%, 0 missing values in the five key fields, 0 duplicates — ready for modelling with median imputation for the money fields." |
| O-13 | §7.1 Model comparison | "Best model by test accuracy: XGBoost." | Wrong after correction: best on test is LightGBM (0.7935 vs 0.7919), and the difference is not significant (McNemar p = 0.28; CV ranks XGBoost first). | "Highest test point estimate: LightGBM (0.7935), statistically tied with XGBoost (0.7919; McNemar p = 0.28); XGBoost leads on CV (0.8177 vs 0.8159)." |
| O-14 | §7.1 Model comparison | "It beats the majority baseline by 0.3423 accuracy points, the per-country majority baseline by 0.1359, Logistic Regression by 0.0319 and LightGBM by 0.0023." | All four margins are the inflated ones. Corrected LightGBM: +0.2939 over majority, +0.0875 over per-country majority, +0.0329 over LogReg, +0.0016 over XGBoost. | "It beats the majority baseline by 0.2939 accuracy points, the per-country majority baseline by 0.0875, Logistic Regression by 0.0329 and XGBoost by 0.0016 (not significant)." |
| O-15 | §7.1 Model comparison | "XGBoost is selected on test accuracy and ROC-AUC, the two headline metrics." | Selection by test accuracy is the Phase 5+6 check-1 FAIL (C64-2): the test set was spent on selection and on reporting. "Selected on test accuracy" must be disclosed as the defect, not stated as the method. | "LightGBM has the highest test point estimate; selection was by test accuracy in this version (no validation split — see §8), so the headline is reported with the winner's-curse bound of +0.01 points and the CV ranking alongside it." |
| O-16 | §7.2 Confusion matrix | "The model misses more sells than buys: 3,023 SELL filings are predicted as BUY (SELL recall 0.81), while 2,024 BUY filings are predicted as SELL (BUY recall 0.87)." | Stale counts from the inflated model. Corrected LightGBM: 4,802 SELL filings predicted as BUY (SELL recall 0.70), 1,790 BUY filings predicted as SELL (BUY recall 0.89). | "The model misses more sells than buys: 4,802 SELL filings are predicted as BUY (SELL recall 0.70), while 1,790 BUY filings are predicted as SELL (BUY recall 0.89)." |
| O-17 | §7.2 Confusion matrix | "Errors are roughly balanced, with no class collapsing." | False on the corrected matrix: 4,802 vs 1,790 is 2.68×, not roughly balanced (§3.1). The "no class collapsing" half stands. | "Errors are asymmetric — false BUYs (4,802) outnumber false SELLs (1,790) by 2.68× — with no class collapsing (SELL recall 0.70)." |
| O-18 | §7.3 Feature importance | "The three cluster features (`prior7_buys`, `prior7_count`, `prior7_insiders`) together carry 0.2549 of the importance: what the same issuer did in the previous 7 days is the strongest signal in the model." | The 0.2549 share is the inflated importance (same-batch signal). On corrected features `prior7_buys` falls to 7th and the top features are log_price/log_holding/holding_ratio/log_shares/lag_days (Phase 3 §4). | "The three cluster features together carried 0.2549 of the importance on the original features; on corrected (strictly-earlier) features the cluster signal is worth 3.0–4.2 points of test accuracy (ablation) and the top features are the trade's own size, timing and holding." |
| O-19 | §7.4 Cluster features | "57,271 rows (78.5%) have at least one prior filing by the same issuer in the previous 7 days, and 31,486 rows (43.2%) have at least one prior BUY." | As-implemented counts including same-timestamp filings. Strictly-earlier: 34,358 rows (47.1%) and 16,243 rows (22.3%) (Phase 2 §7). | "34,358 rows (47.1%) have at least one strictly-earlier filing by the same issuer in the previous 7 days, and 16,243 rows (22.3%) have at least one strictly-earlier prior BUY." |
| O-20 | §7.5 Group means | "BUY filings are smaller in price and value, slightly larger in share count, and reported later (mean lag 24.7 days vs 16.0 days)." | Computed on the pre-cleaning set, not the clean set the table labels (P2-2): clean-set lag difference is +2.17 days (9.97 vs 7.80), not +8.70. The directional statements survive; the lag magnitude is 4× overstated. | "BUY filings are smaller in price and value, slightly larger in share count, and reported later (mean lag 10.0 days vs 7.8 days on the clean set)." |
| O-21 | §7.5 Group means | "No single feature separates the classes — the strongest single correlation with BUY is only −0.077 (log value) — which is why the model needs the full feature set." | Wrong on the clean set: the strongest correlation is log_shares at +0.055, and log_value's correlation halves to −0.042 (Phase 2 §8). | "No single feature separates the classes — the strongest single correlation with BUY is only +0.055 (log shares) on the clean set — which is why the model needs the full feature set." |
| O-22 | §8 Validation | "The model trains above its test score (0.9011 vs 0.8419), so it does memorise some training patterns, but the CV–test gap is small (0.0270) and the CV folds (0.8551–0.8836) agree with the test score, so the model still generalises to later filings." | All numbers are the inflated version's. Corrected LightGBM: train 0.8923 vs test 0.7935, CV–test gap 0.0224, CV folds 0.8324/0.7989/0.8162. | "The model trains above its test score (0.8923 vs 0.7935), so it does memorise some training patterns, but the CV–test gap is small (0.0224) and the CV folds (0.7989–0.8324) agree with the test score, so the model still generalises to later filings." |
| O-23 | §8 Validation | "Neither model is underfit: all four classifiers clear 0.81 test accuracy, and the gap between the best and worst classifier is only 0.0319." | False after correction: best is 0.7935, worst (RF) 0.7525, gap 0.0410 — no classifier clears 0.81, and LR/RF CV (0.7819/0.7771) is below the project's own 0.80 underfit check. | "Neither GBDT is underfit by the project's 0.80 CV check (CV 0.8159/0.8177); Logistic Regression and RandomForest fall below it (CV 0.7819/0.7771). No classifier clears 0.81 test accuracy (best 0.7935, worst 0.7525, gap 0.0410)." |
| O-24 | §8 Validation | "Test accuracy 0.8419 means the model gets about 5 in 6 filings right and misses about 1 in 6." | Stale headline. Corrected 0.7935 means about 4 in 5 right and about 1 in 5 missed. | "Test accuracy 0.7935 means the model gets about 4 in 5 filings right and misses about 1 in 5." |
| O-25 | §8 Validation | "XGBoost beats the per-country baseline by 13.6 points — the country-aware baseline is already strong, so the extra 13.6 points are the real signal in reporting lag and cluster activity." | Two faults: the margin is 8.75 points corrected, not 13.6; and "the real signal in reporting lag and cluster activity" wrongly credits lag, which is worth ~0 in ablation (Phase 5+6 §4) — the signal is clusters + price/value. | "LightGBM beats the per-country baseline by 8.8 points — the country-aware baseline is already strong, so the extra 8.8 points are the real signal in strictly-earlier cluster activity and the trade's own size." |
| O-26 | §8 Validation | "No model in the comparison comes close to 0.90 on the test set (best 0.8419, second 0.8396), and the CV scores agree (best CV 0.8689)." | Stale numbers. Corrected: best 0.7935, second 0.7919, best CV 0.8177 (XGBoost). | "No model in the comparison comes close to 0.90 on the test set (best 0.7935, second 0.7919), and the CV scores agree (best CV 0.8177)." |
| O-27 | §8 Validation | "Reaching 0.90 would need the leaked fields — `acquired_disposed` or `transaction_code` — which encode the answer." | Unscoped universal (Phase 4 banned claim 13): reaching 0.90 with *these* features on *this* sample would need the leaks; longer history, insider-level history and market data (REPORT.md §10 items 1–3) might move it. | "Reaching 0.90 with these filing-time features on this 90-day sample would need the leaked fields — `acquired_disposed` or `transaction_code` — which encode the answer; longer history, insider-level history and market data might move it." |
| O-28 | §9 Demo | "The best model (XGBoost, test accuracy 0.8419) predicts the first 3 test filings in chronological order, with the true direction and the predicted BUY probability next to each:" | Stale model and number, and the demo rows change in the corrected notebook (BR HAGA S.A. / CA Etruscus Resources ×2, Phase 3 §4). | "The best model (LightGBM, test accuracy 0.7935) predicts the first 3 test filings in chronological order, with the true direction and the predicted BUY probability next to each:" |
| O-29 | §9 Demo | "The demo is representative, not cherry-picked: 2 of 3 correct sits close to the full-test accuracy of 0.8419." | 2/3 = 0.667 sits 17.5 points below 0.8419 (12.7 below the corrected 0.7935), and the Wilson 95% CI on 2/3 is [0.21, 0.94] — n=3 cannot sit "close" to anything in a measurable sense. | "The demo is illustrative only, not cherry-picked: 2 of 3 correct (Wilson 95% CI 0.21–0.94) on three filings; the full-test accuracy is 0.7935." |
| O-30 | §9 Demo | "The honest summary stands: a useful improvement over the baselines, a model that still misses about 1 in 6 filings, and a first model on this dataset whose ceiling is set by the noise in insider motives, not by tuning." | Three faults: "misses about 1 in 6" is stale (corrected: about 1 in 5); "first model on this dataset" needs the O-5 qualifier; "ceiling is set by the noise in insider motives, not by tuning" attributes the ceiling to an unmeasured cause — the ablations show no feature group closes the gap, but motive-noise was never measured against capacity, history length or market data. | "The honest summary stands: a useful improvement over the baselines, a model that still misses about 1 in 5 filings, and a first model on this dataset (published November 2026) whose ceiling on these features and this sample is set by the information available at filing time, not by tuning." |
| O-31 | §10 Future Plan, item 4 | "Calibrate the probabilities. The model outputs probabilities (0.7012 on the one demo miss); calibration curves and a decision threshold tuned per country could cut the 3,023 SELL-as-BUY errors." | The 3,023 count is the inflated model's false-BUY count; corrected LightGBM has 4,802 false BUYs, and the demo miss it cites (0.7012, KR 오이솔루션) is not in the corrected demo at all (BR HAGA S.A., 0.7566). The proposal itself (per-country thresholds) is sound. | "Calibrate the probabilities. The model outputs probabilities (0.7566 on the one corrected-demo miss); calibration curves and a decision threshold tuned per country could cut the 4,802 SELL-as-BUY errors." |

**Count: 31 overreaching sentences quoted verbatim.** Of these, 7 are "past-only /
only earlier filings" sentences (O-1, O-4, O-7, O-8, O-10, O-11, plus O-9's
"honestly evaluated"), 9 are stale-headline / stale-number sentences (O-2, O-13,
O-14, O-16, O-22, O-23, O-24, O-26, O-28), 4 are the unscoped-90% cluster (O-3,
O-25, O-27, plus O-30's ceiling attribution), 2 are the §7.5 table sentences (O-20,
O-21), 2 are the demo-representativeness sentences (O-29, O-30), and the rest are
the "first model" qualifier (O-5, O-9), the forecast framing (O-6), "100% ready"
(O-12), test-selection-as-method (O-15), "roughly balanced" (O-17), the inflated
cluster story (O-18, O-19), and the stale future-plan count (O-31). The abstract
alone contains 4 (O-2, O-3, O-4, O-5). Every one needs rewriting in Phase 12/22 —
O-2 in particular cannot be fixed by deleting a word, because the report's headline
number itself is the inflated one, and O-4/O-10/O-11 cannot be fixed by adding
"strictly" alone, because the published importance and counts behind them are the
inflated version's.

README.md repeats (not double-counted — same claims, same corrections apply):
| README.md location | Sentence |
|---|---|
| "Honest result" | "XGBoost test accuracy = 0.8419 (ROC-AUC 0.9371, precision 0.8219, recall 0.8733, F1 0.8468) on 31,930 held-out filings from October–November 2026." |
| "Honest result" | "90% was **not** honestly reachable on this target: insider direction is noisy, and the model beats the majority baseline (0.4996) by about 34 points and the per-country majority baseline (0.7060) by about 14 points." |
| "Honest result" (leakage paragraph) | "The new features are reporting lag (days between transaction and filing) and 7/30-day cluster features built only from filings published earlier than the current filing, so no future information leaks in." |
| "Honest result" (leakage paragraph) | "The strongest single feature is `prior7_buys` (importance 0.1419): recent buying by the same issuer predicts more buying." |
| "Honest result" (CV paragraph) | "The train–test gap is 0.0592 and the CV–test gap is 0.0270, so the verdict is **mild overfit**." |
| "Final prediction demo" | "Demo: **2 of 3 correct** — in line with the full-test accuracy of 0.8419, so the demo is representative, not cherry-picked." |
| "Figures" (confusion-matrix caption) | "Confusion matrix — 12,930 true SELL and 13,953 true BUY correctly predicted; 3,023 SELL filings predicted as BUY, 2,024 BUY filings missed as SELL." |
| "Figures" (feature-importance caption) | "XGBoost feature importance — recent buying by the same issuer (`prior7_buys`, 0.1419) leads." |

## 18. Phase 9+10 issue list (new in this phase)

| # | Severity | Issue |
|---|---|---|
| D64-1 | Major | REPORT.md headlines the inflated 0.8419 / XGBoost-best (§§2/7/8/9 + README); corrected headline is LightGBM 0.7935 (macro-F1 0.7917), XGBoost tied at 0.7919 (McNemar p = 0.28). |
| D64-2 | Major | "Past-only / only earlier filings / no future information leaks in" false as implemented (§§2/4/5 + README; C-01/P2-1) — 61.7% of `prior7_buys` was same-timestamp. |
| D64-3 | Major | REPORT.md §7.5 clean-set table wrong (lag +8.70 vs +2.17 days; strongest correlation −0.077 log_value vs +0.055 log_shares) — computed on the pre-cleaning set (P2-2). |
| D64-4 | Major | Per-country unevenness unreported: US 0.9271 vs JP 0.5848; model below the per-country majority baseline in Brazil (−1.85 pts) and barely above it in the UK (+0.58 pts); SELL recall 0.061 in GB, 0.235 in JP; BE below chance (0.44, n=100). |
| D64-5 | Major | Selection is by test accuracy; there is no validation split (C64-2 carried; quantified in §14 — CV-selection would crown XGBoost at 0.7919, a 0.16-point difference; winner's curse +0.01 points). |
| D64-6 | Major | Lag-tercile collapse unreported (new in this phase): high-lag third of test at 0.6654 with SELL recall 0.430 (vs 0.8962 / 0.854 on fast filings); within Korea 0.9448 → 0.6507. The headline is propped up by fast-filed rows. |
| D64-7 | Minor | "90% was not honestly reachable" unscoped (§§2/8) — needs "with these filing-time features on this 90-day sample" (Phase 4 banned claim 13). |
| D64-8 | Minor | "First model on this dataset" lacks the dataset-date qualifier (§§2/4/9); Kaggle Code-tab live-browser check still pending (Phase 4 open item 1). |
| D64-9 | Minor | §7.2 "roughly balanced" errors wrong on the corrected matrix (4,802 vs 1,790, 2.68×). |
| D64-10 | Minor | §7.3/§7.4 cluster-importance story is the inflated version (0.2549 share, `prior7_buys` 0.1419, 78.5%/43.2%); corrected: `prior7_buys` 7th, strictly-earlier 47.1%/22.3%, ablation 3.0–4.2 pts. |
| D64-11 | Minor | "100% ready" (§6) overstates — money fields still carry 6,447–11,363 missing values each (P2-8). |
| D64-12 | Minor | No calibration in the project; audit adds it (§13) — XGBoost best-calibrated (ECE 0.0133) while the kept LightGBM is second (0.0271) and over-confident toward BUY by ~5 points in the middle bins. |
| D64-13 | Minor | Demo 2/3 presented as representative (§9); corrected demo rows differ (BR/CA) and the Wilson CI is [0.21, 0.94]. |
| D64-14 | Minor | "25 countries" framing (§§1/3/6); clean set is 19 countries, never stated (P2-9). |
| D64-15 | Info | BUY-label mixture concern (Phase 4 §3.6) does NOT materialise for the US as coded — every US BUY row is code P (4,906 raw / 4,774 clean / 1,766 test); codes A/M/F/J in the US are all OTHER. Residual: non-US codes undecoded (PH code A, 413 BUY rows). |
| D64-16 | Info | "Mild overfit" verdict (§8): corrected train–CV gap 0.0764 is inside the 0.10 rule, train–test 0.0988 sits just under it; LR/RF CV below the 0.80 underfit check. |
| D64-17 | Info | Belgium (n=100) below chance (0.44) for both GBDTs — small-n, report or drop from per-country claims. |
| D64-18 | Info | No returns/profit/advice/unlawful-detection wording found in REPORT.md or README.md (positive finding, §2.2) — add an explicit not-investment-advice disclaimer anyway, because BUY/SELL label names collide with trading language. |

**Counts: Critical 0, Major 6 (D64-1–D64-6), Minor 8 (D64-7–D64-14), Info 4 (D64-15–D64-18).**

---
*Phases 9+10 complete. Every new number above traces to `phase9_10_results.json`
(script `phase9_10_analysis.py`, log `phase9_10_analysis.log`) or to the cited phase
record; the corrected LightGBM confusion matrix in §3.1 was verified against the
Phase 3 corrected run (assert passed in the script), the corrected XGBoost/LR/RF
matrices and the original XGBoost matrix likewise; test-side covariates (country,
lag, transaction_code) were recomputed from the cached CSV with alignment 1.0000
against the stored `y_test_corr`. No notebook was re-executed; no model was refit;
no original file was modified. One correction to the audit's own record: Phase 4
§3.6's US BUY mixture concern (grants/exercises) does not materialise in the
modelled data as coded — every US BUY row carries code P (D64-15).*
