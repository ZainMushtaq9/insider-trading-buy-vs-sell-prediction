# Insider Trading: BUY vs SELL Prediction from Global Filings — Corrected Report

## Phase 12 correction of the published report (8 December 2026)

This document is the corrected version of `github/REPORT.md` for Project 64
(Insider Trading: BUY vs SELL Prediction from Global Filings). It replaces the
published headline, the "past-only" wording, the §7.5 table, the model-selection
procedure and the demo with the corrected values from the final notebook
`working/64/final/64-final.ipynb` (47 code cells, 0 markdown cells, 0 comments,
0 docstrings; executed end to end on 8 December 2026 in 546.6 seconds, 0 errors).
Every number in this report comes from that notebook's stored outputs, from
`final/results_summary.csv` (regenerated in-notebook with provenance labels), or
from an audit refit that is labelled as such. The originally published report
remains untouched on disk; nothing in this document was submitted to Kaggle or
GitHub, and no manuscript has been submitted anywhere.

**Licence: CC BY 4.0. Credit: PandorLabs (pandorlabs.com).**
Dataset: kaggle.com/datasets/pandorlabs/global-insider-trading-filings.

## 1. Title

**Classifying the Direction of Already-Filed Insider Trades: A Gradient-Boosting
Benchmark with a Same-Batch Audit on the PandorLabs Global Insider Trading
Filings, 13 August–10 November 2026**

Classifying the direction of an already-filed insider trade — purchase or sale —
from 137,513 filings across 25 countries (72,916 cleaned filings, 19 countries),
using filing-time fields and strictly-earlier issuer-cluster features.

## 2. Abstract

This project classifies whether an already-filed insider trade is a BUY or a
SELL, from filings collected across 25 countries over 90 days (13 August –
10 November 2026). The raw data contain 137,513 filings and 29 columns. After
removing non-directional filings and unusable dates, the clean set is 72,916
filings (BUY 47.05%, SELL 52.95%), covering 19 countries, not 25: Austria,
Australia and Bulgaria lose all rows to unparseable transaction dates, and
Switzerland and the Netherlands lose all rows to missing `filed_at`. Four
classifiers were trained on a time-based split — train on filings from before
1 October 2026 (40,986 rows), test on filings from 1 October onwards
(31,930 rows) — and scored against a majority baseline and a per-country
majority baseline.

**Corrected headline result: LightGBM test macro-F1 = 0.7917 (bootstrap 95% CI
0.7874–0.7960, n = 31,930); test accuracy = 0.7935 (Wilson 95% CI 0.7891–0.7980);
ROC-AUC 0.8998 (bootstrap 95% CI 0.8965–0.9030); per-class F1 0.77 (SELL) –
0.81 (BUY). XGBoost is statistically tied at test accuracy 0.7919 (McNemar
p = 0.28) and leads on cross-validation (0.8177 vs 0.8159). The originally
published 0.8419 (XGBoost) is disclosed as inflated by same-timestamp batch
filings.** That is a useful result, but 90% was not honestly reachable with these
filing-time features on this 90-day sample: insider direction is noisy, and the
model beats the majority baseline (0.4996) by about 29 points and the
per-country majority baseline (0.7060) by about 9 points. This is a binary
classification task; accuracy, precision, recall, F1 and ROC-AUC are the metrics,
and no regression metric is reported anywhere in this project.

Two fields that look like perfect predictors were proven to leak the target and
were excluded before any modelling: `acquired_disposed` (A → 99.8% BUY,
D → 99.98% SELL) and `transaction_code` (US code P is BUY-only, S is SELL-only,
and several country codes are single-direction). The new features are reporting
lag (days between transaction and filing) and 7/30-day cluster features built only
from filings published strictly earlier than the current filing (strict `< t`
bound), so no same-timestamp or future information enters them. No embargo gap
was applied at the split boundary in the main run; the validation redesign in
§8.2 applies a 7-day embargo gap at both boundaries.

This is the first machine-learning model built on this dataset (published
November 2026): the starter notebook shipped with it was descriptive only, with
no model at all. That "first" is a first-mover fact, established by web search
on 8 December 2026, which found exactly one Kaggle notebook on this dataset —
this project itself; a live check of the dataset's Code tab was not possible
from this environment, so the claim stands as "first as far as search can
establish" (§8.6).

The headline averages over a 34-point per-country spread (US 0.9271 vs Japan
0.5848); the model is below the per-country majority baseline in Brazil
(−1.85 points), Belgium (−13.0 points) and the Philippines (−0.37 points), and
barely above it in the UK (+0.58 points). SELL is the weak class (recall 0.699
against BUY recall 0.888; 4,802 false BUYs against 1,790 false SELLs). Accuracy
falls to 0.6654 on the slowest-reported third of test filings. Selection in this
version was by test accuracy (no validation split — see §8), so the headline is
reported with the winner's-curse bound of +0.01 points and the CV ranking
alongside it; the Phase 12 validation redesign (§8.2) re-crowns the best model
by validation macro-F1 (LightGBM regularised, 0.8053) and scores it once on the
locked test set (macro-F1 0.7855). The model classifies the direction of
already-filed trades rather than predicting future returns, so it says nothing
about whether any trade is profitable.

**Not investment advice.** The model classifies the direction of trades that
have already been filed. It says nothing about future returns or whether any
trade is profitable, and it cannot detect unlawful insider trading. The BUY/SELL
labels are the publisher's normalised `trade_type` field, not trading
recommendations.

## 3. Gap

Insider filings are public, but the direction of a filed trade is hard to
recover from filing-time fields alone. Three facts from the data frame the gap:

- **Direction varies wildly by country.** The BUY share among BUY+SELL filings
  is 18.2% in the US (26,895 filings) but 91.6% in the UK (2,972 filings),
  85.7% in the Philippines and 73.8% in South Korea. A single global model has
  to learn country-specific behaviour, and a naive global majority guess scores
  only 0.4996 on the test set.
- **Reporting is slow and uneven.** The median reporting lag is 3 days, but
  Brazil's median is 25 days and 5,159 filings arrived more than 90 days after
  the trade. By the time a filing is public, the trade is days or weeks old —
  so any signal must come from the filing's own fields and from what
  strictly-earlier filings by the same issuer already showed.
- **The obvious predictors are leaks, not signals.** `acquired_disposed` and
  `transaction_code` encode the direction almost perfectly (A → 99.8% BUY,
  D → 99.98% SELL), so a model that uses them scores near 100% and learns
  nothing. The real question this project measures is: once the leaks are
  removed, how much of the direction can strictly-earlier signals — recent
  cluster activity and the trade's own size and timing — actually predict?

## 4. Innovation

The project does four things that had not been done on this dataset before.
The scope of each claim is stated exactly; none of them is an algorithmic or
financial-economic novelty:

1. **First model on this dataset (published November 2026).** The starter
   notebook that ships with the data is descriptive only — counts, shares and
   plots, no model. This is the first classifier trained on these filings,
   evaluated on a time split with strictly-earlier cluster features.
2. **Leakage proofs, then exclusion.** Instead of assuming which fields are
   safe, the project cross-tabulates every candidate field against the target
   and reports the proofs: `acquired_disposed` (A 35,839 BUY / 71 SELL;
   D 6 BUY / 39,687 SELL) and `transaction_code` (1,124 distinct values, with
   the top codes single-direction) are excluded from modelling, and the
   exclusion is stated as a finding.
3. **Strictly-earlier cluster features.** For each filing, the project counts
   what the same issuer did in the 7 and 30 days before it — prior filings,
   prior buys, prior distinct insiders — using only filings published strictly
   earlier than the current one. The cluster features are worth 3.0–4.2 points
   of test accuracy (ablation, audit-computed, Phase 5+6: LightGBM −3.45,
   XGBoost −3.65, Logistic Regression −4.21, RandomForest −2.98 points when
   removed); on the original features their importance was inflated by
   same-timestamp batch filings. The cluster-buying idea itself is established
   (Cohen et al. 2012; Lakonishok & Lee 2001) and was suggested by the dataset
   publisher's own "Ideas" section; what is first is the implementation on
   this dataset, with the measured same-batch correction.
4. **A time-based split with honest baselines.** Train is filings before
   1 October 2026, test is filings from 1 October onwards — no shuffling, so
   no future information leaks into training. The model is scored against the
   majority baseline and a per-country majority baseline (0.7060), which is the
   honest comparator given how much direction varies by country. Time splits
   are established practice (Donoho 2004; Zhao 2025), not a novel design.

## 5. Methodology

All steps are in the final notebook, in order, with no markdown cells and no
comments — the code and its printed outputs are the record.

1. **Load and inspect.** Read `insider_filings_2026q3.csv` (137,513 rows,
   29 columns). Print shape, dtypes, head, missing values per column, exact
   duplicate rows, and the distribution of `trade_type`.
2. **Explore patterns.** Filings by country (25 countries; top 3 hold 69.38%),
   BUY share by country, filings by weekday and month, relationship and title
   distributions, currency distribution (21 currencies; price and value are in
   local currency, so raw values are not comparable across countries), top
   issuers and insiders, security titles.
3. **Check the money fields.** Distributions of price, value, shares and shares
   held after the trade; zeros, negatives and missing values; quantiles of
   positive values only.
4. **Check the dates.** Reporting lag (filed date minus transaction date):
   median 3 days, mean 33.38 days, 166 negative lags, 5,159 lags over 90 days,
   5,608 missing; median lag by country.
5. **Prove the leaks.** Cross-tabulate `acquired_disposed` and
   `transaction_code` against `trade_type`; both encode direction almost
   perfectly, so both are excluded from modelling.
6. **Clean.** Drop OTHER trade types (61,910 rows), drop missing `filed_at`
   (1,517 rows), drop unparseable or impossible transaction dates (1,170 rows):
   137,513 → 72,916 rows. Set price = 0 (794 rows in the clean set) and
   value = 0 (1,008 rows in the clean set) to missing; set negative shares held
   after the trade (59 rows) to missing. Confirm 0 duplicates and 0 missing
   values in the key fields. `holding_ratio` values above 2.0 are clipped to
   2.0 (1,220 rows, including infinite values from zero holdings).
7. **Engineer features.** 22 features: 17 numeric and 5 categorical. Numeric:
   log shares, log price, log value, log value relative to its country, log
   holding, holding ratio, reporting lag in days, filing weekday, transaction
   weekday, filing month, prior-7-day filing count, prior-7-day buys,
   prior-7-day distinct insiders, prior-30-day filing count, and three
   insider-role flags. Categorical: country, filing origin, relationship, top
   title, top security. All cluster features use only strictly-earlier filings
   (`filed_dt < t`); same-timestamp batch-mates are excluded.
8. **Split by time.** Train on filings before 2026-10-01 (40,986 rows, BUY
   share 0.4472); test on filings from 2026-10-01 onwards (31,930 rows, BUY
   share 0.5004). No shuffling. No embargo gap was applied at the split
   boundary in this run; the validation redesign (§8.2) applies a 7-day
   embargo gap at both boundaries.
9. **Baselines.** Majority class (SELL, the train majority) and per-country
   majority on the test set.
10. **Train.** The final notebook trains all four classifiers in-notebook on
    the same time-based split: XGBoost (300 trees, max depth 5, learning rate
    0.05, subsample 0.8, colsample_bytree 0.8, seed 42), Logistic Regression
    (L2, C=1.0, balanced), RandomForest (300 trees, depth 8,
    class_weight=balanced_subsample) and LightGBM (300 iterations, 31 leaves,
    learning rate 0.05, class_weight=balanced), each in a pipeline with median
    imputation, standard scaling for numeric features and one-hot encoding for
    categorical features, all fit on the training set only. (The original
    notebook trained only XGBoost in-notebook and hard-coded the other three
    rows into `results_summary.csv`; the final notebook retrains all four, so
    every row of the regenerated CSV is computed in-notebook.)
11. **Validate.** 3-fold TimeSeriesSplit cross-validation (accuracy and
    ROC-AUC) on the training set for every model; per-fold scores are printed
    in §8.1. The Phase 12 validation redesign (§8.2) adds a validation split
    out of train, 7-day embargo gaps, inner 3-fold TimeSeriesSplit CV with
    selection by validation macro-F1, a burn-in arm, event-level and lag arms,
    and three seeds.
12. **Evaluate and demo.** Test accuracy, precision, recall, F1 and ROC-AUC for
    every model and baseline; confusion matrix; classification report; LightGBM
    gain importance; SHAP and permutation importance (§7.3); calibration and
    per-country thresholds (§8.5); and a final check in which the best model
    predicts the first 3 test filings in chronological order (stable sort),
    with the true direction printed next to each prediction.

The notebook loads the data in this order: the Kaggle input mount
(`/kaggle/input/...`), then the file beside the notebook, then `data/`, then a
recursive glob. (The original REPORT §12 stated `data/` first; that was wrong.)
The figures are `savefig` outputs from the notebook; the original notebook
carried 0 inline images, and the final notebook displays the 11 figures inline
as well as saving them.

## 6. Dataset

| Item | Value |
|---|---|
| File | `insider_filings_2026q3.csv` — download from the Global Insider Trading Filings dataset (pandorlabs/global-insider-trading-filings) and place it in `data/` in this repo |
| Rows / columns | 137,513 rows, 29 columns |
| Coverage | 25 countries, 26 regulators; filings from 13 August to 10 November 2026 (90 days) |
| Licence | CC BY 4.0. Credit: PandorLabs (pandorlabs.com) |
| Columns | `country`, `exchange`, `venue`, `source`, `filed_at`, `transaction_date`, `issuer_name`, `issuer_id`, `symbol`, `isin`, `insider_name`, `insider_name_en`, `insider_title`, `relationship`, `is_director`, `is_officer`, `is_ten_percent_owner`, `trade_type`, `transaction_code`, `transaction_nature`, `acquired_disposed`, `security_title`, `shares`, `price`, `value`, `currency`, `shares_owned_after`, `accession`, `filing_url` |
| Trade types (raw) | BUY 35,845 (26.07%), SELL 39,758 (28.91%), OTHER 61,910 (45.02%) |
| Countries | 25 raw; **19 in the clean set** — AT/AU/BG lose all rows to unparseable transaction dates; CH/NL lose all rows to missing `filed_at`. US 52,766, CA 29,188, KR 13,455, HK 12,560, JP 7,633 — top 3 hold 69.38% of filings |
| Issuers / insiders | 12,974 unique issuers (2,498 with a single filing; 3,455 with 10+); 36,734 unique insiders |
| Relationships | officer 54,747; director 37,499; ten-percent owner 33,312; other 11,955 |
| Currencies | 21; USD 54,899, CAD 27,402, KRW 13,455; 8,143 rows with missing currency |
| Missing values | `filed_at` unparseable in 1,549 rows; `transaction_date` unparseable in 4,059 rows; `security_title` missing in 12,778 rows |
| Bad dates | 2,750 transaction dates before 2026-01-01; 14 after 2026-11-10; 166 transactions dated after their own filing |
| Duplicates | 0 exact duplicate rows |
| After cleaning | 72,916 rows, BUY 47.05% / SELL 52.95%, 0 missing values in the five key fields, 0 duplicates — ready for modelling with median imputation for the money fields (price missing in 11,358 clean rows, value in 11,363, shares in 6,447, shares held after in 9,039) |
| Time split | Train filed before 2026-10-01: 40,986 rows; test filed on/after 2026-10-01: 31,930 rows |
| Reporting lag | median 3 days, mean 33.38 days (long tail to 10,371 days); 12,072 same-day, 84,915 in 1–5 days, 23,297 in 6–30 days, 5,159 over 90 days |
| Filings by month | Aug 2026: 27,693; Sep 2026: 48,232; Oct 2026: 43,668; Nov 2026: 16,371 |

Direction varies sharply by country — the single most important structural fact in the data:

| Country | BUY+SELL filings | BUY share |
|---|---|---|
| US | 26,895 | 0.182 |
| KR | 10,547 | 0.738 |
| HK | 9,616 | 0.592 |
| CA | 6,928 | 0.642 |
| JP | 5,716 | 0.495 |
| IN | 3,338 | 0.570 |
| GB | 2,972 | 0.916 |
| CN | 2,308 | 0.529 |
| BR | 2,106 | 0.391 |
| FR | 1,230 | 0.675 |
| NO | 653 | 0.812 |
| ES | 534 | 0.669 |

Overall BUY share among BUY+SELL filings: 0.4741; majority class (SELL) share: 0.5259.

**Label definition (measured, not assumed).** The dataset page notes that US
BUY can include grants and option exercises. Measured in this sample, that
mixture is 0 rows as coded: every US BUY row carries `transaction_code` P
(4,906 raw / 4,774 clean / 1,766 test), and US codes A (8,068 raw), M (6,778),
F (6,619) and J (1,459) are all `trade_type` OTHER and are removed by the OTHER
drop. So US BUY *is* open-market purchase in this sample, as coded. The residual
mixture question is non-US codes (§7.8): the Philippines code A (413 BUY rows)
is undecoded — the file carries no codebook for it — and Korean and Chinese
codes are partly decoded there.

![BUY share by country](figures/fig01_buy_share_by_country.png)

Figure 1 — BUY share by country, top 12 countries by filings; n = 75,603
BUY+SELL rows; the red dashed line is the overall BUY share 0.4741; raw-file
basis is BUY+SELL only, OTHER rows excluded.

![Distribution of log price](figures/fig02_log_price.png)

Figure 2 — log1p(price) on the raw file, n = 103,217 non-missing prices; the
spike at bin 0 is prices of exactly 0 (10,967 rows), set to missing in cleaning.

![Distribution of log value](figures/fig03_log_value.png)

Figure 3 — log1p(value) on the raw file, n = 103,456 non-missing values; the
spike at bin 0 is values of exactly 0 (11,209 rows), set to missing in cleaning.

![Distribution of reporting lag](figures/fig04_reporting_lag.png)

Figure 4 — Reporting lag in days on the raw file, n = 131,905 non-missing lags
clipped to 0–90; median 3 days with a long tail past 90 days.

![Filings per week and BUY share over time](figures/fig05_weekly_trend.png)

Figure 5 — Weekly filings (bars) and BUY share (line) for BUY+SELL rows with
parseable `filed_at`; bars sum to 74,086, not 75,603, because 1,517 rows have
missing `filed_at` and are excluded; first and last bars are partial weeks.

## 7. Results

### 7.1 Model comparison (test set, 31,930 held-out filings)

| Model | Train Acc | CV Acc | CV ROC-AUC | Test Acc | Test Macro-F1 | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| Majority baseline | — | — | — | 0.4996 | 0.3332 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Per-country majority | — | — | — | 0.7060 | 0.7046 | 0.6818 | 0.7732 | 0.7246 | 0.7484 |
| Logistic Regression (L2, C=1.0, balanced) | 0.8060 | 0.7819 | 0.8765 | 0.7606 | 0.7565 | 0.7070 | 0.8908 | 0.7883 | 0.8670 |
| RandomForest (300 trees, depth 8) | 0.8133 | 0.7771 | 0.8805 | 0.7525 | 0.7430 | 0.6827 | 0.9442 | 0.7924 | 0.8667 |
| XGBoost (300 trees, depth 5, lr 0.05) | 0.8779 | 0.8177 | 0.9154 | 0.7919 | 0.7915 | 0.7675 | 0.8380 | 0.8012 | 0.8983 |
| **LightGBM (300 iters, 31 leaves)** | **0.8923** | **0.8159** | **0.9133** | **0.7935** | **0.7917** | **0.7471** | **0.8880** | **0.8115** | **0.8998** |

Highest test point estimate: LightGBM (0.7935), statistically tied with XGBoost
(0.7919; McNemar p = 0.28, discordant pairs 1,153 vs 1,101); XGBoost leads on CV
(0.8177 vs 0.8159). It beats the majority baseline by 0.2939 accuracy points,
the per-country majority baseline by 0.0875, Logistic Regression by 0.0329 and
XGBoost by 0.0016 (not significant). RandomForest has the highest recall
(0.9442) but the lowest precision among the four classifiers (0.6827).

LightGBM has the highest test point estimate; selection was by test accuracy in
this version (no validation split — see §8), so the headline is reported with
the winner's-curse bound of +0.01 points and the CV ranking alongside it. Under
CV selection the best model is XGBoost (0.8177 vs 0.8159). Under the Phase 12
validation redesign (§8.2), selection is by validation macro-F1 and the crown
goes to LightGBM regularised (validation macro-F1 0.8053).

**Confidence intervals (final notebook, cell 37; the audit's independent
2,000-resample computation agrees to 0.0001).** LightGBM test accuracy 0.7935,
Wilson 95% CI [0.7891, 0.7980]; macro-F1 0.7917, bootstrap 95% CI [0.7874,
0.7960] (1,000 resamples); ROC-AUC 0.8998, bootstrap 95% CI [0.8965, 0.9030].
XGBoost test accuracy 0.7919, Wilson [0.7874, 0.7963]; macro-F1 0.7915,
bootstrap [0.7871, 0.7958]. Logistic Regression test accuracy 0.7606, Wilson
[0.7559, 0.7653]; RandomForest 0.7525, Wilson [0.7478, 0.7572].

**Per-fold CV scores (3-fold TimeSeriesSplit on the training set only).**
XGBoost 0.8354 / 0.7911 / 0.8265 (mean 0.8177); LightGBM 0.8324 / 0.7989 /
0.8162 (mean 0.8159); Logistic Regression 0.7967 / 0.7670 / 0.7820 (mean
0.7819); RandomForest 0.8007 / 0.7603 / 0.7703 (mean 0.7771).

Provenance note: the final notebook trains all four classifiers in-notebook
on the same time-based split, and `results_summary.csv` is regenerated from it
with provenance labels, macro-F1 and Wilson intervals for every row. The
original notebook trained only XGBoost in-notebook and hard-coded the other
three rows; that provenance defect is fixed here.

**The originally published numbers, disclosed as inflated.** The published
run's XGBoost test accuracy 0.8419 (ROC-AUC 0.9371, F1 0.8468, CV 0.8689) is
inflated by same-timestamp batch filings: the cluster features counted filings
at the exact same `filed_dt` as "prior" — 61.7% of all `prior7_buys` counts
(77.4% in train) come from same-timestamp filings, and 43.5% of rows have a
same-timestamp prior filing by the same insider. Two independent routes confirm
the correction: the strict-`< t` rebuild gives XGBoost 0.7919 (−5.00 points)
and LightGBM 0.7935, and scoring the original-feature models on the 12,949
batch-free test rows gives XGBoost 0.7938 — within 0.2 points of the corrected
0.7919. The corrected models score the same on batch-free rows (deltas
≤ 0.6 points), so the fix works. 0.8419 is never presented in this report as
the honest result.

### 7.2 Confusion matrix and per-class report (LightGBM, test set)

|  | Predicted SELL | Predicted BUY |
|---|---|---|
| True SELL | 11,151 | 4,802 |
| True BUY | 1,790 | 14,187 |

| Class | Precision | Recall | F1 | F1 95% CI | Support |
|---|---|---|---|---|---|
| SELL | 0.86 | 0.70 | 0.77 | [0.766, 0.777] | 15,953 |
| BUY | 0.75 | 0.89 | 0.81 | [0.807, 0.816] | 15,977 |
| Macro avg | 0.80 | 0.79 | 0.79 | — | 31,930 |
| Weighted avg | 0.80 | 0.79 | 0.79 | — | 31,930 |

The model misses more sells than buys: 4,802 SELL filings are predicted as BUY
(SELL recall 0.70), while 1,790 BUY filings are predicted as SELL (BUY recall
0.89). Errors are asymmetric — false BUYs (4,802) outnumber false SELLs (1,790)
by 2.68× — with no class collapsing (SELL recall 0.70). Every corrected model
shows the same lean (false-BUY/false-SELL ratios 1.57×–7.86×; RandomForest is
nearly a "usually BUY" classifier at BUY recall 0.944 / SELL recall 0.561). The
choice between LightGBM and XGBoost is partly a choice about which error
asymmetry to accept: LightGBM buys higher BUY recall (0.888 vs 0.838) at the
cost of 746 more false BUYs; XGBoost buys higher SELL recall (0.746 vs 0.699)
at the cost of 798 more false SELLs. (The corrected BUY true-positive count is
14,187; an earlier audit write-up printed 13,953 for this cell, which is the
original-run XGBoost count — a copy error, corrected here.)

![Confusion matrix](figures/fig06_confusion_matrix.png)

Figure 6 — Confusion matrix for the corrected LightGBM model, test n = 31,930;
true SELL 11,151 correct / 4,802 predicted BUY; true BUY 1,790 predicted SELL
/ 14,187 correct; false BUYs outnumber false SELLs by 2.68×.

### 7.3 Feature importance (LightGBM, gain, top 15, corrected run)

| Feature | Importance |
|---|---|
| num__log_price | 1,320 |
| num__log_holding | 979 |
| num__holding_ratio | 819 |
| num__log_shares | 619 |
| num__lag_days | 546 |
| num__log_value_rel_country | 492 |
| num__prior7_buys | 479 |
| num__log_value | 438 |
| num__prior7_count | 392 |
| num__prior30_count | 375 |
| num__filed_dow | 278 |
| num__txn_dow | 179 |
| num__is_officer | 127 |
| num__is_director | 121 |
| cat__country_GB | 110 |

On corrected (strictly-earlier) features `prior7_buys` falls to 7th; the top
features are the trade's own size, timing and holding, not recent cluster
activity. The three cluster features together carried 0.2549 of the importance
on the original features; on corrected features the cluster signal is worth
3.0–4.2 points of test accuracy (ablation) and the top features are the trade's
own size, timing and holding. (The original run's gain table — `prior7_buys`
0.1419, `source_SEC EDGAR` 0.1152, `country_US` 0.0824, `prior7_count` 0.0581,
`prior7_insiders` 0.0549 — is the inflated ranking and is not repeated as the
current result.)

![LightGBM feature importance](figures/fig07_feature_importance.png)

Figure 7 — LightGBM gain importance, top 15 features, corrected run
(strictly-earlier cluster features), test n = 31,930; `prior7_buys` is 7th, not
1st as in the original same-batch run.

**SHAP and permutation importance (Phase 12, final notebook cells 45).**
Gain is not the only importance measure, and the three measures disagree in a
way the paper must report, not resolve by picking one. Mean absolute SHAP value
(TreeExplainer, LightGBM, 5,000-row test subsample) ranks the cluster features
first: `prior7_buys` 1.0492, `prior7_count` 0.9390, `country_US` 0.8768,
`log_price` 0.2599, `log_value_rel_country` 0.2442, `holding_ratio` 0.2124,
`prior30_count` 0.2015, `log_holding` 0.1963, `is_director` 0.1516,
`is_officer` 0.1494, `country_GB` 0.1340, `security_top_Class A Common Stock`
0.1266, `country_KR` 0.1230, `lag_days` 0.0878, `log_shares` 0.0846. Permutation
importance (test subsample n = 10,000, 5 repeats, mean accuracy drop) agrees
with SHAP at the top: LightGBM `prior7_buys` 0.1483 ± 0.0009, `prior7_count`
0.0692 ± 0.0021, `country_BE` 0.0588 ± 0.0025, `log_price` 0.0205 ± 0.0006;
XGBoost `prior7_buys` 0.1446 ± 0.0013, `prior7_count` 0.0415 ± 0.0021,
`country_BE` 0.0357 ± 0.0027. Two cautions: permutation importance on
correlated count features overstates the damage (shuffling `prior7_buys` creates
combinations the trees never saw in training — e.g. buys exceeding counts — so
the 14.8-point drop is not comparable to the retrain ablation), and the
`country_BE` permutation value is an artefact of the same kind (only 100
Belgian test rows; shuffling the one-hot column relabels random rows as
Belgian). The ablation — retraining without the cluster features, −3.45 points
for LightGBM, −2.98 to −4.21 across the four models — remains the honest
measure of the cluster signal. Per-country SHAP top 5 (same SHAP values, split
by country): US (n = 1,499): `prior7_count` 1.3537, `country_US` 1.1964,
`prior7_buys` 0.8783, `log_price` 0.4222, `prior30_count` 0.2898; JP
(n = 439): `prior7_count` 0.7150, `country_US` 0.7041, `prior7_buys` 0.6004,
`log_holding` 0.1758, `prior30_count` 0.1509.

![SHAP importance](figures/fig11_shap_importance.png)

Figure 11 — Mean absolute SHAP value, LightGBM, 5,000-row test subsample; SHAP
ranks the cluster features first (`prior7_buys` 1.0492, `prior7_count` 0.9390),
unlike gain importance (Figure 7), which ranks the trade's own size first; the
ablation (retrain without clusters, −3.5 points for LightGBM) remains the honest
measure of the cluster signal.

### 7.4 Cluster features (clean set, 72,916 rows, strictly-earlier)

| Feature | Mean | Std | Median | Max |
|---|---|---|---|---|
| prior7_count | 10.09 | 42.65 | 0.00 | 519 |
| prior7_buys | 2.35 | 16.71 | 0.00 | 352 |
| prior7_insiders | 1.12 | 2.03 | 1.00 | 30 |
| prior30_count | 23.50 | 77.99 | 3.00 | 920 |

34,358 rows (47.1%) have at least one strictly-earlier filing by the same
issuer in the previous 7 days, and 16,243 rows (22.3%) have at least one
strictly-earlier prior BUY. (The original implementation's counts — 57,271 rows
(78.5%) and 31,486 rows (43.2%), means 16.46/6.15/1.79/29.88 — include
same-timestamp filings and are not repeated as the current result.) The cluster
features are heavily skewed — a few issuers file hundreds of times — which is
why the model uses them through tree splits rather than as raw linear inputs.
Cluster features use only filings published strictly earlier than the current
filing (`filed_dt < t`); same-timestamp batch-mates are excluded. The sample
starts 13 August 2026 with no pre-August history, so the first weeks have
systematically thinner cluster features than the later weeks (§8.2, burn-in
arm; §13, X3).

### 7.5 Group means by direction (clean set)

| Feature | SELL mean | BUY mean | Difference (BUY − SELL) |
|---|---|---|---|
| log_price | 4.551 | 4.209 | −0.342 |
| log_value | 12.883 | 12.570 | −0.314 |
| log_shares | 8.792 | 9.163 | +0.372 |
| lag_days | 7.802 | 9.968 | +2.165 |

BUY filings are smaller in price and value, slightly larger in share count, and
reported later (mean lag 10.0 days vs 7.8 days on the clean set). No single
feature separates the classes — the strongest single correlation with BUY is
only +0.055 (log shares) on the clean set — which is why the model needs the
full feature set. (The published §7.5 table was computed on the pre-cleaning
set and labelled "(clean set)": its lag difference of +8.70 days and its
strongest correlation of −0.077 for log value are wrong on the clean set;
log_value's correlation halves to −0.042 there.)

### 7.6 Per-country test table (LightGBM, corrected run)

| Country | n | Accuracy | Wilson 95% CI | AUC | Macro-F1 | SELL recall | BUY recall | Majority | Delta vs majority |
|---|---|---|---|---|---|---|---|---|---|
| US | 9,746 | 0.9271 | [0.9218, 0.9321] | 0.9677 | 0.8771 | 0.9558 | 0.7978 | 0.8188 | +0.1084 |
| GB | 1,390 | 0.9108 | [0.8947, 0.9247] | 0.8189 | 0.5337 | 0.0606 | 1.0000 | 0.9050 | +0.0058 |
| ES | 210 | 0.8905 | [0.8410, 0.9259] | 0.6889 | 0.6218 | 0.2174 | 0.9733 | 0.8905 | 0.0000 |
| DE | 165 | 0.8667 | [0.8064, 0.9103] | 0.9235 | 0.8153 | 0.6512 | 0.9426 | 0.7394 | +0.1273 |
| IN | 716 | 0.8492 | [0.8211, 0.8735] | 0.9296 | 0.8410 | 0.7797 | 0.8953 | 0.6006 | +0.2486 |
| CA | 2,677 | 0.8465 | [0.8323, 0.8596] | 0.8940 | 0.7882 | 0.5945 | 0.9401 | 0.7292 | +0.1173 |
| FR | 658 | 0.8313 | [0.8008, 0.8580] | 0.8605 | 0.7968 | 0.6053 | 0.9512 | 0.6535 | +0.1778 |
| CN | 620 | 0.8306 | [0.7991, 0.8581] | 0.9001 | 0.8085 | 0.6441 | 0.9453 | 0.6194 | +0.2113 |
| PH | 271 | 0.8081 | [0.7571, 0.8506] | 0.8602 | 0.4822 | 0.0392 | 0.9864 | 0.8118 | −0.0037 |
| IT | 98 | 0.8061 | [0.7169, 0.8722] | 0.8221 | 0.7170 | 0.5000 | 0.9054 | 0.7551 | +0.0510 |
| DK | 68 | 0.7941 | [0.6836, 0.8732] | 0.8686 | 0.7821 | 0.7778 | 0.8261 | 0.6618 | +0.1324 |
| NO | 265 | 0.7887 | [0.7356, 0.8335] | 0.7369 | 0.5391 | 0.1148 | 0.9902 | 0.7698 | +0.0189 |
| FI | 166 | 0.7771 | [0.7079, 0.8337] | 0.5415 | 0.5846 | 0.2105 | 0.9453 | 0.7711 | +0.0060 |
| KR | 5,780 | 0.7135 | [0.7017, 0.7250] | 0.8016 | 0.6175 | 0.3266 | 0.9000 | 0.6747 | +0.0388 |
| PL | 47 | 0.7021 | [0.5602, 0.8135] | 0.6100 | 0.6278 | 0.3158 | 0.9643 | 0.5957 | +0.1064 |
| HK | 4,955 | 0.7007 | [0.6878, 0.7133] | 0.7938 | 0.6667 | 0.4817 | 0.8443 | 0.6040 | +0.0967 |
| BR | 1,243 | 0.6404 | [0.6133, 0.6666] | 0.6414 | 0.6062 | 0.7094 | 0.5071 | 0.6589 | −0.0185 |
| JP | 2,755 | 0.5848 | [0.5662, 0.6030] | 0.6404 | 0.5247 | 0.2351 | 0.9178 | 0.5122 | +0.0726 |
| BE | 100 | 0.4400 | [0.3467, 0.5377] | 0.4696 | 0.4212 | 0.2281 | 0.7209 | 0.5700 | −0.1300 |

The headline averages over a 34-point per-country spread (US 0.9271 vs Japan
0.5848); the model is below the per-country majority baseline in Brazil
(−1.85 points), Belgium (−13.0 points) and the Philippines (−0.37 points), and
barely above it in the UK (+0.58 points), Finland (+0.60 points) and Spain
(0.00 points). The UK looks strong at 0.9108 but its SELL recall is 0.061 (8 of
132 SELLs found) and its macro-F1 is 0.53 — the model calls essentially every UK
filing a BUY, which scores 0.9050 by itself. The same majority-tracking pattern
appears in Spain (AUC 0.6889, SELL recall 0.2174), Finland (AUC 0.5415, SELL
recall 0.2105), Norway (SELL recall 0.1148) and the Philippines (SELL recall
0.0392). Accuracy without the per-class table is misleading in these countries,
which is why macro-F1 leads the headline (§2) and ROC-AUC never leads: the UK
has AUC 0.8189 with SELL recall 0.061. Belgium (n = 100) is below chance for
both GBDTs (0.44; Wilson interval [0.35, 0.54] includes 0.50). The headline
margin over the per-country majority baseline (+8.75 points overall) is +24.9
points in India, +10.8 in the US, +0.6 in the UK and −1.9 in Brazil. Country is
not a covariate here; it is the structure: BUY share runs 0.182 (US) to 0.916
(GB), and there are effectively 19 country-models sharing one threshold — and
the threshold is wrong for most of them (§8.5).

![Per-country accuracy](figures/fig09_per_country.png)

Figure 9 — Per-country test accuracy (LightGBM) vs per-country majority
baseline, test n = 31,930; Belgium (0.44) and Brazil (0.64) sit below their
baselines; the UK (0.91) barely beats its baseline.

### 7.7 Reporting-lag terciles (LightGBM, corrected run)

| Tercile | Lag | n | Accuracy | Wilson 95% CI | SELL recall | BUY recall |
|---|---|---|---|---|---|---|
| Low | 0–1 days | 8,797 | 0.8962 | [0.8897, 0.9024] | 0.8538 | 0.9361 |
| Mid | 2–4 days | 10,616 | 0.8596 | [0.8528, 0.8660] | 0.8377 | 0.8891 |
| High | 5–90 days | 12,517 | 0.6654 | [0.6571, 0.6736] | 0.4297 | 0.8557 |

Headline excluding the slowest third (lag ≤ 4 days): n = 19,413, accuracy
0.8762. Filings lagged over 30 days: n = 3,472, accuracy 0.6256. The model is
a 0.88 model on filings reported within 4 days and a 0.67 model on the
slowest-reported third; lag is worth ~0 as a feature in ablation (no-lag arm,
§8.4: LightGBM test 0.7922 vs 0.7935 with lag) but is the strongest single
moderator of accuracy. The effect is not composition alone: within Korea
accuracy falls 0.9448 (n = 616, low-lag) → 0.6507 (n = 4,449, high-lag); within
the US 0.9337 (n = 3,815) → 0.8783 (n = 756); within Hong Kong 0.8243
(n = 956) → 0.6516 (n = 1,920). The high-lag tercile is 39.2% of the test set
and is dominated by KR (35.5%), JP (20.4%), HK (15.3%) and BR (9.9%).

### 7.8 Japan / Brazil investigation and non-US transaction-code decoding

**Japan.** Japan is the second-worst country (0.5848, n = 2,755) and the
missing-price hypothesis is confirmed in its strongest form: in the clean set,
price, shares and value are missing in **100%** of Japanese rows (5,546 of
5,546), against 15.6% / 8.8% / 15.6% overall — while `shares_owned_after` is
missing in only 1.1% of Japanese rows. Japanese filings in this dataset are
large-shareholding reports that carry holdings but no price, share-count or
value fields, so the price/value features the GBDTs lean on are entirely
imputed for Japan. The planned present-vs-missing accuracy comparison was
impossible: there are 0 price-present Japanese test rows (accuracy on the
2,755 price-missing Japanese test rows is 0.5848 for LightGBM, 0.5920 for
XGBoost). Poland is the only other notice-only market: price and shares are
both missing in 100% of its clean rows. Japanese transaction codes do not
decode the direction: code 350 is mixed (2,598 BUY / 2,527 SELL in the clean
set) and code 360 is mixed (168 BUY / 253 SELL).

**Brazil.** Brazil's weakness is a lag story, not a missing-price story. Median
lag in the clean set is 23.0 days (mean 27.4); of the 1,243 Brazilian test
rows, 1 is low-lag, 1 is mid-lag and 1,241 are high-lag (accuracy 0.6406 within
the high-lag tercile), so Brazil's score is measured almost entirely on
slow-reported filings. Price is missing in only 5.9% of Brazilian test rows.

**Non-US codes.** The Philippines code A covers 413 BUY rows in the clean set
(all BUY); their `transaction_nature` is "Acquired" and `acquired_disposed`
is A. Code A means a grant in the US Form 4 codebook, but the file carries no
codebook for the Philippines and the nature text does not decode the code, so
PH code A stays undecoded: what it means in the Philippines is unknown from
the data on disk. Korean codes are Korean text and single-direction: on-market
buy 장내매수(+) 7,258 BUY rows; on-market sell 장내매도(-) 2,672 SELL rows;
off-market buy/sell 47 / 57 rows; stock-purchase option 주식매수선택권(+) 124
BUY rows and exercise of stock-purchase claim 주식매수청구권행사(+) 14 BUY
rows — so 138 of the Korean BUY rows are option-related, not open-market
purchases. Chinese codes: secondary-market trading 二级市场买卖 is mixed
(384 BUY / 552 SELL); equity-incentive implementation 股权激励实施 is 396 BUY
/ 30 SELL — a non-open-market BUY mixture in China; bonus shares 分红送转
32 BUY rows; convertible-bond conversion 可转债转股 3 BUY rows. The residual
mixture question is therefore real but small and non-US: 138 Korean
option-related BUY rows and 396 Chinese equity-incentive BUY rows, against a
clean set of 72,916. An open-market-only target variant for the non-US codes
is future work (§10, N7); for the US it is a no-op by measurement (§6).

## 8. Validation

### 8.1 Cross-validation, gaps and the overfit verdict

3-fold TimeSeriesSplit cross-validation on the training set only:

| Model | Fold 1 | Fold 2 | Fold 3 | Mean | CV ROC-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.8354 | 0.7911 | 0.8265 | 0.8177 | 0.9154 |
| LightGBM | 0.8324 | 0.7989 | 0.8162 | 0.8159 | 0.9133 |
| Logistic Regression | 0.7967 | 0.7670 | 0.7820 | 0.7819 | 0.8765 |
| RandomForest | 0.8007 | 0.7603 | 0.7703 | 0.7771 | 0.8805 |

- LightGBM train accuracy: **0.8923**; CV mean accuracy (train only):
  **0.8159**; held-out test accuracy: **0.7935**; train–test gap: **0.0988**;
  CV–test gap: **0.0224**; train–CV gap: **0.0764**.

**Verdict: mild overfit.** The model trains above its test score (0.8923 vs
0.7935), so it does memorise some training patterns, but the CV–test gap is
small (0.0224) and the CV folds (0.7989–0.8324) agree with the test score, so
the model still generalises to later filings. The corrected train–test gap
nearly doubles for the GBDTs relative to the original run (LightGBM 0.0686 →
0.0988, XGBoost 0.0592 → 0.0860) while the linear model barely moves (0.0397 →
0.0454): LightGBM runs 300 iterations with 31 leaves and no subsampling, no
colsampling and no bagging — nothing regularises it — while XGBoost has
subsample 0.8 + colsample_bytree 0.8. The same-batch features were, in effect,
doing some of LightGBM's generalisation work for it (§8.6). Neither GBDT is
underfit by the project's 0.80 CV check (CV 0.8159 / 0.8177); Logistic
Regression and RandomForest fall below it (CV 0.7819 / 0.7771). No classifier
clears 0.81 test accuracy (best 0.7935, worst 0.7525, gap 0.0410).

Test accuracy 0.7935 means the model gets about 4 in 5 filings right and
misses about 1 in 5. LightGBM beats the per-country baseline by 8.8 points —
the country-aware baseline is already strong, so the extra 8.8 points are the
real signal in strictly-earlier cluster activity and the trade's own size.
No model in the comparison comes close to 0.90 on the test set (best 0.7935,
second 0.7919), and the CV scores agree (best CV 0.8177). Reaching 0.90 with
these filing-time features on this 90-day sample would need the leaked fields
— `acquired_disposed` or `transaction_code` — which encode the answer; longer
history, insider-level history and market data might move it.

**The quality gate, restated.** The 90% test-accuracy gate is the wrong
instrument when accuracy hides the SELL failure (GB accuracy 0.9108 with
macro-F1 0.53). The gate is restated in macro-F1 terms: macro-F1 ≥ 0.90 on the
validation set only. It is not cleared on either scale: best test macro-F1 is
0.7917 and the test accuracy Wilson interval tops out at 0.7980, so "90% not
honestly reachable" is a confidence statement here, not just a point-estimate
one. The best validation macro-F1 under the redesign is 0.8053 (§8.2).

**Test-selection quantification (audit-computed, Phase 9+10 §14).** Selection
was by test accuracy in this version (no validation split); the headline is
reported with the winner's-curse bound of +0.01 points and the CV ranking
alongside it. CV-selection would crown XGBoost at 0.7919 (−0.16 points);
P(some other model beats LightGBM on a redraw) is 13.8%. The test set was
already spent on selection and cannot be un-spent by rewording; only the §8.2
redesign fixes the procedure going forward, on a fresh validation design.

**Embargo sensitivity (audit-computed, Phase 5+6 §5.7).** The headline
*rises* when the boundary week is dropped (+2.1–2.3 points on the subset;
retrain with a gap 0.8101–0.8111) — no boundary-leakage inflation; the first
week of October is the hardest test week. This is an audit refit, not final
notebook output.

### 8.2 Validation redesign (Phase 12, final notebook cell 39)

The validation redesign specified in Phase 9+10 §15 was executed in the final
notebook. Fit: 10,090 rows filed before 25 August 2026. Validation: 21,418
rows filed 1–23 September 2026. Test: 31,930 rows from October onwards,
locked and evaluated once per refit. A 7-day embargo gap sits at both
boundaries (25–31 August and 24–30 September; 9,478 rows excluded by the
gaps). The Phase 9+10 design said validation ends 24 September, which leaves
a 6-day second gap, so validation is cut at 24 September exclusive (last
validation day 23 September) to make both embargo gaps exactly 7 days. Inner
3-fold TimeSeriesSplit CV on the fit set, selection by validation macro-F1
(never test), across all four models plus a LightGBM regularisation arm
(300 iterations, 15 leaves, subsample 0.8, colsample_bytree 0.8).

**Composition check: FAIL — and the failure is disclosed, not hidden.** The
design's rule was to reject the draw if any country's validation share differs
from its fit share by more than 3 points. The largest difference is Hong Kong,
16.33 points: Hong Kong is 0.00% of the fit set and 16.33% of the validation
set — Hong Kong filings do not appear in the sample before 25 August 2026 at
all. The US share falls from 53.52% (fit) to 38.02% (validation), Brazil rises
from 0.18% to 3.85%, Canada falls from 12.06% to 8.01%. The BUY share is
0.3864 in fit against 0.4581 in validation. The split is frozen by calendar
dates, so no alternative draw can satisfy the rule: the country's coverage in
the source data itself changes over the 90 days. The consequence is that
validation macro-F1 is measured on a materially different country mix than the
fit set, and the validation crown below must be read with that qualification.

| Model | Inner CV macro-F1 (folds) | Inner CV mean | Validation macro-F1 | Validation accuracy |
|---|---|---|---|---|
| Logistic Regression | 0.8060 / 0.8287 / 0.8213 | 0.8187 | 0.7723 | 0.7723 |
| RandomForest | 0.7867 / 0.8382 / 0.8171 | 0.8140 | 0.7738 | 0.7749 |
| XGBoost | 0.7984 / 0.8238 / 0.8472 | 0.8231 | 0.8051 | 0.8052 |
| LightGBM | 0.7935 / 0.8237 / 0.8464 | 0.8212 | 0.8034 | 0.8034 |
| **LightGBM regularised** | **0.8048 / 0.8346 / 0.8485** | **0.8293** | **0.8053** | **0.8054** |

**Selected by validation macro-F1 (never test): LightGBM regularised, 0.8053**
— ahead of XGBoost at 0.8051 by 0.0002, a near-tie that must be stated, not
rounded away. Inner CV ranks the regularised model first too (0.8293).

**Locked-test-once refits (fit + validation, seed 42).** Logistic Regression
macro-F1 0.7559 / accuracy 0.7604 (SELL F1 0.7228, BUY F1 0.7890); RandomForest
0.7422 / 0.7521 (0.6914 / 0.7929); XGBoost 0.7899 / 0.7902 (0.7817 / 0.7980);
LightGBM 0.7899 / 0.7917 (0.7702 / 0.8096); LightGBM regularised 0.7855 /
0.7882 (0.7615 / 0.8095). Across three seeds (42, 1, 2), holdout macro-F1
means: Logistic Regression 0.7559 ± 0.0, RandomForest 0.7448 ± 0.0023, XGBoost
0.7900 ± 0.0002, LightGBM 0.7899 ± 0.0, LightGBM regularised 0.7857 ± 0.0005.
So the validation-selected model (regularised) scores *lower* on the locked
test than the standard-split LightGBM (0.7855 vs 0.7917 macro-F1). That is
honest and expected: the refit trains on fewer rows (fit + validation ≈ 31.5k
vs 41k for the standard train), and the validation crown was a 0.0002 near-tie
measured on a different country mix (see the composition FAIL above). The
validation crown does not transfer to the locked test, and the paper says so.

**Burn-in arm.** The embargo fit window (13–24 August) lies entirely inside
the first 30 days of the sample, so a burn-in could not be applied inside it;
the burn-in arm instead trains on post-burn-in rows only (filed 12–30
September, n = 14,575) and is scored once on the locked test: Logistic
Regression macro-F1 0.7580 / accuracy 0.7581, RandomForest 0.7515 / 0.7597,
XGBoost 0.7799 / 0.7806, LightGBM 0.7824 / 0.7831, LightGBM regularised 0.7819
/ 0.7828 — against standard-split macro-F1 0.7565 / 0.7430 / 0.7915 / 0.7917.
Training only on post-burn-in rows costs about 1 point for the GBDTs and gains
slightly for Logistic Regression and RandomForest. Start-truncation does not
explain the train–test gap; the thin-history weeks are not the binding
constraint.

**Event-level and lag arms on validation (selected model, fit-set fit).**
Collapsing same-timestamp, same-insider, same-issuer lines into one event gives
12,451 events from 21,418 validation rows (mean 1.72 rows/event); event-level
validation accuracy 0.7803 vs line-level 0.8054 (−2.51 points); the first-row
label agrees with the event majority label on 0.99 of events. Validation lag
terciles (selected model): low 0.8702 (n = 6,555) / mid 0.8443 (n = 8,402) /
high 0.6892 (n = 6,461) — the same collapse as on test. No-lag arm (LightGBM,
validation): macro-F1 0.8032 vs 0.8034 with lag — lag is worth ~0 as a feature
on validation too.

**What the redesign does not fix.** The test set was already spent on
selection in the original version; the redesign fixes the procedure going
forward on a fresh validation design and does not retroactively un-spend it.

### 8.3 Event-level sensitivity (final notebook cell 41)

Collapsing same-timestamp, same-insider, same-issuer lines into one disclosure
event (direction by majority, scored on the representative first row): 17,631
events from 31,930 test rows (mean 1.81 rows/event). LightGBM event-level test
accuracy 0.7836 vs line-level 0.7935 (−0.99 points); XGBoost 0.7831 vs 0.7919
(−0.88 points). The first-row label agrees with the event majority label on
0.9913 of events. So the line-level headline is flattered by about 1 point at
event level. This scores the line-level models on events through their
representative rows; it does not retrain an event-level model. The unit of
analysis remains a transaction line, not a disclosure event — a limitation
(§13).

### 8.4 Lag arms (final notebook cell 42)

Fast-only training (lag ≤ 4 days, 30,587 of 40,986 train rows): LightGBM test
accuracy 0.7855 (terciles 0.8980 / 0.8585 / 0.6445), XGBoost 0.7792 (0.8959 /
0.8563 / 0.6318). Training only on fast filings does *not* fix the slow third
(0.6445 vs 0.6654 standard — worse). No-lag arm (LightGBM, standard split):
test accuracy 0.7922, macro-F1 0.7900 vs 0.7935 with lag; terciles barely move
(0.8977 / 0.8588 / 0.6615). Lag is a population marker, not a signal the model
uses: the tercile table barely moves when `lag_days` is dropped, and the
ablation agrees (no-lag deltas +0.02 / +0.58 / +0.05 / −0.13 points across the
four models, audit-computed).

### 8.5 Calibration and per-country thresholds (final notebook cell 43)

Calibration on the locked test set (n = 31,930):

| Model | Log-loss | Brier | ECE10 | ECE5 |
|---|---|---|---|---|
| XGBoost | 0.3809 | 0.1276 | 0.0133 | 0.0124 |
| LightGBM | 0.3818 | 0.1279 | 0.0271 | 0.0266 |
| Logistic Regression | 0.4658 | 0.1529 | 0.0673 | 0.0673 |
| RandomForest | 0.4606 | 0.1525 | 0.0714 | 0.0635 |

XGBoost is best-calibrated (ECE 0.0133); the kept LightGBM is second (0.0271)
and over-confident toward BUY by about 5 points in the middle bins (Figure 10;
reliability bins, LightGBM, mean P(BUY) vs observed BUY share: bin 3, 0.353 vs
0.385; bin 4, 0.455 vs 0.424; bin 5, 0.560 vs 0.506; bin 6, 0.636 vs 0.578;
bin 7, 0.751 vs 0.702; bin 8, 0.852 vs 0.797; bin 9, 0.964 vs 0.960).

![Reliability diagram](figures/fig10_reliability.png)

Figure 10 — Reliability diagram for LightGBM and XGBoost on the locked test
set, n = 31,930, 10 bins; LightGBM is over-confident toward BUY by about
5 points in the middle bins.

**Per-country thresholds** (tuned on validation for the selected regularised
model, applied to the locked test set). Thresholds mostly hurt macro-F1,
except in GB, KR, HK and JP:

| Country | Val n | Tuned threshold | Test n | Macro-F1 at 0.5 | Macro-F1 tuned | False BUYs at 0.5 | False BUYs tuned |
|---|---|---|---|---|---|---|---|
| BR | 824 | 0.75 | 1,243 | 0.5545 | 0.4368 | 337 | 6 |
| CA | 1,716 | 0.45 | 2,677 | 0.7824 | 0.7796 | 302 | 326 |
| CN | 560 | 0.25 | 620 | 0.7912 | 0.7147 | 93 | 139 |
| FR | 269 | 0.55 | 658 | 0.8072 | 0.8015 | 88 | 82 |
| GB | 789 | 0.85 | 1,390 | 0.5125 | 0.6543 | 127 | 63 |
| HK | 3,498 | 0.80 | 4,955 | 0.6413 | 0.6482 | 1,164 | 73 |
| IN | 1,218 | 0.55 | 716 | 0.8256 | 0.8248 | 71 | 56 |
| JP | 1,221 | 0.55 | 2,755 | 0.5233 | 0.5486 | 1,035 | 973 |
| KR | 2,439 | 0.90 | 5,780 | 0.6004 | 0.6522 | 1,341 | 34 |
| US | 8,143 | 0.30 | 9,746 | 0.8773 | 0.8658 | 344 | 667 |

Global tuned threshold 0.55: macro-F1 0.7855 → 0.7868, false BUYs 5,157 →
4,434. The honest conclusion is mixed, not a uniform win: per-country
thresholds help in GB (+0.1418), KR (+0.0518), HK (+0.0069) and JP (+0.0253)
but hurt in BR (−0.1177), CN (−0.0765) and the US (−0.0115) — the tuned
thresholds overfit validation in small or imbalanced countries (Brazil's
threshold of 0.75 nearly eliminates false BUYs, 337 → 6, but collapses macro-F1
because BUY recall collapses with it). Note: these threshold numbers are for
the §8.2 refit regularised model, so the 0.5-baseline false-BUY count (5,157)
differs from the standard LightGBM's 4,802 — do not conflate them.

### 8.6 Repeated seeds and LightGBM regularisation (final notebook cell 44)

Five seeds (0, 1, 2, 123, 42), standard split, test accuracy mean ± SD
(range):

| Model | Test accuracy mean ± SD | Range | Macro-F1 mean ± SD |
|---|---|---|---|
| Logistic Regression | 0.7606 ± 0.0 | 0.7606 – 0.7606 | 0.7565 ± 0.0 |
| RandomForest | 0.7559 ± 0.0030 | 0.7525 – 0.7593 | 0.7469 ± 0.0035 |
| XGBoost | 0.7924 ± 0.0024 | 0.7901 – 0.7965 | 0.7920 ± 0.0024 |
| LightGBM | 0.7935 ± 0.0 | 0.7935 – 0.7935 | 0.7917 ± 0.0 |
| LightGBM regularised | 0.7864 ± 0.0016 | 0.7846 – 0.7882 | 0.7842 ± 0.0017 |

LightGBM is seed-invariant across all five seeds: its `random_state` is
inoperative without bagging or subsampling. Seed 2 flips the test ranking back
to XGBoost (0.7965 vs 0.7935), which is why "LightGBM wins" is a point-estimate
ranking on one draw, not an established superiority. The regularised LightGBM
(15 leaves, subsample 0.8, colsample_bytree 0.8) scores lower on the standard
split (0.7864) than the unregularised LightGBM (0.7935) but wins the validation
crown (§8.2) — the crown is a near-tie on validation (0.8053 vs 0.8051) and
does not survive the holdout (§8.2). The seed runs characterise the tie; they
do not re-select — re-crowning is by the validation rule in §8.2, not by these
test seeds.

**"First model" check (S8).** Web search on 8 December 2026 for the dataset's
Code tab returned exactly one Kaggle notebook on
`pandorlabs/global-insider-trading-filings`: this project itself
(kaggle.com/code/zainmushtaq/insider-trading-buy-vs-sell-prediction, published
2026-12-05). The PandorLabs blog confirms the CC BY 4.0 licence, the "Credit:
PandorLabs" requirement, the dataset URL, and that "for the US, open-market
purchases and sales only, Form 4 codes P and S". The Kaggle dataset Code tab
itself was not opened (no live browser was available to the Phase 12 worker),
so "first" remains "first as far as search can establish", now with stronger
search evidence. A fetch of the Hugging Face starter notebook failed with
HTTP 429 and was not retried; the starter notebook's code was not read, so
its description here ("descriptive only, with no model at all") is the
publisher's description, not a verified code read.

## 9. Final Prediction Demo + Verdict

The best model (LightGBM, test accuracy 0.7935) predicts the first 3 test
filings in chronological order (stable sort), with the true direction and the
predicted BUY probability next to each:

| # | Country | Issuer | Predicted | True | P(BUY) | Verdict |
|---|---|---|---|---|---|---|
| 1 | BR | HAGA S.A. INDÚSTRIA E COMÉRCIO | BUY | SELL | 0.7566 | incorrect |
| 2 | CA | Etruscus Resources Corp. | BUY | BUY | 0.9777 | correct |
| 3 | CA | Etruscus Resources Corp. | BUY | BUY | 0.9774 | correct |

**Verdict:** the demo is illustrative only, not cherry-picked: 2 of 3 correct
(Wilson 95% CI 0.21–0.94) on three filings; the full-test accuracy is 0.7935.
The demo is a 3-filing anecdote and sits 12.7 points below the full-test
accuracy of 0.7935; n = 3 cannot sit close to anything in a measurable sense.
The first demo filing is Brazilian (BR HAGA S.A., P(BUY) 0.7566, wrong); the
other two are Canadian (Etruscus Resources Corp., P(BUY) 0.9777 and 0.9774,
correct). Tie fragility: 193 test rows share the earliest test timestamp, so
the first 3 rows depend on sort order; the sort here is stable on `filed_dt`.
The honest summary stands: a useful improvement over the baselines, a model
that still misses about 1 in 5 filings, and a first model on this dataset
(published November 2026) whose ceiling on these features and this sample is
set by the information available at filing time, not by tuning.

## 10. Future Plan

1. **Longer issuer history.** The sample covers only 90 days; a full year of
   filings per issuer would let the cluster features see seasonal and
   repeated-trader patterns instead of a 7/30-day window. (Also the cheap
   version, the burn-in arm, is done in §8.2.)
2. **Insider-level history.** Track the same insider across issuers — repeat
   sellers and repeat buyers may be more predictable than issuer-level clusters
   alone.
3. **Add market context.** Post-filing price moves and the issuer's recent
   returns would test whether insiders trade ahead of price moves, and whether
   that predicts direction. This is the precondition for any returns or
   economic claim; without it, the paper stays a benchmark and says so (§13,
   X2).
4. **Calibrate the probabilities.** The model outputs probabilities (0.7566 on
   the one corrected-demo miss); calibration curves and a decision threshold
   tuned per country could cut the 4,802 SELL-as-BUY errors. The per-country
   threshold arm is done in §8.5: it helps in GB/KR/HK/JP and hurts in
   BR/CN/US, so no single threshold policy is recommended yet.
5. **Try sequence models.** A model over each issuer's filing sequence, rather
   than fixed 7/30-day counts, could use the full ordering of past filings;
   compare on the same time-based split and the same baselines before reporting
   any gain. Not done in this phase; the model-family ceiling and the data
   ceiling remain unseparated.
6. **Per-country models.** BUY share ranges from 0.182 (US) to 0.916 (GB);
   separate models per country or per region may beat one global model, at the
   cost of smaller training sets for small countries. The cheaper version —
   per-country thresholds — is done in §8.5.
7. **Open-market-only target variant for non-US codes.** For the US it is a
   no-op by measurement (§6); run it for the non-US codes once decoded (§7.8),
   to test whether the residual mixture (138 Korean option-related BUY rows,
   396 Chinese equity-incentive BUY rows, 413 undecoded Philippine code-A BUY
   rows) moves any per-country score.

## 11. References

- Global Insider Trading Filings, Q3 2026 sample — 137,513 filings from 26
  regulators in 25 countries, published under CC BY 4.0, Credit: PandorLabs
  (pandorlabs.com), dataset kaggle.com/datasets/pandorlabs/global-insider-trading-filings,
  with a descriptive starter notebook (counts and plots, no model; code not
  read — see §8.6).
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
  *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
  Discovery and Data Mining (KDD '16)*, 785–794. arXiv:1603.02754.
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu,
  T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree.
  *Advances in Neural Information Processing Systems 30 (NeurIPS 2017)*,
  3146–3154.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel,
  O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J.,
  Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011).
  Scikit-learn: Machine Learning in Python. *Journal of Machine Learning
  Research*, 12, 2825–2830.
- Mazzarisi, P., et al. (2024). A machine learning approach to support decision
  in insider trading detection. *EPJ Data Science*, 13, 66.
  doi:10.1140/epjds/s13688-024-00500-2.
- Baltakys, K., et al. (2023). Predicting the trading behavior of socially
  connected investors: Graph neural network approach with implications to
  market surveillance. *Expert Systems with Applications*, 228, 120285. (DOI
  not verified — confirm at submission.)
- Lakonishok, J., & Lee, I. (2001). Are Insider Trades Informative? *Review of
  Financial Studies*, 14(1), 79–111.
- Jeng, L. A., Metrick, A., & Zeckhauser, R. (2003). Estimating the Returns to
  Insider Trading: A Performance-Evaluation Perspective. *Review of Economics
  and Statistics*, 85(2), 453–471.
- Cohen, L., Malloy, C., & Pomorski, L. (2012). Decoding Inside Information.
  *Journal of Finance*, 67(3), 1009–1043.
- Donoho, S. (2004). Early detection of insider trading in option markets.
  *Proceedings of the Tenth ACM SIGKDD International Conference on Knowledge
  Discovery and Data Mining (KDD '04)*.
- Zhao (2025). Insider Purchase Signals in Microcap Equities: Gradient Boosting
  Detection of Abnormal Returns. Cited by author, title and year only: the
  paper text says January 2025 while the arXiv identifier returned in search
  (2602.06198) encodes February 2026, so no arXiv ID is stated here until the
  arXiv listing is checked directly.
- pandas, NumPy, matplotlib, SHAP — data handling, figures and explanation.
  SHAP version in the final run: 0.54.1.

## 12. Reproducibility

- **Notebook:** `64-final.ipynb` — 47 code cells, 0 markdown cells, 0 comments,
  0 docstrings, fully executed with stored outputs (47/47 cells executed,
  sequential exec counts 1–47, 0 error outputs, 11 inline images). Executed
  8 December 2026 in 546.6 seconds (a first identical run took 557.5 seconds;
  both reproduced the headline exactly). The last cell prints the final
  headline and writes `results_summary.csv`.
- **Data:** `insider_filings_2026q3.csv` (50 MB, 137,513 rows, 29 columns) —
  download it from the Global Insider Trading Filings dataset
  (pandorlabs/global-insider-trading-filings) and place it in `data/` beside
  the notebook. The notebook reads it from the Kaggle input mount first, then
  the file beside the notebook, then `data/`, then a recursive glob.
- **Environment:** Python 3 with pandas 3.1.1, NumPy, matplotlib, scikit-learn
  1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, SHAP 0.54.1. All randomness is seeded
  (NumPy seed 42; XGBoost and LightGBM `random_state=42`; bootstrap and SHAP
  subsamples seeded 42). LightGBM is seed-invariant in this configuration
  (§8.6).
- **Splits and validation:** time-based split — train on filings before
  2026-10-01 (40,986 rows), test on filings from 2026-10-01 onwards
  (31,930 rows); 3-fold TimeSeriesSplit cross-validation on the training set
  only; validation redesign (fit before 25 Aug 2026, validation 1–23 Sep 2026,
  test locked) with 7-day embargo gaps at both boundaries (§8.2).
- **Results file:** `results_summary.csv` records the per-model train accuracy,
  CV accuracy, CV ROC-AUC, test accuracy, test macro-F1, precision, recall, F1,
  ROC-AUC, Wilson 95% intervals, validation macro-F1 and the
  selected-by-validation flag, with a provenance label on every row. Every
  number in this report comes from the final notebook's stored outputs or from
  that file, except where labelled audit-computed (Phase 5+6 / 9+10 refits).
  The LightGBM-regularised row's `cv_accuracy` cell is blank by design: CV
  accuracy was not computed for that arm (its inner-CV macro-F1 mean is 0.8293,
  stated in §8.2); its test precision/recall/F1/ROC-AUC/Wilson cells are blank
  because the holdout arm stored only macro-F1, accuracy and per-class F1
  (SELL 0.7615, BUY 0.8095 for the seed-42 refit).
- **Figures:** `figures/` holds 11 PNGs at 300 dpi, each with a numbered
  caption stating `n`, the data basis (raw vs clean set) and the run
  (corrected). The PNGs are `savefig` outputs from the final notebook, which
  also displays them inline (11 inline images). The original notebook carried
  0 inline images.
- **Re-run:** open the notebook, confirm `insider_filings_2026q3.csv` is
  reachable by the loader order above, run all cells top to bottom. The final
  cell prints the 3-filing prediction demo and the headline; the quality-gate
  cell prints the test accuracy, ROC-AUC, CV scores and the verdict.

## 13. Limitations (disclosed, not claimed away)

- **X1 — One quarter, one fixed cut.** One quarter (13 Aug–10 Nov 2026), one
  fixed cut, no second time period. Performance in other quarters or market
  regimes is unknown.
- **X2 — No market data.** The project contains no market data. No returns,
  profit, investment-advice or unlawful-trading sentence is supportable from
  it. The returns arm (§10 item 3) is future work; until it exists, the paper
  stays a benchmark and says so.
- **X3 — No pre-August history.** The sample starts 13 August 2026 with no
  pre-August history; only 47.1% of clean rows have any strictly-earlier prior
  filing in 7 days. The burn-in arm (§8.2) shows training only on post-burn-in
  rows costs about 1 point for the GBDTs.
- **X4 — Insider motive is unobservable.** The model cannot distinguish a
  liquidity sale from an information sale; the SELL failure's cause is
  unmeasured. Sales in the literature carry little information, which is
  consistent with — not proof of — the SELL failure.
- **X5 — The test set was already spent on selection.** Selection was by test
  accuracy in this version (no validation split); the headline is reported with
  the winner's-curse bound of +0.01 points and the CV ranking alongside it.
  The §8.2 redesign fixes the procedure going forward on a fresh validation
  design; it does not retroactively un-spend the test set.
- **X6 — The published 0.8419 cannot be un-published.** The originally
  published 0.8419 (XGBoost) is disclosed as inflated by same-timestamp batch
  filings; the corrected headline is LightGBM 0.7935. The Kaggle notebook as
  published remains the inflated version unless the user republishes it, which
  requires his explicit permission.
- **Validation composition failure (§8.2).** The §8.2 composition check FAILED
  its own rule: Hong Kong is 0.00% of the fit set and 16.33% of the validation
  set, the US share falls 53.52% → 38.02%, and the BUY share rises 0.3864 →
  0.4581. Validation macro-F1 is measured on a materially different country mix
  than the fit set, and the validation crown (a 0.0002 near-tie) does not
  transfer to the locked test (0.7855 vs 0.7917).
- **Undecoded codes (§7.8).** The Philippines code A (413 BUY rows) is
  undecoded; the Korean and Chinese code labels are read from their text, not
  from a codebook in the file. The residual non-US mixture (138 Korean
  option-related BUY rows, 396 Chinese equity-incentive BUY rows) is measured
  but its effect on per-country scores is untested.
- **Unit of analysis.** The unit is a transaction line, not a disclosure event.
  Event-level accuracy is about 1 point lower than line-level (§8.3); no
  event-level model was retrained.
- **Single-threshold, single-model framing.** One global threshold is wrong for
  most countries (§7.6, §8.5); per-country thresholds help in some countries
  and hurt in others, and no threshold policy is recommended yet.
- **Model-family vs data ceiling unseparated.** No sequence-model comparator
  was run (§10 item 5); the ablations show no feature group closes the gap to
  0.90, but motive-noise was never measured against capacity, history length or
  market data, so no ceiling attribution is made.
- **"First" qualifier (§8.6).** "First model on this dataset" stands as "first
  as far as search can establish" (dataset published November 2026); the Kaggle
  Code tab was not opened live, and the starter notebook's code was not read.

## 14. Phase 12 correction record (what changed against the published report)

All 13 MUST-FIX items from the Phase 11 revision plan are applied in this
report (M1 headline rewrite; M2 strict-`< t` wording; M3 clean-set §7.5;
M4 CV/validation selection and re-crowning; M5 per-country table; M6
lag-tercile tables; M7 the 31 overreaching sentences O-1–O-31 rewritten to
their corrected wordings, and the 8 README repeats likewise; M8 figure titles
fixed, all figures re-exported at 300 dpi with numbered captions stating `n`,
fig06/fig07 staged from the corrected run; M9 licence/credit/19-country
framing and the not-investment-advice disclaimer; M10 macro-F1 lead with CIs
and per-fold CV; M11 CSV regenerated in-notebook with provenance labels;
M12 demo rewritten from the corrected rows and labelled illustrative only;
M13 the audit log's Phase 4 section corrected — US BUY is code P only as
coded, 4,906 raw / 4,774 clean / 1,766 test; US codes A/M/F/J are all OTHER).

Two errata found during the audit are fixed here and must not be carried
forward: (1) the audit log's Phase 4 section carried the refuted "US BUY
includes grants (code A) and option exercises (code M)" line — corrected in
the log itself (M13); (2) Phase 9+10 §3.1 printed the corrected BUY
true-positive count as 13,953 (the original-run number) — the correct count is
14,187 (§7.2).

Two defects found in the first Phase 12 notebook run were fixed before
delivery and are recorded here, not hidden: (1) the first run's
`results_summary.csv` labelled the LightGBM-regularised row's inner-CV
macro-F1 mean (0.8293) as `cv_accuracy` — the cell is now blank, with the
0.8293 stated in §8.2 as what it is; (2) the first run's Figure 11 caption
claimed gain importance and SHAP agree that the trade's own size leads — that
is wrong (SHAP ranks the cluster features first) and the caption was corrected
before the delivered run; §7.3 states the correct reading.

SHOULD-FIX disposition: S1 validation redesign DONE (with the composition
FAIL and the burn-in design tension disclosed); S2 Japan/Brazil + code decoding
DONE (JP missing-price hypothesis confirmed; PH code A stays undecoded —
stated); S3 event-level sensitivity DONE; S4 lag arms DONE; S5 calibration +
per-country thresholds DONE; S6 repeated seeds + LightGBM regularisation DONE;
S7 figures DONE (11 figures, 300 dpi, captions, fig08/fig09/fig10/fig11 new);
S8 Kaggle Code-tab live check PARTIAL (web search only — exactly one Kaggle
notebook found, this project itself; the Code tab was not opened live, and the
Hugging Face starter fetch failed with HTTP 429 and was not retried); S9
references DONE except the Zhao arXiv ID/year discrepancy, which is unresolved
(Zhao is cited by author/title/year only, no arXiv ID); S10 SHAP + permutation
importance DONE (with the SHAP-vs-gain ranking difference and the permutation
correlation caveat stated). NICE-TO-HAVE N1–N7 not done; listed as future work
in §10 and as limitations in §13.

New verified findings in this phase: (1) Hong Kong contributes 0% of the
validation-redesign fit set but 16.33% of the validation set — the composition
check FAIL (§8.2); (2) Japan's price, shares and value are 100% missing in the
clean set, and Poland's price and shares likewise (§7.8); (3) a non-open-market
BUY mixture in China — equity-incentive implementation, 396 BUY / 30 SELL —
and 138 option-related Korean BUY rows (§7.8); (4) Brazil's weakness is a lag
story, not a missing-price story — 1,241 of 1,243 test rows are high-lag,
price missing in only 5.9% (§7.8); (5) the validation crown is a 0.0002
near-tie (0.8053 vs 0.8051) that does not transfer to the locked test (§8.2);
(6) SHAP and permutation importance rank the cluster features first while gain
importance ranks them 7th (§7.3).

*End of corrected report. No manuscript has been submitted anywhere. Nothing
in this report was sent to Kaggle or GitHub.*
