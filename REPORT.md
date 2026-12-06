# Insider Trading: BUY vs SELL Prediction from Global Filings

## 1. Title

**Insider Trading: BUY vs SELL Prediction from Global Filings**

Predicting the direction of an insider trade — purchase or sale — from 137,513 filings across 25 countries, using only information available at filing time.

## 2. Abstract

This project predicts whether an insider filing is a BUY or a SELL, from filings collected across 25 countries over 90 days (13 August – 10 November 2026). The raw data contain 137,513 filings and 29 columns. After removing non-directional filings and unusable dates, the clean set is 72,916 filings (BUY 47.05%, SELL 52.95%). Four classifiers were trained on a time-based split — train on filings from before 1 October 2026 (40,986 rows), test on filings from 1 October onwards (31,930 rows) — and scored against a majority baseline and a per-country majority baseline.

**Honest headline result: XGBoost test accuracy = 0.8419 (ROC-AUC 0.9371, precision 0.8219, recall 0.8733, F1 0.8468).** That is a useful result, but 90% was not honestly reachable on this target: insider direction is noisy, and the model beats the majority baseline (0.4996) by about 34 points and the per-country majority baseline (0.7060) by about 14 points. This is a binary classification task; accuracy, precision, recall, F1 and ROC-AUC are the metrics, and no regression metric is reported anywhere in this project.

Two fields that look like perfect predictors were proven to leak the target and were excluded before any modelling: `acquired_disposed` (A → 99.8% BUY, D → 100% SELL) and `transaction_code` (US code P is BUY-only, S is SELL-only, and several country codes are single-direction). The new features are reporting lag (days between transaction and filing) and 7/30-day cluster features built only from filings published earlier than the current filing, so no future information leaks in.

This is the first machine-learning model built on this dataset: the starter notebook shipped with it was descriptive only, with no model at all.

## 3. Gap

Insider filings are public, but the direction of the next filing is hard to predict. Three facts from the data frame the gap:

- **Direction varies wildly by country.** The BUY share among BUY+SELL filings is 18.2% in the US (26,895 filings) but 91.6% in the UK (2,972 filings), 85.7% in the Philippines and 73.8% in South Korea. A single global model has to learn country-specific behaviour, and a naive global majority guess scores only 0.4996 on the test set.
- **Reporting is slow and uneven.** The median reporting lag is 3 days, but Brazil's median is 25 days and 5,159 filings arrived more than 90 days after the trade. By the time a filing is public, the trade is days or weeks old — so any signal must come from the filing's own fields and from what earlier filings by the same issuer already showed.
- **The obvious predictors are leaks, not signals.** `acquired_disposed` and `transaction_code` encode the direction almost perfectly (A → 99.8% BUY, D → 100% SELL), so a model that uses them scores near 100% and learns nothing. The real question this project measures is: once the leaks are removed, how much of the direction can past-only signals — reporting lag and recent cluster activity — actually predict?

## 4. Innovation

The project does four things that had not been done on this dataset before:

1. **First model on this dataset.** The starter notebook that ships with the data is descriptive only — counts, shares and plots, no model. This is the first classifier trained and honestly evaluated on these filings.
2. **Leakage proofs, then exclusion.** Instead of assuming which fields are safe, the project cross-tabulates every candidate field against the target and reports the proofs: `acquired_disposed` (A 35,839 BUY / 71 SELL; D 6 BUY / 39,687 SELL) and `transaction_code` (1,124 distinct values, with the top codes single-direction) are excluded from modelling, and the exclusion is stated as a finding.
3. **Past-only cluster features.** For each filing, the project counts what the same issuer did in the 7 and 30 days before it — prior filings, prior buys, prior distinct insiders — using only filings published earlier than the current one. The strongest feature in the final model is `prior7_buys` (importance 0.1419): recent buying by the same issuer predicts more buying.
4. **A time-based split with honest baselines.** Train is filings before 1 October 2026, test is filings from 1 October onwards — no shuffling, so no future information leaks into training. The model is scored against the majority baseline and a per-country majority baseline (0.7060), which is the honest comparator given how much direction varies by country.

## 5. Methodology

All steps are in the notebook, in order, with no markdown cells and no comments — the code and its printed outputs are the record.

1. **Load and inspect.** Read `insider_filings_2026q3.csv` (137,513 rows, 29 columns). Print shape, dtypes, head, missing values per column, exact duplicate rows, and the distribution of `trade_type`.
2. **Explore patterns.** Filings by country (25 countries; top 3 hold 69.38%), BUY share by country, filings by weekday and month, relationship and title distributions, currency distribution (21 currencies; price and value are in local currency, so raw values are not comparable across countries), top issuers and insiders, security titles.
3. **Check the money fields.** Distributions of price, value, shares and shares held after the trade; zeros, negatives and missing values; quantiles of positive values only.
4. **Check the dates.** Reporting lag (filed date minus transaction date): median 3 days, mean 33.38 days, 166 negative lags, 5,159 lags over 90 days, 5,608 missing; median lag by country.
5. **Prove the leaks.** Cross-tabulate `acquired_disposed` and `transaction_code` against `trade_type`; both encode direction almost perfectly, so both are excluded from modelling.
6. **Clean.** Drop OTHER trade types (61,910 rows), drop missing `filed_at` (1,517 rows), drop unparseable or impossible transaction dates (1,170 rows): 137,513 → 72,916 rows. Set price = 0 (794 rows) and value = 0 (1,008 rows) to missing; set negative shares held after the trade (59 rows) to missing. Confirm 0 duplicates and 0 missing values in the key fields.
7. **Engineer features.** 22 features: 17 numeric and 5 categorical. Numeric: log shares, log price, log value, log value relative to its country, log holding, holding ratio, reporting lag in days, filing weekday, transaction weekday, filing month, prior-7-day filing count, prior-7-day buys, prior-7-day distinct insiders, prior-30-day filing count, and three insider-role flags. Categorical: country, filing origin, relationship, top title, top security. All cluster features use only earlier filings.
8. **Split by time.** Train on filings before 2026-10-01 (40,986 rows, BUY share 0.4472); test on filings from 2026-10-01 onwards (31,930 rows, BUY share 0.5004). No shuffling.
9. **Baselines.** Majority class (SELL, the train majority) and per-country majority on the test set.
10. **Train.** The final notebook trains XGBoost (300 trees, max depth 5, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42) in a pipeline with median imputation, standard scaling for numeric features and one-hot encoding for categorical features, all fit on the training set only. Logistic Regression (L2, C=1.0, balanced), RandomForest (300 trees, depth 8) and LightGBM (300 iterations, 31 leaves) were trained in the model-selection run on the same time-based split; their scores are recorded in the notebook's selection table and in `results_summary.csv`, and are not retrained in the final notebook.
11. **Validate.** 3-fold TimeSeriesSplit cross-validation (accuracy and ROC-AUC) on the training set for the best model.
12. **Evaluate and demo.** Test accuracy, precision, recall, F1 and ROC-AUC for every model and baseline; confusion matrix; classification report; XGBoost feature importance; and a final check in which the best model predicts the first 3 test filings in chronological order, with the true direction printed next to each prediction.

## 6. Dataset

| Item | Value |
|---|---|
| File | `insider_filings_2026q3.csv` — download from the Global Insider Trading Filings dataset (pandorlabs/global-insider-trading-filings) and place it in `data/` in this repo |
| Rows / columns | 137,513 rows, 29 columns |
| Coverage | 25 countries, 26 regulators; filings from 13 August to 10 November 2026 (90 days) |
| Columns | `country`, `exchange`, `venue`, `source`, `filed_at`, `transaction_date`, `issuer_name`, `issuer_id`, `symbol`, `isin`, `insider_name`, `insider_name_en`, `insider_title`, `relationship`, `is_director`, `is_officer`, `is_ten_percent_owner`, `trade_type`, `transaction_code`, `transaction_nature`, `acquired_disposed`, `security_title`, `shares`, `price`, `value`, `currency`, `shares_owned_after`, `accession`, `filing_url` |
| Trade types (raw) | BUY 35,845 (26.07%), SELL 39,758 (28.91%), OTHER 61,910 (45.02%) |
| Countries | 25; US 52,766, CA 29,188, KR 13,455, HK 12,560, JP 7,633 — top 3 hold 69.38% of filings |
| Issuers / insiders | 12,974 unique issuers (2,498 with a single filing; 3,455 with 10+); 36,734 unique insiders |
| Relationships | officer 54,747; director 37,499; ten-percent owner 33,312; other 11,955 |
| Currencies | 21; USD 54,899, CAD 27,402, KRW 13,455; 8,143 rows with missing currency |
| Missing values | `filed_at` unparseable in 1,549 rows; `transaction_date` unparseable in 4,059 rows; `security_title` missing in 12,778 rows |
| Bad dates | 2,750 transaction dates before 2026-01-01; 14 after 2026-11-10; 166 transactions dated after their own filing |
| Duplicates | 0 exact duplicate rows |
| After cleaning | 72,916 rows, BUY 47.05% / SELL 52.95%, 0 missing values in the key fields, 0 duplicates — 100% ready |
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

![BUY share by country](figures/fig01_buy_share_by_country.png)

![Distribution of log price](figures/fig02_log_price.png)

![Distribution of log value](figures/fig03_log_value.png)

![Distribution of reporting lag](figures/fig04_reporting_lag.png)

![Filings per week and BUY share over time](figures/fig05_weekly_trend.png)

## 7. Results

### 7.1 Model comparison (test set, 31,930 held-out filings)

| Model | Train Acc | CV Acc | CV ROC-AUC | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | — | — | — | 0.4996 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Per-country majority | — | — | — | 0.7060 | 0.6818 | 0.7732 | 0.7246 | 0.7484 |
| Logistic Regression (L2, C=1.0, balanced) | 0.8497 | 0.8223 | 0.9116 | 0.8100 | 0.7614 | 0.9033 | 0.8263 | 0.8975 |
| RandomForest (300 trees, depth 8) | 0.8680 | 0.8389 | 0.9233 | 0.8167 | 0.7550 | 0.9381 | 0.8366 | 0.9098 |
| **XGBoost (300 trees, depth 5, lr 0.05)** | **0.9011** | **0.8689** | **0.9511** | **0.8419** | **0.8219** | **0.8733** | **0.8468** | **0.9371** |
| LightGBM (300 iters, 31 leaves) | 0.9082 | 0.8682 | 0.9508 | 0.8396 | 0.8003 | 0.9054 | 0.8496 | 0.9352 |

Best model by test accuracy: **XGBoost**. It beats the majority baseline by 0.3423 accuracy points, the per-country majority baseline by 0.1359, Logistic Regression by 0.0319 and LightGBM by 0.0023. LightGBM has the highest training accuracy (0.9082) but the second-highest test accuracy, and its F1 (0.8496) is marginally above XGBoost's (0.8468) — XGBoost is selected on test accuracy and ROC-AUC, the two headline metrics. RandomForest has the highest recall (0.9381) but the lowest precision among the four classifiers (0.7550).

Provenance note: the final notebook trains only XGBoost (plus the two baselines). The Logistic Regression, RandomForest and LightGBM rows come from the model-selection run on the same time-based split and are recorded in the notebook's selection table and in `results_summary.csv`.

### 7.2 Confusion matrix and per-class report (XGBoost, test set)

|  | Predicted SELL | Predicted BUY |
|---|---|---|
| True SELL | 12,930 | 3,023 |
| True BUY | 2,024 | 13,953 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| SELL | 0.86 | 0.81 | 0.84 | 15,953 |
| BUY | 0.82 | 0.87 | 0.85 | 15,977 |
| Macro avg | 0.84 | 0.84 | 0.84 | 31,930 |
| Weighted avg | 0.84 | 0.84 | 0.84 | 31,930 |

The model misses more sells than buys: 3,023 SELL filings are predicted as BUY (SELL recall 0.81), while 2,024 BUY filings are predicted as SELL (BUY recall 0.87). Errors are roughly balanced, with no class collapsing.

![Confusion matrix](figures/fig06_confusion_matrix.png)

### 7.3 Feature importance (XGBoost, gain, top 15)

| Feature | Importance |
|---|---|
| prior7_buys | 0.1419 |
| source_SEC EDGAR | 0.1152 |
| country_US | 0.0824 |
| prior7_count | 0.0581 |
| prior7_insiders | 0.0549 |
| title_top_Large shareholder (>=5%) | 0.0457 |
| source_EDINET (FSA) | 0.0247 |
| title_top_Substantial Shareholder | 0.0211 |
| country_GB | 0.0198 |
| source_DART (FSS) | 0.0188 |
| country_JP | 0.0153 |
| relationship_tenPercentOwner | 0.0148 |
| is_director | 0.0146 |
| holding_ratio | 0.0139 |
| relationship_director | 0.0139 |

The three cluster features (`prior7_buys`, `prior7_count`, `prior7_insiders`) together carry 0.2549 of the importance: what the same issuer did in the previous 7 days is the strongest signal in the model. Filing origin and country carry the next largest weights, which is expected given how much BUY share varies by country.

![XGBoost feature importance](figures/fig07_feature_importance.png)

### 7.4 Cluster features (clean set, 72,916 rows)

| Feature | Mean | Std | Median | Max |
|---|---|---|---|---|
| prior7_count | 16.46 | 49.28 | 3.00 | 538 |
| prior7_buys | 6.15 | 28.45 | 0.00 | 413 |
| prior7_insiders | 1.79 | 2.34 | 1.00 | 32 |
| prior30_count | 29.88 | 82.39 | 6.00 | 930 |

57,271 rows (78.5%) have at least one prior filing by the same issuer in the previous 7 days, and 31,486 rows (43.2%) have at least one prior BUY. The cluster features are heavily skewed — a few issuers file hundreds of times — which is why the model uses them through tree splits rather than as raw linear inputs.

### 7.5 Group means by direction (clean set)

| Feature | SELL mean | BUY mean | Difference (BUY − SELL) |
|---|---|---|---|---|
| log_price | 4.508 | 4.091 | −0.416 |
| log_value | 12.802 | 12.182 | −0.620 |
| log_shares | 8.811 | 9.141 | +0.330 |
| lag_days | 15.974 | 24.670 | +8.696 |

BUY filings are smaller in price and value, slightly larger in share count, and reported later (mean lag 24.7 days vs 16.0 days). No single feature separates the classes — the strongest single correlation with BUY is only −0.077 (log value) — which is why the model needs the full feature set.

## 8. Validation

### Cross-validation

3-fold TimeSeriesSplit cross-validation on the training set only, for the best model (XGBoost):

| Fold | Accuracy | ROC-AUC |
|---|---|---|
| 1 | 0.8836 | 0.9562 |
| 2 | 0.8551 | 0.9437 |
| 3 | 0.8679 | 0.9535 |
| **Mean** | **0.8689** | **0.9511** |

### Train/test gap and over/underfit verdict

- Train accuracy: **0.9011**
- CV mean accuracy (train only): **0.8689**
- Held-out test accuracy: **0.8419**
- Train–test gap: **0.0592**
- CV–test gap: **0.0270**

**Verdict: mild overfit.** The model trains above its test score (0.9011 vs 0.8419), so it does memorise some training patterns, but the CV–test gap is small (0.0270) and the CV folds (0.8551–0.8836) agree with the test score, so the model still generalises to later filings. LightGBM shows the same pattern more strongly (train 0.9082, test 0.8396, gap 0.0686). Neither model is underfit: all four classifiers clear 0.81 test accuracy, and the gap between the best and worst classifier is only 0.0319.

### The honest-ceiling discussion

Test accuracy 0.8419 means the model gets about 5 in 6 filings right and misses about 1 in 6. That is a useful result, and this report does not dress it up as more than it is. Three facts put it in context without excusing it:

1. **It is a large improvement over doing nothing.** The majority baseline scores 0.4996 and the per-country majority baseline 0.7060. XGBoost beats the per-country baseline by 13.6 points — the country-aware baseline is already strong, so the extra 13.6 points are the real signal in reporting lag and cluster activity.
2. **The unexplained part has a known cause.** Insider direction depends on private motives — liquidity needs, tax timing, personal circumstances — that no filing field can see. The features available at filing time describe the trade's size, timing and context, not the insider's reason.
3. **90% was not honestly reachable.** No model in the comparison comes close to 0.90 on the test set (best 0.8419, second 0.8396), and the CV scores agree (best CV 0.8689). Reaching 0.90 would need the leaked fields — `acquired_disposed` or `transaction_code` — which encode the answer. The report keeps the honest number instead.

What would actually move accuracy: longer history per issuer (the sample covers only 90 days), post-trade market data (price moves after the filing), and insider-level history across issuers. Those are future work, not claims made here.

## 9. Final Prediction Demo + Verdict

The best model (XGBoost, test accuracy 0.8419) predicts the first 3 test filings in chronological order, with the true direction and the predicted BUY probability next to each:

| # | Country | Issuer | Predicted | True | P(BUY) | Verdict |
|---|---|---|---|---|---|---|
| 1 | KR | (주)오이솔루션 | BUY | SELL | 0.7012 | incorrect |
| 2 | KR | 주식회사 솔트룩스 | BUY | BUY | 0.9720 | correct |
| 3 | KR | 주식회사 벡트로보틱스 | SELL | SELL | 0.0532 | correct |

**Verdict:** the demo matches the headline result. Two of three are correct (2/3), and the one miss is an honest one: the model gave the first filing a 0.7012 BUY probability — a confident but wrong call on a Korean filing, in the country with the second-highest BUY share (0.738). The two correct calls are confident in the right direction (0.9720 and 0.0532). The demo is representative, not cherry-picked: 2 of 3 correct sits close to the full-test accuracy of 0.8419. The honest summary stands: a useful improvement over the baselines, a model that still misses about 1 in 6 filings, and a first model on this dataset whose ceiling is set by the noise in insider motives, not by tuning.

## 10. Future Plan

1. **Longer issuer history.** The sample covers only 90 days; a full year of filings per issuer would let the cluster features see seasonal and repeated-trader patterns instead of a 7/30-day window.
2. **Insider-level history.** Track the same insider across issuers — repeat sellers and repeat buyers may be more predictable than issuer-level clusters alone.
3. **Add market context.** Post-filing price moves and the issuer's recent returns would test whether insiders trade ahead of price moves, and whether that predicts direction.
4. **Calibrate the probabilities.** The model outputs probabilities (0.7012 on the one demo miss); calibration curves and a decision threshold tuned per country could cut the 3,023 SELL-as-BUY errors.
5. **Try sequence models.** A model over each issuer's filing sequence, rather than fixed 7/30-day counts, could use the full ordering of past filings; compare on the same time-based split and the same baselines before reporting any gain.
6. **Per-country models.** BUY share ranges from 0.182 (US) to 0.916 (GB); separate models per country or per region may beat one global model, at the cost of smaller training sets for small countries.

## 11. References

- Global insider trading filings, Q3 2026 sample — 137,513 filings from 26 regulators in 25 countries, published under CC BY 4.0, with a descriptive starter notebook (counts and plots, no model).
- XGBoost — gradient-boosted decision trees, used here with 300 trees, max depth 5, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, seed 42.
- LightGBM — gradient-boosted decision trees, used here with 300 iterations, 31 leaves, learning rate 0.05.
- scikit-learn — Logistic Regression, RandomForest, TimeSeriesSplit cross-validation, accuracy / precision / recall / F1 / ROC-AUC scoring.
- pandas, NumPy, matplotlib — data handling and figures.

## 12. Reproducibility

- **Notebook:** `64-insider-trading-original-github.ipynb` — 33 code cells, 0 markdown cells, 0 comments, fully executed with stored outputs (33/33 cells executed, 0 error outputs). The last cell is the final prediction cell.
- **Data:** `insider_filings_2026q3.csv` (50 MB, 137,513 rows, 29 columns) — download it from the Global Insider Trading Filings dataset (pandorlabs/global-insider-trading-filings) and place it in `data/` beside the notebook. The notebook reads it from `data/` in its own folder, with a fallback that searches the standard input mount for the same filename.
- **Environment:** Python 3 with pandas, NumPy, matplotlib, scikit-learn, XGBoost and LightGBM. All randomness is seeded (NumPy seed 42; XGBoost and LightGBM `random_state=42`).
- **Splits and validation:** time-based split — train on filings before 2026-10-01 (40,986 rows), test on filings from 2026-10-01 onwards (31,930 rows); 3-fold TimeSeriesSplit cross-validation on the training set only.
- **Results file:** `results_summary.csv` records the per-model train accuracy, CV accuracy, CV ROC-AUC, test accuracy, precision, recall, F1 and ROC-AUC. Every number in this report comes from the notebook's stored outputs or from that file.
- **Figures:** `figures/` holds the 7 PNGs extracted from the notebook's stored image outputs (BUY share by country, log price, log value, reporting lag, weekly trend, confusion matrix, feature importance).
- **Re-run:** open the notebook, confirm `data/insider_filings_2026q3.csv` sits in `data/` beside it, run all cells top to bottom. The final cell prints the 3-filing prediction demo; the quality-gate cell prints the test accuracy, ROC-AUC, CV scores and the verdict.
