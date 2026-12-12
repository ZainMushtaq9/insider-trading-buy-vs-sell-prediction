# Insider Trading: BUY vs SELL Prediction from Global Filings

Predicting whether an insider filing is a purchase or a sale, from 137,513 filings across 25 countries, using only information available at filing time — with reporting lag and recent cluster activity by the same issuer as the new features.

## Honest result

**XGBoost test accuracy = 0.8419 (ROC-AUC 0.9371, precision 0.8219, recall 0.8733, F1 0.8468)** on 31,930 held-out filings from October–November 2026. That is a useful result, but 90% was **not** honestly reachable on this target: insider direction is noisy, and the model beats the majority baseline (0.4996) by about 34 points and the per-country majority baseline (0.7060) by about 14 points. This is a binary classification task; accuracy, precision, recall, F1 and ROC-AUC are the metrics. The clean set after removing non-directional filings and unusable dates is 72,916 filings (BUY 47.05%, SELL 52.95%), split by time into 40,986 train rows (filed before 1 October 2026) and 31,930 test rows.

| Model | Train Acc | CV Acc | CV ROC-AUC | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| Majority baseline | — | — | — | 0.4996 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Per-country majority | — | — | — | 0.7060 | 0.6818 | 0.7732 | 0.7246 | 0.7484 |
| Logistic Regression (L2, C=1.0, balanced) | 0.8497 | 0.8223 | 0.9116 | 0.8100 | 0.7614 | 0.9033 | 0.8263 | 0.8975 |
| RandomForest (300 trees, depth 8) | 0.8680 | 0.8389 | 0.9233 | 0.8167 | 0.7550 | 0.9381 | 0.8366 | 0.9098 |
| **XGBoost (300 trees, depth 5, lr 0.05)** | **0.9011** | **0.8689** | **0.9511** | **0.8419** | **0.8219** | **0.8733** | **0.8468** | **0.9371** |
| LightGBM (300 iters, 31 leaves) | 0.9082 | 0.8682 | 0.9508 | 0.8396 | 0.8003 | 0.9054 | 0.8496 | 0.9352 |

Cross-validation (3-fold TimeSeriesSplit on the training set only): XGBoost CV accuracy 0.8689 (folds 0.8836, 0.8551, 0.8679), CV ROC-AUC 0.9511. The train–test gap is 0.0592 and the CV–test gap is 0.0270, so the verdict is **mild overfit**: the model trains above its test score, but the CV–test gap is small and the model still generalises to later filings. No model reached 90% honestly, so the best honest model (XGBoost) is retained and reported as-is.

Provenance note: the final notebook trains only XGBoost (plus the two baselines). The Logistic Regression, RandomForest and LightGBM rows in the table above come from the model-selection run on the same time-based split and are recorded in the notebook's selection table and in `results_summary.csv`; they were not retrained in the final notebook.

Two fields that look like perfect predictors were proven to leak the target and were excluded before modelling: `acquired_disposed` (A → 99.8% BUY, D → 100% SELL) and `transaction_code` (US code P is BUY-only, S is SELL-only, and several country codes are single-direction). The new features are reporting lag (days between transaction and filing) and 7/30-day cluster features built only from filings published earlier than the current filing, so no future information leaks in. The strongest single feature is `prior7_buys` (importance 0.1419): recent buying by the same issuer predicts more buying.

## Final prediction demo

The best model predicts the first 3 test filings in chronological order:

| # | Country | Issuer | Predicted | True | P(BUY) | Verdict |
|---|---|---|---|---|---|---|
| 1 | KR | (주)오이솔루션 | BUY | SELL | 0.7012 | incorrect |
| 2 | KR | 주식회사 솔트룩스 | BUY | BUY | 0.9720 | correct |
| 3 | KR | 주식회사 벡트로보틱스 | SELL | SELL | 0.0532 | correct |

Demo: **2 of 3 correct** — in line with the full-test accuracy of 0.8419, so the demo is representative, not cherry-picked.

## What is in this repo

- `64-insider-trading-original-github.ipynb` — the full notebook: 33 code cells, 0 markdown cells, fully executed with stored outputs. EDA, leakage proofs, cleaning, feature engineering, time-based split, baselines, four classifiers, TimeSeriesSplit validation, confusion matrix, feature importance and the final 3-filing prediction demo.
- `results_summary.csv` — per-model train accuracy, CV accuracy, CV ROC-AUC, test accuracy, precision, recall, F1 and ROC-AUC for the two baselines and all four classifiers.
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation (including the honest-ceiling discussion), prediction demo, future plan, references, reproducibility.
- `figures/` — 7 PNGs from the notebook's stored outputs.

## Data — not in this repo

The dataset file stays OUT of the repo: `insider_filings_2026q3.csv` is 50 MB, over the 25 MB web-upload cap for a single file. Download it from the Global Insider Trading Filings dataset (pandorlabs/global-insider-trading-filings) and place it in `data/` beside the notebook. The notebook reads it from `data/` in this repo, with a fallback that searches the standard input mount for the same filename.

## Figures

BUY share by country — the US buys in only 18.2% of its filings, the UK in 91.6%:

![BUY share by country](figures/fig01_buy_share_by_country.png)

Distribution of log price — heavily skewed, log-transformed for modelling:

![Distribution of log price](figures/fig02_log_price.png)

Distribution of log value — the same heavy tail in trade values:

![Distribution of log value](figures/fig03_log_value.png)

Reporting lag — median 3 days, but a long tail past 90 days (Brazil's median is 25 days):

![Distribution of reporting lag](figures/fig04_reporting_lag.png)

Filings per week and BUY share over time — September is the busiest month (48,232 filings):

![Filings per week and BUY share over time](figures/fig05_weekly_trend.png)

Confusion matrix — 12,930 true SELL and 13,953 true BUY correctly predicted; 3,023 SELL filings predicted as BUY, 2,024 BUY filings missed as SELL:

![Confusion matrix](figures/fig06_confusion_matrix.png)

XGBoost feature importance — recent buying by the same issuer (`prior7_buys`, 0.1419) leads:

![XGBoost feature importance](figures/fig07_feature_importance.png)

## How to run

1. Download the dataset (`insider_filings_2026q3.csv`, 137,513 filings, 29 columns) from the Global Insider Trading Filings dataset and place it in `data/` beside the notebook.
2. Python 3 with pandas, NumPy, matplotlib, scikit-learn, XGBoost and LightGBM.
3. Run all cells top to bottom. The quality-gate cell prints the test accuracy, ROC-AUC, CV scores and the verdict; the last cell prints the 3-filing prediction demo.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **Project page:** [Insider Trading Buy Vs Sell Prediction](https://zainmushtaq9.github.io/projects/insider-trading-buy-vs-sell-prediction.html) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)
