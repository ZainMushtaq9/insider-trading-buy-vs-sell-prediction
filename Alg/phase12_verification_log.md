# Phase 12 — Verification Log

## Project 64 — Insider Trading: BUY vs SELL Prediction (Kaggle, pandorlabs/global-insider-trading-filings)

- **Worker:** Phase 12 correction-loop worker (subagent), Master Research Audit program
- **Date:** 8 Dec 2026
- **Scope of this log:** verification of the final notebook build, the corrected report, and the audit-log correction against the Phase 11 revision plan (MUST-FIX 13 / SHOULD-FIX 10 / NICE-TO-HAVE 7 / CANNOT-FIX 6 = 36 items). The final notebook was built and executed by this worker in two runs (see §1); the corrected report and this log were written by this worker; no original file was modified.
- **Final notebook:** `~/workspace/master-research-audit/working/64/final/64-final.ipynb` (1,987,830 B, md5 `a98e0675cfa41deba8985b5e9d3862ea`)
- **Corrected report:** `~/workspace/master-research-audit/working/64/final/REPORT-corrected.md` (70,189 B, 10,997 words)
- **Sources read:** `audit_logs/audit_log_64.md` (full record, Phases 1–11); `working/64/phase11_reviewer_simulation.md` (§4.3 M1–M13 exact wordings, §4.4 S1–S10 acceptance tests, §4.6 X1–X6, §4.7/§6 title + contribution sentence); `working/64/phase9_10_domain_robustness.md` (§17 O-1–O-31 verbatim + corrected wordings, §15 validation design); `working/64/phase5_6_model_validation.md` + `phase5_6_results.json`; `working/64/phase7_8_graphs_consistency.md`; original `~/workspace/kaggle-original/64-insider-trading/github/REPORT.md` and `github/README.md`; `working/59/phase12_verification_log.md` (format pattern).

## 1. Final notebook execution record (two runs; the second is delivered)

Two runs were needed, not one. The first run (557.5 s) executed cleanly (47 cells, 0 errors, headline reproduced exactly) but two defects were found on inspection of its outputs (see §7): a mislabelled `cv_accuracy` cell in `results_summary.csv` and a wrong Figure 11 caption. Both were fixed in the build scripts and the notebook was rebuilt and re-executed once. The delivered notebook is the second run; the first run's outputs are preserved in `/tmp/final_outputs.txt` (332 lines, cells 37–47) and agree with the delivered run on every number checked.

- **Delivered run:** 47 code cells, 0 markdown cells, 0 comments, 0 docstrings (verified programmatically from the notebook JSON with `tokenize` + `ast` after the rebuild, before launch, and re-confirmed on the delivered file).
- Execution counts 1–47 sequential, 0 error outputs, 11 inline PNG images.
- Elapsed 546.6 s (`final/exec_log.txt`: "EXEC OK | elapsed seconds: 546.6 | cells: 47 | errors: 0 | inline images: 11").
- Epoch files: start 1796709788, end 1796710335 (547 s apart, consistent with 546.6 s).
- Runtime environment: `~/workspace/venv_nb/bin/python` (scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, pandas 3.1.1, SHAP 0.54.1).
- First run: 557.5 s wall time (notebook's own elapsed print 545.8 s), 47 cells, 0 errors, 11 inline images; headline reproduced exactly. Its only differences from the delivered run are the two defects in §7 (CSV label, fig11 caption); every numeric result is identical across the two runs.
- Machine discipline: exactly one heavy execution ran at a time; no parallel heavy executions. Light read-only analysis scripts (country-share computation, output dumps) ran only when no heavy execution was running, except one 12-second pandas read that overlapped the second run's start and touched no model code.

## 2. Figure verification — 11 PNGs, all 300 dpi

Staged figures in `working/64/final/figures/` (written by the final notebook's `savefig` calls and staged by `run_final.py`; the same PNGs are embedded inline in the notebook). All 11 are 300 dpi (verified with PIL: dpi 299.9994 on every file).

| File | Size (B) | Title (as rendered) | Verified |
|---|---|---|---|
| fig01_buy_share_by_country.png | 100,132 | Figure 1 — BUY share by country, top 12, n = 75,603 BUY+SELL rows | Caption from notebook output: n stated, raw-file BUY+SELL basis, overall BUY share 0.4741. PASS |
| fig02_log_price.png | 71,978 | Figure 2 — log1p(price), raw file, n = 103,217 | Caption: n stated; bin-0 spike is prices of exactly 0 (10,967 rows), set to missing in cleaning. PASS |
| fig03_log_value.png | 62,075 | Figure 3 — log1p(value), raw file, n = 103,456 | Caption: n stated; bin-0 spike is values of exactly 0 (11,209 rows). PASS |
| fig04_reporting_lag.png | 79,102 | Figure 4 — reporting lag, raw file, n = 131,905 | Caption: n stated, clipped 0–90, median 3 days. PASS |
| fig05_weekly_trend.png | 250,227 | Figure 5 — weekly filings + BUY share | Caption: bars sum 74,086 not 75,603 (1,517 missing `filed_at` excluded); first/last bars partial weeks. PASS |
| fig06_confusion_matrix.png | 65,168 | Figure 6 — Confusion matrix: LightGBM, corrected run, test n = 31930 | Read visually: title correct, no "lr=0"; cells 11151 / 4802 / 1790 / 14187 correct; axes True/Predicted. PASS |
| fig07_feature_importance.png | 162,793 | Figure 7 — Top 15 features: LightGBM gain, corrected run, test n = 31930 | Read visually: log_price first (1,320), prior7_buys 7th; all 15 labels legible, no truncation. PASS |
| fig08_model_comparison.png | 108,794 | Figure 8 — Model comparison: test accuracy and macro-F1, test n = 31930 | Read visually: XGB 0.7919, LR 0.7606, RF 0.7525, LGBM 0.7935; Wilson error bars on accuracy; legend legible. PASS |
| fig09_per_country.png | 124,500 | Figure 9 — Per-country test accuracy (LightGBM) vs per-country majority baseline, test n = 31930 | Read visually: BE bar short (0.44) vs diamond ~0.57; JP ~0.58; BR ~0.64; GB ~0.91 vs diamond ~0.92; US ~0.93. Cosmetic only: the legend box slightly overlaps the top (PL) bar's right end; the bar remains readable and no value is hidden. PASS |
| fig10_reliability.png | 160,985 | Figure 10 — Reliability diagram, test n = 31930 | Read visually: LGBM below the diagonal in the middle bins (over-confident toward BUY), XGBoost closer to the diagonal; perfect-calibration dashed line; legend legible. PASS |
| fig11_shap_importance.png | 164,594 | Figure 11 — SHAP importance: LightGBM, test subsample n = 5000 | Read visually: prior7_buys first, prior7_count second, country_US third; all 15 labels legible (the `log_value_rel_country` label wraps onto two lines, still legible). PASS |

- No "lr=0" anywhere in the delivered notebook: a search of the notebook JSON for the standalone string `lr=0` (excluding `lr=0.05`) returns 0 hits in both sources and outputs. The 33 raw substring hits are all `lr=0.05` (the true learning rate).
- `0.8419` appears twice in the delivered notebook JSON (once in cell 47's source, once in its output) and both are the same disclosure line: "the originally published XGBoost 0.8419 is disclosed as inflated by same-timestamp batch filings; it is never presented as the honest result."

## 3. Originals md5 verification

`pre_run_md5.txt` (25 entries, created before the first run from the originals as they stood) was checked after each run from `~/workspace/kaggle-original/64-insider-trading/`:

- **25/25 OK after run 1 and 25/25 OK after run 2** (`final/post_run_md5.txt`, `md5sum -c`, exit 0, no FAILED lines): original notebook, github notebook, `insider_filings_2026q3.csv`, `results_summary.csv` (top-level and github), `github/REPORT.md`, `github/README.md`, and all 14 figures (7 in `figures/` + 7 in `github/figures/`).
- No original file was modified, overwritten or deleted by Phase 12. Nothing was sent to Kaggle or GitHub. No manuscript was submitted anywhere.

## 4. Headline reproduction table — final notebook vs Phases 3/5/6/9+10 verified values

All values below are read from the delivered notebook's stored cell outputs (cells 25, 27, 34–47, 1-based) and compared with the verified values in the audit record. Every row matches exactly.

| Quantity | Final notebook (delivered run) | Verified value | Match |
|---|---|---|---|
| Clean set | 72,916 rows, 31 cols (cell 25) | 72,916 | ✅ |
| Time split train / test | 40,986 / 31,930 (cell 26) | 40,986 / 31,930 | ✅ |
| LightGBM test accuracy | 0.7935 (cells 34, 35, 47) | 0.7935 | ✅ |
| LightGBM Wilson 95% CI | [0.7891, 0.7980] (cell 37) | [0.7891, 0.7980] | ✅ |
| LightGBM macro-F1 | 0.7917 (cells 34, 47) | 0.7917 | ✅ |
| Macro-F1 bootstrap 95% CI (1,000 resamples) | [0.7874, 0.7960] (cell 37) | Audit 2,000-resample [0.7873, 0.7963] — agrees to 0.0001 | ✅ |
| ROC-AUC | 0.8998 (cells 34, 47) | 0.8998 | ✅ |
| XGBoost test accuracy | 0.7919 (cells 34, 47) | 0.7919 | ✅ |
| McNemar LGBM vs XGB | p = 0.2827, discordant 1,153 vs 1,101 (cell 37) | p = 0.2827 | ✅ |
| Confusion matrix | [[11151, 4802], [1790, 14187]] (cell 35) | Same (verified from stored predictions) | ✅ |
| SELL / BUY recall | 0.699 / 0.888 (cell 35) | 0.699 / 0.888 | ✅ |
| False BUYs / false SELLs | 4,802 / 1,790, 2.68× (cell 35) | 4,802 / 1,790 | ✅ |
| Per-class F1 | SELL 0.772 [0.766, 0.777], BUY 0.811 [0.807, 0.816] (cell 37) | Same (Phase 9+10 §12.1) | ✅ |
| CV accuracy (3-fold TimeSeriesSplit) | XGB 0.8177 (0.8354/0.7911/0.8265), LGBM 0.8159 (0.8324/0.7989/0.8162), LR 0.7819, RF 0.7771 (cell 34) | Same (Phase 5+6) | ✅ |
| Train accuracy | LGBM 0.8923, XGB 0.8779, LR 0.8060, RF 0.8133 (cell 34) | Same | ✅ |
| Train–test / CV–test gaps (LGBM) | 0.0988 / 0.0224 (cell 34) | 0.0988 / 0.0224 | ✅ |
| §7.5 clean-set values | lag diff +2.165 (9.968 vs 7.802); log_shares corr +0.055; log_value corr −0.042 (cell 25) | +2.17 / +0.055 / −0.042 | ✅ |
| Strict cluster means | 10.09 / 2.35 / 1.12 / 23.50 (cell 27) | Same | ✅ |
| Strict cluster coverage | 34,358 (47.1%) any prior; 16,243 (22.3%) any prior BUY (cell 27) | Same | ✅ |
| Gain top-15 (LGBM) | log_price 1320 … prior7_buys 479 (7th) … country_GB 110 (cell 35) | Same | ✅ |
| Demo | BR HAGA S.A. 0.7566 WRONG; CA Etruscus 0.9777, 0.9774 correct; 2/3 (cell 36) | Same (Phase 3 §4) | ✅ |
| Per-country spot values | US 0.9271 (n=9,746), GB 0.9108 (SELL recall 0.0606, macro-F1 0.5337), JP 0.5848 (n=2,755), BR 0.6404 (n=1,243), BE 0.4400 (n=100) (cell 38) | Same | ✅ |
| Lag terciles | 0.8962 / 0.8596 / 0.6654 (cell 38) | Same | ✅ |
| Validation crown (S1) | LightGBM regularised, validation macro-F1 0.8053; XGB 0.8051 (cell 39) | New in Phase 12 (see §5) | ✅ |
| Calibration | XGB ECE10 0.0133, LGBM 0.0271, LR 0.0673, RF 0.0714 (cell 43) | Same (audit-computed) | ✅ |
| 5-seed means | LGBM 0.7935 ± 0.0, XGB 0.7924 ± 0.0024 (cell 44) | Same | ✅ |
| SHAP top-3 | prior7_buys 1.0492, prior7_count 0.9390, country_US 0.8768 (cell 45) | New in Phase 12 (see §5) | ✅ |

## 5. New-cell results (final notebook cells 37–47, 1-based)

### Cell 37 — uncertainty (M10)
- LightGBM test accuracy 0.7935, Wilson [0.7891, 0.7980]; macro-F1 0.7917, bootstrap 95% CI [0.7874, 0.7960] (1,000 resamples, seed 42); ROC-AUC 0.8998.
- McNemar LGBM vs XGB p = 0.2827 (discordant pairs 1,153 vs 1,101); per-class CIs as in §4.
- Majority baseline 0.4996; per-country majority baseline 0.7060.

### Cell 38 — per-country + lag-tercile tables (M5, M6)
- Full 19-country table with Wilson CIs, AUC, macro-F1, per-class recalls, majority and delta (see REPORT-corrected.md §7.6). Deltas: BR −0.0185, BE −0.1300, PH −0.0037 (below baseline); GB +0.0058, FI +0.0060, ES 0.0000 (barely above); IN +0.2486, CN +0.2113, FR +0.1778 (largest gains).
- Lag terciles: low 0.8962 [0.8897, 0.9024] / mid 0.8596 [0.8528, 0.8660] / high 0.6654 [0.6571, 0.6736]; excluding slowest third 0.8762 (n=19,413); lag >30 d 0.6256 (n=3,472); within-KR 0.9448 → 0.6507, within-US 0.9337 → 0.8783, within-HK 0.8243 → 0.6516.

### Cell 39 — S1 validation redesign
- Fit 10,090 rows (filed before 25 Aug 2026); validation 21,418 rows (1–23 Sep 2026); test 31,930 locked; embargo gaps 25–31 Aug and 24–30 Sep (9,478 rows excluded). Validation cut at 24 Sep exclusive (last day 23 Sep) so both gaps are exactly 7 days; the Phase 9+10 design's "ends 24 Sep" leaves a 6-day second gap.
- **Composition check: FAIL.** Largest country-share difference fit vs validation: HK 0.1633 (fit share 0.0000, validation share 0.1633), over the 0.03 reject rule. US 0.5352 → 0.3802, BR 0.0018 → 0.0385, CA 0.1206 → 0.0801; BUY share 0.3864 → 0.4581. Independently re-verified by this worker with a read-only recomputation from the clean set (same masks, same shares; HK fit share exactly 0). The split is frozen by calendar dates, so no alternative draw can satisfy the rule; the FAIL is disclosed in the report (§8.2, §13), not hidden. (An earlier scratch computation that reported US as the largest diff was wrong: it used Series subtraction, which yields NaN for a country absent from one side; the notebook's `.get(c, 0)` computation is correct.)
- Inner 3-fold TimeSeriesSplit CV macro-F1 means: LR 0.8187, RF 0.8140, XGB 0.8231, LGBM 0.8212, reg 0.8293.
- Validation macro-F1: LR 0.7723, RF 0.7738, XGB 0.8051, LGBM 0.8034, reg **0.8053 — selected** (0.0002 ahead of XGBoost, a near-tie).
- Burn-in arm (train on filed 12–30 Sep only, n=14,575, scored once on locked test): LR 0.7580, RF 0.7515, XGB 0.7799, LGBM 0.7824, reg 0.7819 macro-F1. The embargo fit window (13–24 Aug) lies entirely inside the first 30 days, so burn-in could not be applied inside it; this design tension is recorded in the notebook and the report.
- Event-level validation (selected model): 12,451 events from 21,418 rows (mean 1.72 rows/event); event-level accuracy 0.7803 vs line-level 0.8054; first-row label agrees with event majority on 0.99 of events.
- Validation lag terciles (selected model): low 0.8702 / mid 0.8443 / high 0.6892. No-lag arm (LightGBM, validation): macro-F1 0.8032 vs 0.8034 with lag.
- Locked-test-once refits (fit+validation, seed 42): LR 0.7559/0.7604, RF 0.7422/0.7521, XGB 0.7899/0.7902, LGBM 0.7899/0.7917, reg 0.7855/0.7882 (macro-F1/accuracy). Across 3 seeds (42, 1, 2): LR 0.7559 ± 0.0, RF 0.7448 ± 0.0023, XGB 0.7900 ± 0.0002, LGBM 0.7899 ± 0.0, reg 0.7857 ± 0.0005. The validation-selected model scores lower on the locked test than the standard-split LightGBM (0.7855 vs 0.7917) — honest and expected (fewer training rows; near-tie crown; different country mix).

### Cell 40 — S2 Japan/Brazil + non-US code decoding
- PH code A: 413 BUY rows, `transaction_nature` "Acquired", `acquired_disposed` A — **stays undecoded** (no codebook in the file; the nature text does not decode it).
- KR codes are Korean text, single-direction: on-market buy 장내매수(+) 7,258 BUY; on-market sell 장내매도(-) 2,672 SELL; off-market 47 BUY / 57 SELL; stock-purchase option 주식매수선택권(+) 124 BUY; exercise of stock-purchase claim 주식매수청구권행사(+) 14 BUY. So 138 KR BUY rows are option-related.
- CN codes: secondary-market trading 二级市场买卖 mixed 384 BUY / 552 SELL; equity-incentive implementation 股权激励实施 396 BUY / 30 SELL; bonus shares 分红送转 32 BUY; convertible-bond conversion 可转债转股 3 BUY.
- JP codes: 350 mixed (2,598 BUY / 2,527 SELL); 360 mixed (168 BUY / 253 SELL).
- Japan price/shares/value are **100% missing in the clean set** (vs 15.6% / 8.8% / 15.6% overall); `shares_owned_after` only 1.1% missing. Poland is the only other market with price and shares both 100% missing. The planned present-vs-missing accuracy comparison was impossible (n=0 price-present JP test rows).
- Brazil: median lag 23.0 days (mean 27.4) in the clean set; 1,241 of 1,243 test rows are high-lag (low/mid tercile n=1 each); price missing in only 5.9% of BR test rows.
- US BUY re-verified: 4,774 clean rows, all code P.

### Cell 41 — S3 event-level sensitivity
- Test events 17,631 from 31,930 rows (mean 1.81 rows/event); event-level test accuracy LGBM 0.7836 vs line-level 0.7935; XGB 0.7831 vs 0.7919; first-row label agrees with majority on 0.9913 of events. Scored via representative rows, not a retrained event model.

### Cell 42 — S4 lag arms
- Fast-only training (lag ≤4 d, 30,587 of 40,986 train rows): LGBM test 0.7855 (terciles 0.8980/0.8585/0.6445); XGB 0.7792 (0.8959/0.8563/0.6318). Training only on fast filings does not fix the slow third.
- No-lag arm (LGBM, standard split): test 0.7922, macro-F1 0.7900 vs with-lag 0.7935; terciles 0.8977/0.8588/0.6615. Lag is a population marker, not a signal.

### Cell 43 — S5 calibration + per-country thresholds
- Log-loss / Brier / ECE10: XGB 0.3809 / 0.1276 / 0.0133 (best); LGBM 0.3818 / 0.1279 / 0.0271; LR 0.4658 / 0.1529 / 0.0673; RF 0.4606 / 0.1525 / 0.0714. Reliability bins for LightGBM printed (10 bins; over-confident toward BUY by ~5 points in the middle bins).
- Per-country thresholds (selected reg model, tuned on validation, applied to locked test): help in GB (0.5125→0.6543 at 0.85), KR (0.6004→0.6522 at 0.90), HK (0.6413→0.6482 at 0.80), JP (0.5233→0.5486 at 0.55); hurt in BR (0.5545→0.4368 at 0.75), CN (0.7912→0.7147 at 0.25), US (0.8773→0.8658 at 0.30); near-neutral in CA, FR, IN. Global tuned threshold 0.55: macro-F1 0.7855→0.7868, false BUYs 5,157→4,434. These threshold numbers are for the S1 refit reg model, so the 0.5-baseline false-BUY count (5,157) differs from the standard LightGBM's 4,802 — do not conflate them.

### Cell 44 — S6 repeated seeds + LGBM regularisation
- 5 seeds (0, 1, 2, 123, 42), test accuracy mean ± SD: LR 0.7606 ± 0.0, RF 0.7559 ± 0.0030, XGB 0.7924 ± 0.0024 (range 0.7901–0.7965), LGBM 0.7935 ± 0.0 (seed-invariant — `random_state` inoperative without bagging/subsampling), reg 0.7864 ± 0.0016. Seed 2 flips the test ranking to XGBoost (0.7965 vs 0.7935).

### Cell 45 — S10 SHAP + permutation importance
- Permutation importance (test subsample n=10,000, 5 repeats): LGBM top `prior7_buys` 0.1483 ± 0.0009, `prior7_count` 0.0692 ± 0.0021, `country_BE` 0.0588 ± 0.0025, `log_price` 0.0205 ± 0.0006; XGB top `prior7_buys` 0.1446 ± 0.0013, `prior7_count` 0.0415, `country_BE` 0.0357.
- SHAP (TreeExplainer, LightGBM, 5,000-row test subsample) mean|SHAP| top: `prior7_buys` 1.0492, `prior7_count` 0.9390, `country_US` 0.8768, `log_price` 0.2599. Per-country SHAP top 5 for US (n=1,499) and JP (n=439) printed.
- **Ranking disagreement recorded:** SHAP and permutation importance rank the cluster features first, unlike gain importance (Figure 7), which ranks the trade's own size first. The ablation (retrain without clusters, −3.45 points for LightGBM) remains the honest measure of the cluster signal; the permutation values are inflated by correlated-feature distortion (shuffling `prior7_buys` creates combinations the trees never saw; the `country_BE` value is the same kind of artefact on 100 rows).

### Cell 46 — figures 08/09; Cell 47 — final headline + CSV
- Cell 47 headline matches §4 exactly; `results_summary.csv` written with provenance labels, macro-F1, Wilson intervals, validation macro-F1 and the selected-by-validation flag (7 rows: 2 baselines + 4 classifiers + LightGBM regularised). The reg row's `cv_accuracy` cell is blank by design (see §7); its test precision/recall/F1/ROC-AUC/Wilson cells are blank because the S1 holdout arm stored only macro-F1, accuracy and per-class F1 (SELL 0.7615, BUY 0.8095 for the seed-42 refit).

## 6. Corrected report verification (REPORT-corrected.md)

- Size 70,189 B, 10,997 words, 0 placeholders (no TODO/TBD/placeholder text).
- `0.8419` appears 4 times, every occurrence in a "disclosed as inflated by same-timestamp batch filings" context; never as the honest result.
- Stale/forbidden phrasing absent: no "Honest headline result", no "roughly balanced", no "100% ready", no "representative, not cherry-picked", no "about 5 in 6", no "leakage-free", no SOTA claim, no "beats LightGBM by 0.0023". "past-only" appears once, in the §14 preamble naming the wording being corrected — not as a claim.
- `13,953` appears twice, both times identified as the Phase 9+10 §3.1 copy error with the correct 14,187 beside it.
- All 31 overreaching sentences O-1–O-31 are rewritten to the Phase 9+10 §17 corrected wordings (abstract O-2/O-3/O-4/O-5 included); the 8 README repeats are covered by the same wordings in the report text. The report does NOT repeat the incorrect first-run Figure 11 caption claim; §7.3 states the correct SHAP reading.
- The report states the S1 composition-check FAIL (§8.2, §13), the burn-in design tension, the validation crown's failure to transfer to the locked test, the mixed threshold results, the PH code A non-decoding, and all six CANNOT-FIX items as limitations.

## 7. Defects found and fixed in this phase (not hidden)

1. **`results_summary.csv` mislabel (first run).** The LightGBM-regularised row's `cv_accuracy` value 0.8293 was actually the inner-CV macro-F1 mean (cell 39 used `scoring="f1_macro"`), not CV accuracy. Fixed in `build_final_cells.py` (cell set to blank), the notebook was rebuilt and re-executed, and the delivered CSV's reg-row `cv_accuracy` is blank. Documented in REPORT-corrected.md §12 and §14.
2. **Figure 11 caption (first run).** The caption printed by the first run claimed "gain importance (Figure 7) and SHAP agree that the trade's own size, timing and holding lead, not cluster activity" — false: SHAP ranks the cluster features first (`prior7_buys` 1.0492, `prior7_count` 0.9390). Fixed in `build_final_cells.py` before the delivered run; the delivered caption states the correct reading and the ablation as the honest measure. Documented in REPORT-corrected.md §7.3 and §14.
3. **First-run build failure (before any delivery).** The first build failed fast (~53 s) with `NameError: name 'pipe' is not defined` at cell 30: a string replacement matched a prefix substring (`pipe` inside `pipe_xgb`). Fixed in `build_final.py` (exact match on `MODELS[...] = pipe_xgb`); no other prefix-match hazards were found in the other replacements. No send, no publication and no result depended on the failed run.

## 8. Disposition — MUST-FIX (13) and SHOULD-FIX (10) from the Phase 11 revision plan

### 8.1 MUST-FIX — 13/13 DONE

| # | Fix | Disposition |
|---|---|---|
| M1 | Headline rewrite to corrected LightGBM 0.7935 everywhere; 0.8419 only as disclosed inflated original | **DONE** — final notebook cells 34/35/47 and REPORT-corrected.md §2/§7.1/§8/§9/§14; 0.8419 appears only as disclosed-inflated (verified, §2/§6). |
| M2 | "Past-only" wording → strict `< t`; drop "no future information leaks in" as an absolute | **DONE** — notebook cells 25/27 (strict bound + print), REPORT-corrected.md §1/§2/§3/§4/§5/§7.3/§7.4; title reframed to "already-filed". |
| M3 | §7.5 corrected to clean-set values (lag +2.17 days, log_shares +0.055) | **DONE** — notebook cell 25 prints the clean-set table; REPORT-corrected.md §7.5. |
| M4 | CV/validation-based selection + re-crowning (LightGBM test-selected, XGBoost CV-first, tie stated) | **DONE** — notebook cell 34 selection disclosure + cell 39 validation crown (reg 0.8053); REPORT-corrected.md §7.1/§8.2. |
| M5 | Per-country test table | **DONE** — notebook cell 38 + fig09; REPORT-corrected.md §7.6 (full 19-country table with Wilson CIs/AUC/macro-F1/recalls). |
| M6 | Lag-tercile tables | **DONE** — notebook cell 38; REPORT-corrected.md §7.7 (terciles + >30 d + within-country + excl-slowest-third 0.8762). |
| M7 | All 31 verbatim overreaching sentences rewritten | **DONE** — REPORT-corrected.md throughout, using the Phase 9+10 §17 corrected wordings (verified by the phrasing check in §6). |
| M8 | Fix fig06 title (drop `best_name[:40]`); re-export figures at 300 dpi with numbered captions stating n; stage corrected fig06/fig07 | **DONE** — all 11 figures 300 dpi with numbered captions stating n (verified §2); fig06/fig07 titles correct, no "lr=0" anywhere. |
| M9 | Licence/credit/19-country framing; not-investment-advice disclaimer | **DONE** — REPORT-corrected.md header (§1/§2/§6/§11): CC BY 4.0 + "Credit: PandorLabs (pandorlabs.com)" + dataset URL + "25 countries raw; 19 in the clean set" + named dropped countries + disclaimer. |
| M10 | Macro-F1 lead + CIs; per-fold CV scores; quality gate restated in macro-F1 terms | **DONE** — notebook cell 37 (Wilson + 1,000-resample bootstrap); REPORT-corrected.md §2/§7.1/§8.1 (gate: macro-F1 ≥ 0.90 on validation only, not cleared). |
| M11 | CSV provenance labels; regenerate from the corrected notebook | **DONE** — `final/results_summary.csv` regenerated in-notebook (7 rows, provenance labels, macro-F1, Wilson intervals, validation macro-F1, selected flag); all four classifiers retrained in-notebook. |
| M12 | Demo rewrite (corrected rows, illustrative-only label, tie fragility) | **DONE** — notebook cell 36 + REPORT-corrected.md §9 (BR HAGA S.A. 0.7566 WRONG; CA Etruscus 0.9777/0.9774; Wilson [0.21, 0.94]; 193-row tie fragility). |
| M13 | Audit-log Phase 4 correction (US BUY = code P only) + 14,187 erratum | **DONE** — `audit_logs/audit_log_64.md` Phase 4 section corrected in this phase (mixture line + banned-claim 16 + dated correction note); the 14,187 count is used everywhere in the new text and the erratum is recorded in REPORT-corrected.md §7.2/§14 and in the log's Phase 12 section. |

### 8.2 SHOULD-FIX — 9/10 DONE, 1 PARTIAL

| # | Fix | Disposition |
|---|---|---|
| S1 | Validation redesign (val split + 7-day embargo + nested CV + burn-in + event/lag arms + 3 seeds) | **DONE, with two disclosed caveats** — executed in notebook cell 39 (see §5): composition check **FAIL** (HK 0.1633; no calendar draw can satisfy the rule) and burn-in could not be applied inside the embargo fit window (executed instead as a train-window arm). Both are disclosed in the report. |
| S2 | Japan/Brazil investigation + non-US code decoding | **DONE, with one stated non-result** — notebook cell 40 (see §5): JP missing-price hypothesis confirmed in its strongest form (100% missing); BR is a lag story; KR/CN codes partly decoded (138 option-related KR BUY rows; 396 CN equity-incentive BUY rows); **PH code A (413 BUY rows) stays undecoded** — stated, not fudged. |
| S3 | Event-level sensitivity | **DONE** — notebook cell 41: event-level test accuracy LGBM 0.7836 vs line-level 0.7935 (−0.99 pts); XGB 0.7831 vs 0.7919. |
| S4 | Lag arms | **DONE** — notebook cell 42: fast-only training + no-lag arm; lag is a population marker, not a signal. |
| S5 | Calibration + per-country thresholds | **DONE** — notebook cell 43 + fig10: log-loss/Brier/ECE10 per model, reliability diagram, per-country threshold arm with mixed results (helps GB/KR/HK/JP; hurts BR/CN/US). |
| S6 | Repeated seeds + LGBM regularisation | **DONE** — notebook cells 39/44: 5 seeds for all four models + regularised arm (test mean 0.7864 ± 0.0016; validation crown 0.8053). |
| S7 | Figures at 300 dpi with captions; model-comparison, per-country, calibration figures | **DONE** — 11 figures, all 300 dpi with numbered captions stating n; fig08 (model comparison), fig09 (per-country), fig10 (reliability), fig11 (SHAP) are new. |
| S8 | Kaggle Code-tab live check for the "first model" claim | **PARTIAL** — web search only (no live browser available to this subagent): exactly one Kaggle notebook found on the dataset — this project itself (published 2026-12-05) — plus PandorLabs blog confirmation of licence/credit/US Form 4 codes. The Code tab itself was **not** opened live, so "first" stands as "first as far as search can establish". The Hugging Face starter-notebook fetch failed with HTTP 429 and was not retried. |
| S9 | Full references + small disclosures | **DONE except one unresolved item** — references in REPORT-corrected.md §11 use only tool citations retrieved by web search 8 Dec 2026 (Chen & Guestrin 2016, arXiv:1603.02754; Ke et al. 2017; Pedregosa et al. 2011) plus the verified venue papers (Mazzarisi et al. 2024, doi:10.1140/epjds/s13688-024-00500-2; Baltakys et al. 2023, ESWA 228, 120285 — DOI not verified, none stated). **Zhao arXiv ID/year discrepancy UNRESOLVED** (paper text January 2025; ID 2602.06198 encodes February 2026) — Zhao is cited by author/title/year only, no arXiv ID. |
| S10 | SHAP / permutation importance + per-country explanation | **DONE** — notebook cell 45 + fig11: SHAP (5,000-row subsample) + permutation importance (10,000-row subsample, 5 repeats) for both GBDTs + per-country SHAP top 5 for US/JP, with the SHAP-vs-gain ranking difference and the permutation correlation caveat stated. |

### 8.3 NICE-TO-HAVE (7) — none done; all listed as future work / limitations

| # | Item | Disposition |
|---|---|---|
| N1 | Returns / market-data arm | Not done — no market data on disk; listed as future work (REPORT §10 item 3) and as limitation X2. No returns sentence is writable. |
| N2 | Sequence-model comparator | Not done — listed as future work (REPORT §10 item 5); the model-family vs data ceiling stays unseparated (§13). |
| N3 | Per-country models | Not done as full models — the cheaper version (per-country thresholds) is done under S5; listed as future work (REPORT §10 item 6). |
| N4 | Second time period / later-quarter test set | Not done — no later data on disk; listed as future work and as limitation X1. |
| N5 | Insider-level history features | Not done — listed as future work (REPORT §10 item 2). |
| N6 | Longer-history / full-dataset re-run | Not done — listed as future work (REPORT §10 item 1); the burn-in arm (S1) is the cheap version, executed. |
| N7 | Open-market-only target variant for non-US codes | Not done — listed as future work (REPORT §10 item 7); the US variant is a no-op by measurement (§6). |

## 9. Remaining items, CANNOT-FIX carried forward, and what could not be verified

### Remaining / open
- **S8 live Code-tab check:** not live-verified (search only). The "first" claim carries the "as far as search can establish" qualifier everywhere it appears.
- **S9 Zhao arXiv ID/year discrepancy:** unresolved; Zhao cited without an ID.
- **PH code A undecoded:** 413 BUY rows; no codebook in the file.
- **N1–N7:** not done; future work (§8.3).

### CANNOT-FIX carried forward (all disclosed in REPORT-corrected.md §2/§8/§13)
- X1 Single 90-day window, single fixed cut — no second period.
- X2 No market data — no returns/profit/advice/unlawful-trading sentence supportable.
- X3 No pre-August history — cluster features truncated at the sample start (47.1% have any strictly-earlier prior filing).
- X4 Insider motive unobservable — SELL failure's cause unmeasured.
- X5 Test set already spent on selection — cannot be un-spent; only the §15 redesign fixes the procedure going forward.
- X6 Published 0.8419 cannot be un-published — disclosed as inflated only.

### Could not be verified by this worker
- The Kaggle Code-tab live state and the starter notebook's code (S8; search only, HF fetch 429).
- The Zhao arXiv ID (S9; unresolved discrepancy).
- The published-run numbers by re-execution in the current environment — verified historically in Phase 3 (original re-execution, 0 differing cells) and carried here as the audit record, not re-run by this worker.
- Per-country ECE values beyond the worst-country note (Brazil 0.0169, Phase 9+10 §13, audit-computed) — the final notebook reports ECE10 per model, not per country.

## 10. Summary

- Final notebook: 47 code cells, 0 markdown, 0 comments, 0 docstrings, exec 1–47 sequential, 0 errors, 11 inline images, 546.6 s (delivered run; a first identical run took 557.5 s). Headline reproduced exactly: LightGBM test 0.7935 (Wilson [0.7891, 0.7980]), macro-F1 0.7917 (bootstrap [0.7874, 0.7960]), ROC-AUC 0.8998; XGBoost 0.7919 tied (McNemar p = 0.2827).
- All 13 MUST-FIX items are DONE; 9 of 10 SHOULD-FIX items are DONE and 1 is PARTIAL (S8, search-only Code-tab check); 0 of 7 NICE-TO-HAVE items done (future work).
- Originals untouched: 25/25 md5s OK after both runs.
- Corrected report written at `~/workspace/master-research-audit/working/64/final/REPORT-corrected.md` (70,189 B).
- Audit log updated: Phase 12 section DONE (this phase), Phase 4 section corrected per M13, change-history entry added.
- New verified findings: Hong Kong 0% of fit vs 16.33% of validation (S1 composition FAIL); Japan price/shares/value 100% missing in the clean set (Poland likewise for price/shares); China equity-incentive BUY mixture (396 BUY / 30 SELL) and 138 option-related Korean BUY rows; Brazil's weakness is a lag story (1,241 of 1,243 test rows high-lag; price missing only 5.9%); the validation crown is a 0.0002 near-tie (0.8053 vs 0.8051) that does not transfer to the locked test (0.7855 vs 0.7917); SHAP/permutation rank cluster features first while gain ranks them 7th.
- Blocking items for submission: none from the MUST-FIX list; the standing qualifications are the S1 composition FAIL (disclosed), the S8 search-only "first" qualifier, the unresolved Zhao ID, and the undecoded PH code A — all disclosed in the report.
