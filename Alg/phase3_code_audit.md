# Phase 3 — Notebook Code Audit — Project 64: Insider Trading — BUY vs SELL Prediction

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026 ~08:51–09:35 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Notebook audited:** `~/workspace/kaggle-original/64-insider-trading/64-insider-trading-original.ipynb`
  (33 code cells, 0 markdown, 0 comments, 0 docstrings — verified programmatically with `tokenize`
  + `ast`; code byte-identical to `github/64-insider-trading-original-github.ipynb`: same md5
  `92a3869268e83abe9e9cdd61a081f65f`, same 33 cells, same stored outputs. The two files are the
  same file in two locations, not two transcripts.)
- **Method:** every code cell read in full (`/tmp/64_cells.txt` dump + direct source inspection);
  hard-coded-result scan (all staged result literals — see C-02/C-03/C-04); clean-kernel
  re-execution via **nbclient** with `~/workspace/venv_nb/bin/python` (nbclient, scikit-learn 1.9.1,
  XGBoost 3.4.1, LightGBM 4.7.0, pandas 3.1.1, NumPy 2.5.5) in isolated scratch dirs
  (`working/64/reexec/`, data symlinked, **no cached data** — this project has no cache files),
  so the project folder was never written to. Attempt 1 log: `working/64/phase3_sequence.log`;
  Attempt 2 log: `working/64/phase3_reexec.log` (full run log `phase3_sequence2.log`).
  Independent in-process re-execution of cells 0–28
  plus the three model-selection models (`working/64/verify_selection_models.py`); independent
  recomputation of the dataset claims in Phase 2 (`phase2_audit.py`, `phase2_followup.py`).
- **Headline verdict: NEEDS CORRECTION — two Major defects, both fixed in the corrected notebook.**
  The notebook's headline (XGBoost test 0.8419) is a genuine computation — the clean-kernel
  re-execution reproduces it exactly (0 differing cells, §1) — and the CV design is correct
  (TimeSeriesSplit on train only, preprocessing inside the pipeline).
  But (1) the top feature `prior7_buys` is mostly a same-timestamp batch effect (Phase 2, P2-1:
  61.7% of all `prior7_buys` counts, 77.4% in train, come from filings at the exact same
  `filed_dt`), so the "past-only" claim is false as implemented and the headline partly measures a
  same-batch effect (C-01, fixed — strict `< t` bound); and (2) the three non-XGBoost rows of
  `results_summary.csv` are hard-coded literals in cell 30, not computed by the notebook (C-02,
  fixed — the three models are retrained in the corrected notebook). The literals were verified
  accurate by independent re-execution (§3), so this is a provenance defect, not a fabrication.
  All other issues are Minor or Info.

## 1. Clean-kernel re-execution of the ORIGINAL notebook

- **Command:** `~/workspace/venv_nb/bin/python run_reexec.py` — nbclient `NotebookClient`, kernel
  `python3` (venv_nb), `timeout=3600`, cwd `working/64/reexec/` (dataset symlinked at top level
  and under `data/`; no cached files exist for this project). Log: `working/64/phase3_sequence.log`.
- **Attempt 1 — FAILED (kernel died), 8 Dec 2026 ~04:02 UTC.** The run executed through cell 17
  (figures fig01–fig05 regenerated into the scratch dir, **byte-identical md5 to the project
  figures/**), then died with `nbclient.exceptions.DeadKernelError: Kernel died` before fig06/fig07
  (cells 31) and before the executed notebook could be saved — **no `64-reexecuted.ipynb` and no
  `phase3_compare.txt` were produced**. No OOM record survives: the VM rebooted at 04:05:57 UTC
  (systemd boot record), wiping the kernel log and killing the audit sequencer mid-run (the
  selection verification in §3 had already completed by then and survived; the corrected-notebook
  run in §4 had not started). The kernel death itself predates the reboot (figures stop at
  cell 17, ~04:02–04:03) and its cause is undetermined — the most likely cause is memory pressure
  (the 63 Phase 12 final run had just finished at ~04:02 and the machine was heavily loaded), but
  no OOM-kill record exists to confirm it. The re-execution was re-run after the reboot — see
  Attempt 2 below.
- **Attempt 2 — SUCCESS, 8 Dec 2026 ~04:32 UTC (after the 63 run finished).** Started
  04:31:57 UTC after a 1,260 s wait for the 63 Phase 12 run; machine quiet, memory recovered.
  **Runtime 47.5 s** (vs 43.8 s for the published Kaggle run). **Exit code 0. Errors: 0.
  Execution counts: 1–33 sequential, all 33 cells.** Stdout compared cell-by-cell against the
  stored outputs — **identical in 33 of 33 cells (0 differing cells)** after normalising nothing
  (no runtime strings or paths differ — the stored run used the same relative data path).
  **Inline images:** 0 in the re-executed notebook, same as the stored original (Agg backend;
  figures are `savefig` outputs only).
- **Headline numbers reproduced exactly (local run, sklearn 1.9.1 / XGBoost 3.4.1 / LightGBM 4.7.0):**

| Metric | Stored output | Re-executed | Delta |
|---|---|---|---|
| XGBoost test acc (n=31,930) | 0.8419 | 0.8419 | 0 |
| Test precision / recall / F1 | 0.8219 / 0.8733 / 0.8468 | 0.8219 / 0.8733 / 0.8468 | 0 |
| Test ROC-AUC | 0.9371 | 0.9371 | 0 |
| Train acc | 0.9011 | 0.9011 | 0 |
| CV acc (3-fold TimeSeriesSplit, train only) | 0.8689 (folds 0.8836, 0.8551, 0.8679) | identical, same folds | 0 |
| CV ROC-AUC | 0.9511 (folds 0.9562, 0.9437, 0.9535) | identical, same folds | 0 |
| Confusion matrix | [[12930, 3023], [2024, 13953]] | identical | 0 |
| Classification report (SELL 0.86/0.81/0.84; BUY 0.82/0.87/0.85) | as stored | identical | 0 |
| Feature importance top 3 (prior7_buys 0.1419, source_SEC EDGAR 0.1152, country_US 0.0824) | as stored | identical (all 15) | 0 |
| Demo | 2/3 (KR 오이솔루션 BUY/SELL 0.7012 WRONG; KR 솔트룩스 BUY/BUY 0.9720; KR 벡트로보틱스 SELL/SELL 0.0532) | identical rows, predictions and probabilities | 0 |
| Baselines | majority 0.4996, per-country 0.7060 | identical | 0 |
| `results_summary.csv` written by cell 30 | 6 rows | **byte-identical to the staged CSV** | 0 |
| Figures fig01–fig07 regenerated | 7 PNGs | **all 7 md5-identical to the project figures/** | 0 |

  Unlike Project 63 (where the local sklearn 1.9.1 run shifted CV folds and the leaky-demo value
  vs the published 1.6.1 run), **this project reproduces bit-for-bit locally**: no
  version effect is detectable anywhere — every printed number, every figure byte, and the
  written CSV are identical to the stored run. The XGBoost headline is therefore a genuine,
  exactly reproducible computation on this machine and library stack.

### What the re-execution verified — and the in-process cross-check

- **Verified (nbclient, Attempt 2):** all 33 cells run to completion from a clean kernel with 0
  errors; every printed number reproduces the stored transcript exactly (0 differing cells); the
  XGBoost headline (test 0.8419, ROC-AUC 0.9371, F1 0.8468, CV 0.8689/0.9511) is a genuine
  computation, not a literal; all 7 figure PNGs regenerate byte-identically; the written
  `results_summary.csv` is byte-identical to the staged one; the demo reproduces row-for-row.
- **Cross-checked in-process (cells 0–28 + selection models):** `verify_selection_models.py`
  executes the original notebook's cells 0–28 in-process (same code, same order, same scratch
  setup) in **21.0 s with 0 errors**, producing X_train (40,986 × 22) and X_test (31,930 × 22)
  with the stored split and class shares. The dataset claims in the stored outputs were
  additionally verified by independent recomputation in Phase 2. The in-process path was the
  audit's fallback during the Attempt-1 kernel death; Attempt 2's clean-kernel success makes it a
  corroboration, not a substitute.

- **Original-file integrity:** md5s recorded BEFORE any run in `working/64/pre_run_md5.txt`
  (original + github notebooks, both `results_summary.csv`, README.md, REPORT.md, UPLOAD_PLAN.md,
  the 50 MB CSV, `verification_log.md`, both build scripts, all 14 figure PNGs) and verified AFTER
  every run in `working/64/post_run_md5.txt`: **all 25 files OK, byte-identical**. The notebook
  writes only `results_summary.csv` and the 7 figure PNGs, both into the scratch dir in these runs.

## 2. Issue table (cell-by-cell)

Severity: **Major** = wrong numbers or a broken central claim; **Minor** = real defect with small or bounded
effect; **Info** = observation / limitation, no code change needed.

| # | Cell(s) | Original code (essence) | Problem | Correction | Test result |
|---|---|---|---|---|---|
| C-01 | 26 | Cluster window `[t−7d, t)` implemented positionally: `p - left7`, `cum_buy[p] - cum_buy[left7]`, `names[left7:p]` — `p` is the row's position in the time-sorted issuer group, so filings with `filed_dt == t` that sort earlier count as "prior" | **MAJOR — the "past-only" claim is false as implemented.** Phase 2 (§7) measured: 61.7% of all `prior7_buys` counts (77.4% in train) come from filings at the exact same timestamp; 43.5% of rows have a same-timestamp prior filing by the same insider (390,187 filings — same disclosure event split across rows). The top feature (`prior7_buys`, importance 0.1419) is mostly a same-batch effect, and within-batch ordering is arbitrary (unstable sort, C-05). The headline 0.8419 therefore partly measures same-batch signal. | **Fixed in corrected notebook:** strict upper bound `up = times.searchsorted(t, side="left")`; all four cluster features count only filings with `filed_dt < t`. | Corrected run cell 26: strict describe matches Phase 2 exactly (means 10.09 / 2.35 / 1.12 / 23.50; rows with prior7 > 0: 34,358; with prior7_buys > 0: 16,243). **Corrected XGBoost test 0.7919 (was 0.8419, −5.00 pts), ROC-AUC 0.8983 (−0.0388), F1 0.8012 (−0.0456), CV 0.8177 (was 0.8689).** All four models drop 4.6–6.4 pts (LR −4.94, RF −6.42, LGBM −4.61); best model flips to LightGBM (0.7935). The same-batch signal was worth ~5 points — over a third of the model's edge over the per-country baseline (0.1359 → 0.0875). |
| C-02 | 30 | `full_rows = rows + [{LR row, 8 literals}, {RF row, 8 literals}, {LGBM row, 8 literals}]`, then `full.to_csv("results_summary.csv")` | **MAJOR — hard-coded result literals.** 24 numbers (3 models × train/CV/CV-AUC/test/precision/recall/F1/ROC-AUC) are written into the staged `results_summary.csv` without being computed by this notebook. They come from the model-selection run (`build_64_full.py`), which is the correct provenance — but nothing in the final notebook recomputes them, so a reader re-running the notebook cannot reproduce 3 of its 6 CSV rows, and a stale literal would silently persist. The literals were **verified accurate** (§3: all 24 values reproduce exactly at 4 dp), so this is provenance, not fabrication — but the notebook must compute what it reports. | **Fixed:** the three model cells from `build_64_full.py` are inserted as corrected cells 30–32 (same hyperparameters, same pipeline, same TimeSeriesSplit); the selection cell builds its table from computed `RESULTS` only. | Corrected run cells 30–32 train all three models in-notebook (LR test 0.7606, RF 0.7525, LGBM 0.7935) and the corrected `results_summary.csv` contains all 6 computed rows; independent verification §3: all 24 literals match recomputation exactly. |
| C-03 | 30 | `print("90 percent was not honestly reachable ... best honest test accuracy is 0.8419, so ...")` | **Minor — hard-coded headline literal in a print.** The value is correct and is also printed from `best["test_accuracy"]` two lines above, but the sentence embeds the literal, so it would go stale if the model changed. | **Fixed:** print uses `best["test_accuracy"]`. | Corrected run cell 33 prints "best honest test accuracy is 0.7935" — the computed value. |
| C-04 | 7 | `plt.axvline(0.4741, ... label="overall BUY share 0.4741")` | **Minor — hard-coded computed value in the plot call.** The overall BUY share is computed in the same cell (printed 0.4741) but the plot line uses a literal, so the line and the label would silently disagree if the data changed. | **Fixed:** `overall_buy` computed once and used in the print, the `axvline`, and the label. | Corrected run cell 7: fig01 regenerates **md5-identical** to the project figure. |
| C-05 | 25 | `clean.sort_values("filed_dt")` — no `kind=` (default quicksort, unstable) | **Minor — demo tie fragility.** 193 test rows share the earliest test timestamp (2026-10-01 00:00:00); the demo's "first 3 test filings" are chosen among them by unstable sort order, so the selection is not defined by the data alone and could change across pandas versions. (The stored demo reproduced exactly in this audit's replay on pandas 3.1.1, and again in the in-process run — deterministic on this version, but fragile.) | **Fixed:** `kind="stable"` (preserves input-file order for ties — deterministic given the same CSV). | Corrected run demo rows **change** (BR HAGA S.A. / CA Etruscus Resources ×2, still 2/3 correct) — which itself proves the fragility: the "first 3" among 193 tied rows depends on sort order. The stable sort makes the selection reproducible from the file. |
| C-06 | 27 | `holding_ratio = (shares / shares_owned_after).clip(0, 2)` | **Minor — division by zero masked by the clip.** 1,220 clean rows (1.67%) have shares > 0 with `shares_owned_after == 0` → inf → silently clipped to 2.0, conflating "zero holding" with "genuinely large ratio" (a further 640 rows have a genuine ratio > 2 and are also clipped to 2.0). 13 rows are 0/0 → NaN → median-imputed. | **Fixed:** ratio set to NaN where the holding is 0 (`ratio.where(shares_owned_after != 0)`), then clipped; the pipeline's median imputer handles it. | Corrected run cell 27 executes with 0 errors; the 1,220 zero-holding rows now take the median-imputed value (overall median 0.0124) instead of the 2.0 clip ceiling; total NaN in the corrected ratio is 16,317 (1,233 zero-holding incl. 13 0/0, plus 15,084 from missing shares/holding inputs). |
| C-07 | 21, 24 | Cell 21 computes group means / correlations on `bs` (pre-cleaning BUY+SELL set, 75,603 rows); REPORT §7.5 labels the table "(clean set)" | **Minor (code) / Major (report) — mislabelled table.** Clean-set values differ materially (Phase 2, §8): lag-days difference +8.70 → **+2.17 days**; strongest correlation log_value −0.077 → log_shares **+0.055**. The code is legitimate EDA; the defect is the missing label, which REPORT §7.5 inherited. | **Fixed in code:** cell 21 now prints its pre-cleaning label; cell 24 appends the clean-set group-means + correlation table (the correct §7.5 source). REPORT correction is Phase 12/22. | Corrected run cell 24 prints the clean-set table, matching the Phase 2 recomputation exactly (log_price 4.551/4.209, log_value 12.883/12.570, log_shares 8.792/9.163, lag 7.802/9.968, diff +2.165; corr log_price −0.055, log_value −0.042, log_shares +0.055, lag +0.047). |
| C-08 | 29 | `cross_val_score(pipe_xgb, X_train, y_train, cv=TimeSeriesSplit(n_splits=3), ...)` × 2 scorings; pipeline (median imputer + scaler + one-hot) inside the CV | **Info — CV design is correct.** Time-based splits use TimeSeriesSplit (the CV rule is satisfied); no random KFold, no `train_test_split`, no scaler fit before CV (the preprocessor is inside the pipeline, refit per fold); CV is on train only. | Not changed. | CV folds [0.8836, 0.8551, 0.8679] / ROC-AUC [0.9562, 0.9437, 0.9535] — reproduced exactly in Attempt 2. |
| C-09 | 27 | `med`, `top_titles`, `top_sec` computed on `train_mask` only; `log_value_rel_country` uses the train median | **Info — no split leakage through engineered features.** Train-only statistics; test rows are centred/mapped with train values. | Not changed. | — |
| C-10 | 0 | `CANDIDATES` = Kaggle input mount → `insider_filings_2026q3.csv` → `data/...`; `FILE = FOUND[0]` | **Info — path resolution is sound.** Locally the Kaggle path does not exist, so the notebook reads the file beside it (stored output "data file: insider_filings_2026q3.csv"); in the scratch runs the symlinked file resolves the same way. | Not changed. | Scratch runs print the same file line. |
| C-11 | 30 | `best = [r for r in rows if "baseline" not in r["model"].lower()][0]` — first non-baseline row in insertion order, not max | **Info — selection by position, not by score.** In the original the first non-baseline row is XGBoost, which is also the max, so no numeric effect — but the intent ("best model by test accuracy") is not what the code computes. Cells 31/32 already use `max(...)` correctly. | **Fixed:** `best = max(model_rows, key=lambda r: r["test_accuracy"])`. | Corrected run best = **LightGBM 0.7935** (max); the old positional logic would have picked XGBoost (0.7919) and reported the wrong best model — the fix matters. |
| C-12 | 28 | Per-country majority: `.fillna(maj)` for unseen countries; `cm_proba` fills with train BUY mean | **Info — fallback is correct and never triggers.** All 19 clean-set countries appear in both train and test (verified in Phase 2 follow-up), so no test row takes the fallback. | Not changed. | — |
| C-13 | 29–32 | `random_state=SEED` on XGB; `np.random.seed(42)`; no `train_test_split`, no shuffling anywhere | **Info — deterministic.** The final notebook has no other stochastic step; re-execution should reproduce exactly (modulo library-version effects on tree building — see §1 Attempt 2). | Not changed. | — |
| C-14 | 31 | `matplotlib.use("Agg")` in cell 0; figures only via `savefig`, 0 inline images in the stored notebook | **Info — figures regenerate from code, not from displayed output.** The stored notebook carries 0 inline images; the 7 PNGs are `savefig` outputs. Regenerated fig01–fig05 in the interrupted Attempt 1 are **byte-identical (md5)** to the project figures; fig06/fig07 were not reached before the kernel died. | Not changed. | Attempt 2: fig06/fig07 **md5-identical** to the project figures. Corrected run: fig01–fig05 md5-identical; fig06/fig07 differ as expected (different CM / feature importance). |

**Issue counts:** Major 2 (C-01, C-02); Minor 5 (C-03, C-04, C-05, C-06, C-07);
Info 7 (C-08, C-09, C-10, C-11, C-12, C-13, C-14). Hard-coded result literals found: 24 numbers
in cell 30 (C-02) + 2 single-value literals (C-03, C-04), all fixed in the corrected notebook.
No manually inserted outputs found (all stored outputs are genuine execution transcripts; the
original and github notebooks are byte-identical files).

## 3. What the re-execution did and did not verify / selection-model verification

- **Verified (in-process, cells 0–28):** all EDA, leakage-proof, cleaning, split, cluster-feature,
  feature-engineering and baseline cells execute with 0 errors in 21.0 s and reproduce the stored
  values (counts, shares, cleaning drops, split 40,986/31,930, cluster describe, baselines
  0.4996/0.7060). The dataset claims in the stored outputs were additionally verified by
  independent recomputation in Phase 2.
- **Selection-model verification (independent re-execution of the C-02 literals):**
  `working/64/verify_selection_models.py` executes the original notebook's cells 0–28 in-process,
  then trains LR / RF / LightGBM with the exact hyperparameters from `build_64_full.py` (LR
  C=1.0, balanced, max_iter=1000; RF 300 trees, depth 8, balanced_subsample; LGBM 300 iters,
  31 leaves, lr=0.05, balanced; all in the same pipeline, same TimeSeriesSplit(3), seed 42) and
  compares all 8 metrics per model against the staged `results_summary.csv`. Log:
  `working/64/phase3_selection_check.log`; results: `working/64/phase3_selection_check.json`.
  **All 24 values match exactly at 4 dp (delta 0 on every metric):**

| Model | Train | CV acc | CV AUC | Test | Prec | Rec | F1 | ROC-AUC | Time |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.8497 | 0.8223 | 0.9116 | 0.8100 | 0.7614 | 0.9033 | 0.8263 | 0.8975 | 10.1 s |
| RandomForest | 0.8680 | 0.8389 | 0.9233 | 0.8167 | 0.7550 | 0.9381 | 0.8366 | 0.9098 | 105.6 s |
| LightGBM | 0.9082 | 0.8682 | 0.9508 | 0.8396 | 0.8003 | 0.9054 | 0.8496 | 0.9352 | 60.6 s |

  (CV folds were not printed by the check script's comparison, only the means — the per-fold
  values are a Phase 5/6 item if needed. The staged CSV records means only.)
  Conclusion: the cell-30 literals are accurate transcriptions of a real model-selection run,
  not fabrications. C-02 is a provenance defect (the final notebook does not compute them), now
  fixed by retraining them in the corrected notebook — and the corrected run's numbers provide a
  second, in-notebook verification.
- **Verified by the re-execution (Attempt 2):** the XGBoost headline (cells 29–32) as executed by
  a clean kernel — test 0.8419 / ROC-AUC 0.9371 / F1 0.8468, CV folds, confusion matrix, feature
  importance and demo all reproduce exactly (see §1 table). No headline number rests on stored
  outputs alone any more.

## 4. Corrected notebook

- **File:** `~/workspace/master-research-audit/working/64/64-corrected.ipynb` (36 code cells, 0 markdown,
  0 comments, 0 docstrings — verified programmatically with `tokenize` + `ast`; no stored outputs
  yet — it is the clean pre-execution source). Clean pre-execution source preserved as
  `reexec_corr/64-corrected-run.ipynb` by the runner. Builder: `working/64/build_corrected.py`.
- **Fixes applied (6 cells changed + 3 cells inserted, nothing else):**
  1. **Cell 7 (C-04):** `overall_buy` computed once; used in the print, the `axvline`, and the label.
  2. **Cell 21 (C-07):** prints its pre-cleaning label.
  3. **Cell 24 (C-07):** appends the clean-set group-means + correlation table.
  4. **Cell 25 (C-05):** `sort_values("filed_dt", kind="stable")`.
  5. **Cell 26 (C-01):** strict `< t` upper bound for all four cluster features.
  6. **Cell 27 (C-06):** zero holding → NaN (median-imputed) instead of inf clipped to 2.0.
  7. **Cells 30–32 (C-02):** LR / RF / LightGBM training cells from `build_64_full.py`, updating
     (not resetting) `RESULTS`/`MODELS`.
  8. **Cell 33, ex-cell 30 (C-02/C-03/C-11):** selection table from computed `RESULTS` only;
     `best = max(...)` by test accuracy; quality-gate print uses the computed value.
- **What was deliberately NOT changed:** the 7/30-day window lengths and the cluster-feature
  definitions otherwise (the strict bound is the fix; the window choice is a modelling decision
  for Phase 12); the `lag_days` clip [0, 90] in cell 27 (post-cleaning lags are already ≥ 0);
  the TimeSeriesSplit(3) design (C-08 — correct); the `fillna(maj)` fallback (C-12 — never
  triggers); the Agg/`savefig` figure pattern (C-14).
- **Corrected re-execution:** `~/workspace/venv_nb/bin/python run_corrected.py` (nbclient, same
  scratch setup as §1, fresh `reexec_corr/` dir, no cached data). Started 04:32:xx UTC after
  Attempt 2. **Runtime 166.3 s. 0 errors, 36 cells, execution counts 1–36 sequential, no stderr
  warnings.** Log: `working/64/phase3_reexec_corrected.log`.
- **Corrected-run results (diff vs the original re-execution):**

| Model | Orig test acc | Corrected test acc | Δ | Orig CV acc | Corrected CV acc | Orig ROC-AUC | Corrected ROC-AUC |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.8419 | 0.7919 | **−0.0500** | 0.8689 | 0.8177 | 0.9371 | 0.8983 |
| LightGBM | 0.8396 | **0.7935** (best) | −0.0461 | 0.8682 | 0.8159 | 0.9352 | 0.8998 |
| Logistic Regression | 0.8100 | 0.7606 | −0.0494 | 0.8223 | 0.7819 | 0.8975 | 0.8670 |
| RandomForest | 0.8167 | 0.7525 | −0.0642 | 0.8389 | 0.7771 | 0.9098 | 0.8667 |

  Corrected XGBoost CV folds [0.8354, 0.7911, 0.8265], CV ROC-AUC [0.9260, 0.8987, 0.9214];
  train 0.8779. Corrected LightGBM CV folds [0.8324, 0.7989, 0.8162], CV ROC-AUC [0.9204,
  0.9013, 0.9181]; train 0.8923; train–test gap 0.0988, CV–test gap 0.0224. Corrected confusion
  matrix (LightGBM): [[11151, 4802], [1790, 14187]]; SELL precision/recall 0.86/0.70, BUY
  0.75/0.89. Corrected demo 2/3 with new rows (BR HAGA S.A. BUY/SELL 0.7566 WRONG; CA Etruscus
  Resources BUY/BUY 0.9777 and 0.9774). Corrected EDA figures fig01–fig05 md5-identical to the
  project figures; fig06/fig07 differ as expected. Corrected `results_summary.csv` (in
  `reexec_corr/`) has all 6 rows computed; baselines identical to staged.
- **Reading the corrected headline:** the strict cluster fix removes the same-batch signal that
  supplied 61.7% of `prior7_buys` (77.4% in train), and the headline falls 5.00 points
  (0.8419 → 0.7919 for XGBoost; best model 0.7935). The honest corrected number is therefore
  **~0.79, not ~0.84** — the same-batch effect was worth about a third of the model's edge over
  the per-country baseline (0.1359 → 0.0875). The ranking also changes: LightGBM, not XGBoost,
  is now best on test accuracy (0.7935 vs 0.7919) and on F1 (0.8115 vs 0.8012). The feature story
  changes with it: `prior7_buys` falls from 1st (XGB gain 0.1419) to 7th (LightGBM split-count
  479), and the corrected top features are `log_price`, `log_holding`, `holding_ratio`,
  `log_shares`, `lag_days` — the trade's own size, timing and holding, not recent cluster
  activity. (Caveat: the two importance tables use different measures — XGBoost gain vs LightGBM
  split counts — so the comparison is about ranking, not magnitude.) The CV–test gap stays small
  (0.0224), so the corrected model still generalises to later filings; the train–test gap widens
  (LightGBM 0.0988 vs XGBoost 0.0592 originally), which Phases 5/6 should read as the corrected
  overfit picture, not as a new defect. The 90% gate is still not reached (best 0.7935), so the
  honest-ceiling discussion stands — only the ceiling is 5 points lower than reported.

## 5. Open items for later phases

1. ~~Complete Attempt 2 (original re-execution) and the corrected re-execution~~ — **DONE.**
   Attempt 2: 33 cells, 47.5 s, 0 errors, 0 differing cells, all 7 figures md5-identical,
   written CSV byte-identical to staged. Corrected run: 36 cells, 166.3 s, 0 errors; corrected
   headline LightGBM 0.7935 / XGBoost 0.7919 (see §4).
2. Phase 5/6: use the corrected headline to judge how much of 0.8419 was same-batch signal;
   consider a per-country test breakdown, CIs / repeated seeds, and whether the 7/30-day windows
   (vs strictly-earlier history) change the ranking.
3. Phase 12/22: correct REPORT §7.5 (clean-set table + lag narrative + strongest-correlation
   claim), the "only filings published earlier" wording everywhere (§2/§4/§5, README), the
   clean-set country count (19, not 25 — Phase 2, P2-9), and the README licence line (CC BY 4.0,
   Credit PandorLabs — Phase 2, P2-5).
4. Phase 5/6: record the CV per-fold values for LR/RF/LGBM from the corrected run (the staged CSV
   records means only; the corrected notebook prints the folds).
5. The Attempt-1 kernel death + the 04:05:57 VM reboot are recorded here as environment events,
   not notebook defects — Attempt 2 then executed cleanly (33 cells, 47.5 s, 0 errors, 0 differing
   cells), so no fallback was needed.

---
*Phase 3 code audit complete. Original notebook and all original files verified byte-identical
after every run (25/25 md5 OK, see §1). All hard-coded literals in the original were verified
accurate (§3) before being fixed in the corrected notebook. Corrected notebook executed cleanly
(36 cells, 166.3 s, 0 errors); corrected headline LightGBM 0.7935 / XGBoost 0.7919 (see §4).*
