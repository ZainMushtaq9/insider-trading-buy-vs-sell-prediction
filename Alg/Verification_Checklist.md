# Verification Checklist — Project 64: Insider Trading: BUY vs SELL Prediction

- **Project:** 64 — Insider Trading: BUY vs SELL Prediction (pandorlabs/global-insider-trading-filings)
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 8 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_64_Insider_Trading/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/64/final/` (executed final notebook, Phase 22 DOCX/PDF, REPORT-corrected.md, results_summary.csv, phase22_crosscheck.md, figures) and `~/workspace/master-research-audit/working/64/` (phase audit docs, `pre_run_md5.txt`); live project folder `~/workspace/kaggle-original/64-insider-trading/` for the originals check.
- **Method:** every check below was run programmatically against the Alg/ copies on 8 December 2026 (nbformat + Python `tokenize`/`ast` for the notebook; PIL for the PNGs; python-docx and `pdftotext`/`pdfinfo`/`pdfimages` for DOCX/PDF; md5/sha256 for byte-identity; `wc -w` for the report word count, matching the Phase 12 method). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `64-final.ipynb` — PASS

| Check | Result |
|---|---|
| Opens (JSON parse) | PASS — parses cleanly |
| Cell count / types | PASS — **47 cells, all code; 0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 47 cells, incl. inline comments); **0 docstring-expression statements** (AST check); 0 source lines containing `#` |
| Execution counts | PASS — **1–47 sequential, 0 error outputs, 0 stderr outputs**. This is the **executed** copy (the 58/59/60 precedent). |
| Inline images | PASS — **11 inline PNG images** |
| Byte-identical to the Phase 12 final notebook | PASS — md5 `a98e0675cfa41deba8985b5e9d3862ea`, identical to `working/64/final/64-final.ipynb`; size 1,987,830 bytes |
| Execution evidence | Phase 12 delivered run: nbclient, exit 0, runtime **546.6 s**, kernel `~/workspace/venv_nb/bin/python` (scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, pandas 3.1.1, SHAP 0.54.1); `exec_log.txt` "EXEC OK | elapsed seconds: 546.6 | cells: 47 | errors: 0 | inline images: 11". First run 557.5 s, identical numbers, two defects fixed before delivery (CSV `cv_accuracy` mislabel, Figure 11 caption). See `phase12_verification_log.md` §1/§7. |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed its full clean-kernel delivered run in Phase 12 (546.6 s, 0 errors). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. The pre-exec copy (`64-final.pre-exec.ipynb`, 106,049 B) was deliberately **not** shipped. |
| "0.8419" in the notebook | PASS — **2 occurrences** in the notebook JSON (cell 47 source + its output), both the same disclosure line: "the originally published XGBoost 0.8419 is disclosed as inflated by same-timestamp batch filings; it is never presented as the honest result." |
| "lr=0" check | PASS — **0** standalone `lr=0` hits (excluding the true `lr=0.05`); the Phase 7/8 false-title defect is gone. |
| Last cell | PASS — final headline cell: LightGBM 0.7935 / macro-F1 0.7917 / ROC-AUC 0.8998; writes `results_summary.csv` with provenance labels. |

### Deliverable 2 — `Project_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 199 paragraphs, 18 tables, 11 inline shapes |
| Sections | PASS — **14/14** present: Title block + 13 Heading 1s (Abstract, Keywords, 1. Introduction, 2. Related Work, 3. Research Gap and Contributions, 4. Materials and Methodology, 5. Experimental Setup, 6. Results, 7. Discussion, 8. Limitations and Threats to Validity, 9. Ethical Considerations, 10. Conclusion and Future Work, References). |
| Figures embedded | PASS — **11** inline shapes |
| Figure captions | PASS — **11/11** caption paragraphs ("Figure 1" … "Figure 11") |
| Table captions | PASS — **18/18** caption paragraphs ("Table 1" … "Table 18") |
| References | PASS — **23** reference-entry paragraphs ([1]–[23]) |
| Key numbers | PASS — counts in the DOCX (paragraphs + tables): 0.7935 ×36, 0.7917 ×14, 0.8998 ×6, 0.7919 ×14, 0.8419 ×11, 0.7891 ×4, 0.7980 ×5, 0.2827 ×5, 11,151 ×2, 4,802 ×7, 1,790 ×5, 14,187 ×4, 0.8053 ×4, 0.8051 ×4, 0.7855 ×7, 72,916 ×9, 31,930 ×31, 40,986 ×8, 137,513 ×11, 0.4741 ×2, 0.7060 ×7, 0.4996 ×6 |
| Licence + status | PASS — "CC BY 4.0" ×10; "Credit: PandorLabs" ×5; "NOT SUBMITTED" ×4 in body text (title page, reading note, licence note, footer note) and in the running footer on every PDF page |
| Banned-claim sweep | PASS — "leakage-free" ×0; "state-of-the-art" / "SOTA" ×0; "past-only" ×4, all negated/qualified ("the 'past-only' claim was false as implemented", "the 'past-only' bound is implemented wrong", correction-record wording); "beats LightGBM" ×1, only in the audit-computed statistical statement "the probability that some other model beats LightGBM on a redraw is 13.8%" — not a claim that this paper's model beats LightGBM; "beats XGBoost" ×0; "first classifier" ×10, always scoped "first classifier built on this dataset (published November 2026)" with the "first as far as search can establish" qualification; "unlawful insider trading" ×3, all negated ("cannot detect unlawful insider trading", "not a detector of unlawful insider trading", "not a surveillance ... tool"); "investment advice" ×5, all in the not-investment-advice disclaimer / negations; "profitable" ×5, all negated ("says nothing about whether any trade is profitable", "no returns / profit ... sentence is supportable"); "0.8419" ×11, every instance in a disclosed-inflated context |
| Byte-identical to Phase 22 DOCX | PASS — md5 `b273034bb82c3ec61738155788a40713`; size 1,145,546 bytes |

**Note on word counts:** the Phase 22 record is 16,348 words (content model). This phase's python-docx count is 16,371 words (paragraphs + tables, Python `split()`) — a counting-method artefact, not a content difference; the key-number counts above match the Phase 22 record exactly (see §1, deliverable 3, for the DOCX↔PDF agreement).

### Deliverable 3 — `Project_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **43 pages** A4 (WeasyPrint 70.0; `pdfinfo` Page size 595.276 × 841.89 pts) |
| Embedded images | PASS — **11 unique embedded images** (`pdfimages -list`: 11 rows of type `image`; the 11 additional `smask` entries are the images' alpha masks, not figures; rendered at 400–500 ppi) |
| Sections | PASS — **14/14** present in the extracted text (title text, Abstract, Keywords, "1. Introduction" … "10. Conclusion", References) |
| Figure captions | PASS — **11/11** ("Figure N." matches, one each for 1–11) |
| Table captions | PASS — **18/18** captions |
| Key numbers | PASS — 18 numbers spot-checked against the DOCX (all headline, Wilson/CI, McNemar, confusion-matrix, validation-crown, locked-test, count and baseline values): **0 deltas** — every count identical in both outputs. (Phase 22 checked 740 key numbers with the same result: 0 mismatches.) |
| DOCX↔PDF agreement | PASS — the two outputs were built from one content model in `build_paper64.py`, so they cannot drift apart |
| Licence + status | PASS — "CC BY 4.0" ×9 exact-phrase in extracted text (the 10th is split "CC BY" / "4.0" across a line break — "CC BY" ×10 and "4.0" ×10 both present); "SUBMITTED" ×47 = 43 footers + 4 body occurrences (exact-phrase "NOT SUBMITTED" ×45 because two body instances wrap "NOT" / "SUBMITTED." across lines) |
| Banned-claim sweep | PASS — identical to the DOCX on every swept term except two pdftotext line-break artefacts: "unlawful insider trading" ×2 exact-phrase (the third is split "unlawful insider-" across lines); "CC BY 4.0" ×9 exact-phrase (see above). "leakage-free" ×0, "state-of-the-art"/"SOTA" ×0, "past-only" ×4, "beats LightGBM" ×1, "beats XGBoost" ×0, "first classifier" ×10, "investment advice" ×5, "profitable" ×5, "0.8419" ×11 — all matching the DOCX. |
| Byte-identical to Phase 22 PDF | PASS — md5 `f0d946791748e454fab30445765e0b5c`; size 1,465,698 bytes |

**Note on word counts:** `pdftotext` on the PDF gives 17,336 words — higher than the DOCX count because the PDF extraction repeats the running header/footer on every page. Counting artefact only; key-number counts are identical in both outputs.

### Deliverable 4 — `graphs/` (11 PNGs) — PASS

| Figure | Size (bytes) | Dimensions (px) | dpi (PIL) | md5 vs `working/64/final/figures/` | Verdict |
|---|---|---|---|---|---|
| fig01_buy_share_by_country.png | 100,132 | 2700 × 1500 | 299.9994 | `8dacf7a28f6d1199df2edfb123aed3f6` identical | PASS |
| fig02_log_price.png | 71,978 | 2700 × 1200 | 299.9994 | `3716b045fb07b7bbad743034e8d4a8cd` identical | PASS |
| fig03_log_value.png | 62,075 | 2700 × 1200 | 299.9994 | `7e87c2d2ce7fd7fbbe0cafa7bcbbbe82` identical | PASS |
| fig04_reporting_lag.png | 79,102 | 2700 × 1200 | 299.9994 | `c2d90aafc9e00c49567afc3e56739323` identical | PASS |
| fig05_weekly_trend.png | 250,227 | 3000 × 1200 | 299.9994 | `e20538fd0886b79056eeaf5f46e37c7a` identical | PASS |
| fig06_confusion_matrix.png | 65,168 | 1800 × 1500 | 299.9994 | `67d64825fd90228294da295ff4cef461` identical | PASS |
| fig07_feature_importance.png | 162,793 | 2700 × 1500 | 299.9994 | `5dc73d70de5956622ba10d61547ff015` identical | PASS |
| fig08_model_comparison.png | 108,794 | 2700 × 1500 | 299.9994 | `8c27b00a14a3174629fd1f0c41d7b9fb` identical | PASS |
| fig09_per_country.png | 124,500 | 2700 × 2100 | 299.9994 | `aeedebbf415b4cdbeedb1a80f5c3124b` identical | PASS |
| fig10_reliability.png | 160,985 | 1800 × 1500 | 299.9994 | `1f2da8748243788fb5f11c793bcd7a91` identical | PASS |
| fig11_shap_importance.png | 164,594 | 2700 × 1500 | 299.9994 | `4fefd2da1803d8107e92ff8b8e296c4d` identical | PASS |

**Visual verification (Phase 12, carried over — the bytes in this folder are md5-identical to the Phase 12 verified figures, so the Phase 12 visual verification carries over to these copies):** all 11 visually checked in Phase 12 (fig06 cells 11151 / 4802 / 1790 / 14187 correct, no "lr=0"; fig07 log_price first (1,320), prior7_buys 7th; fig08 XGB 0.7919 / LR 0.7606 / RF 0.7525 / LGBM 0.7935 with Wilson bars; fig09 BE ~0.44 vs diamond ~0.57, JP ~0.58, BR ~0.64, GB ~0.91, US ~0.93; fig10 LGBM below the diagonal in the middle bins; fig11 prior7_buys first, prior7_count second, country_US third). Cosmetic only: fig09 legend slightly overlaps the top (PL) bar's right end; fig11 `log_value_rel_country` label wraps onto two lines — both legible, no value hidden.

### Deliverable 5 — `phase2_dataset_audit.md` — PASS

Phase 2 record reproduced in full (28,516 B, byte-identical to `working/64/phase2_dataset_audit.md`, md5 `7757e24c32a62b01ce6274732ef9421d`). Spot-check: 137,513 rows / 29 columns verified exactly from disk; file `insider_filings_2026q3.csv` 50,068,429 B, md5 `051d2631bf00e377a794af018f00fc5b`; licence CC BY 4.0 VERIFIED (§6, Kaggle page text + pandorlabs.com blog); 61.7% same-timestamp share of `prior7_buys` counts (77.4% in train); 9 findings (2 Major, 4 Minor, 3 Info); verdict PASS WITH QUALIFICATIONS. PASS.

### Deliverable 6 — `phase3_code_audit.md` — PASS

Phase 3 record reproduced in full (27,448 B, byte-identical, md5 `ce04135375dc87241b2938257fdd8a8b`). Spot-check: original re-execution 0 differing cells (headline XGBoost 0.8419 / ROC-AUC 0.9371 reproduced byte-identically); corrected notebook executed clean; 14 issues (2 Major, 5 Minor, 7 Info); C-02 hard-coded cell-30 rows verified accurate by independent re-execution. PASS.

### Deliverable 7 — `phase4_novelty.md` — PASS

Phase 4 record reproduced in full (54,556 B, byte-identical, md5 `7fa4c4689288b24adc9ac3498fa72370`). Spot-check: 20 sources surveyed (2020–2026); novelty verdicts (E Strong; C, D, H Moderate; rest Weak or None); 19 banned claims; 14 open items; "first classifier built on this dataset (published November 2026)" verified by search, Code-tab check pending (S8). PASS.

### Deliverable 8 — `phase5_6_model_validation.md` — PASS

Phases 5+6 record reproduced in full (51,949 B, byte-identical, md5 `8d82b592caae91e98b38e97823130b47`). Spot-check: all four models refit on original AND corrected features — every stored number reproduces to 0.0000 incl. every CV fold; 8-check tally 4 PASS / 1 qualified PASS / 1 PARTIAL / 1 FAIL (selection by test, no validation split); McNemar p = 0.28; winner's curse +0.01 points; embargo sensitivity +2.1–2.3 points (no boundary inflation); 13 issues C64-1–C64-13 (3 Major, 5 Minor, 5 Info). PASS.

### Deliverable 9 — `phase7_8_graphs_consistency.md` — PASS

Phases 7+8 record reproduced in full (47,245 B, byte-identical, md5 `321ecb927103937c4b2d942d38808d99`). Spot-check: published figures PASS 5 / FAIL 1 (fig06 title clipped to false "lr=0"); corrected fig06/fig07 FAIL 2; all figures 120 dpi, no `n`, no captions; REPORT/README 19 issues (2 Critical, 3 Major, 14 Minor): headline 0.8419 presented as "honest" (C1), "past-only" false as implemented (C2), §7.5 pre-cleaning mislabel (M1), best-model XGBoost + test-based selection (M2), no per-country breakdown (M3). PASS.

### Deliverable 10 — `phase9_10_domain_robustness.md` — PASS

Phases 9+10 record reproduced in full (110,179 B, byte-identical, md5 `4b6c273ac228ea13fa382c04763e23bb`). Spot-check: corrected LightGBM CM [[11151,4802],[1790,14187]] verified from stored predictions; SELL weak class (recall 0.699 vs BUY 0.888; false BUYs 4,802 vs false SELLs 1,790); per-country CIs (US 0.9271 vs JP 0.5848, BR below baseline) + lag-tercile collapse (high-lag third 0.6654, SELL recall 0.430); calibration (LGBM ECE 0.0271, XGB best 0.0133); test-selection quantified (CV-selection → XGB 0.7919, −0.16 points; winner's curse +0.01 points); validation design specified; 31 verbatim overreaching sentences; 18 issues D64-1–D64-18 (6 Major, 8 Minor, 4 Info). PASS.

### Deliverable 11 — `phase11_reviewer_simulation.md` — PASS

Phase 11 record reproduced in full (108,901 B, byte-identical, md5 `51779e41b7b08cf8f37dd1720b3fd3a1`). All three verdicts present: R1 Major Revision; R2 Major Revision conditional on S1 being executed (Reject if text-only revision); R3 Reject as a finance/trading paper / Major Revision as a benchmarking-methods paper. Counts present: MUST-FIX 13 / SHOULD-FIX 10 / NICE-TO-HAVE 7 / CANNOT-FIX 6 = 36 items. Target venue EPJ Data Science, fallback Expert Systems with Applications (verified by web search 8 Dec 2026). Simulation disclaimer present (does not guarantee acceptance). PASS.

### Deliverable 12 — `phase12_verification_log.md` — PASS

Phase 12 record reproduced in full (32,969 B, byte-identical to `working/64/final/phase12_verification_log.md`, md5 `c29f5b87049e8f1be0f0b6bb75d13258`). Spot-check: delivered run 546.6 s; 0.7935 / 0.7917 / 0.8998; MUST-FIX 13/13 DONE; SHOULD-FIX 9/10 (S8 partial, search-only); NICE-TO-HAVE 0/7; CANNOT-FIX 6/6 disclosed; S1 composition FAIL (HK 0% fit vs 16.33% validation); JP price/shares/value 100% missing; originals 25/25 md5 OK; two first-run defects fixed and documented (CSV `cv_accuracy` mislabel, Figure 11 caption). PASS.

### Deliverable 13 — `REPORT-corrected.md` — PASS

Delivery copy of the Phase 12 corrected report (70,189 B, md5 `8a35b736e37d8684632d6afddfbb701e`), byte-identical to `working/64/final/REPORT-corrected.md`. The `working/64/final/` source copy was **not** edited. Checks on the delivered copy: **10,997 words** (`wc -w`, the Phase 12 method — matches the Phase 12 record exactly); headline count 0.7935 ×23, 0.7917 ×9, 0.8998 ×3, 0.8053 ×7; **0 placeholders** — grep for `TODO` / `TBD` / `PLACEHOLDER` / `XXX` / `to be filled` / `[to be supplied` returns 0 hits. Banned-claim sweep: "leakage-free" ×0; "past-only" ×1, in the §14 preamble naming the wording being corrected — not as a claim; "first classifier" ×1, dataset-scoped ("This is the first classifier trained on these filings, evaluated on a time split with strictly-earlier cluster features"); "13,953" ×2, both times identified as the Phase 9+10 §3.1 copy error with the correct 14,187 beside it (14,187 ×4). "0.8419" ×5 — see §3 (Phase 12 log §6 says 4; the measured count is 5, all five in disclosed-inflated contexts). PASS.

### Deliverable 14 — `results_summary.csv` — PASS

Consolidated results table (1,748 B, md5 `6bf9f08fbb716ab0ec4825b742f9b58b`, 8 lines = header + 7 data rows), byte-identical to `working/64/final/results_summary.csv`. Rows: 2 baselines (majority 0.4996; per-country majority 0.7060) + 4 classifiers (XGB 0.7919, LR 0.7606, RF 0.7525, LGBM 0.7935) + LightGBM regularised (S1 arm: test 0.7882, validation macro-F1 0.8053, selected by validation). Every row carries a provenance column (final-notebook run / Phase 12 validation-redesign arm). The reg row's `cv_accuracy` cell is blank by design (the 0.8293 value was the inner-CV macro-F1 mean, mislabelled in the first run — fixed before delivery, documented in `phase12_verification_log.md` §7); its test precision/recall/F1/ROC-AUC/Wilson cells are blank because the S1 holdout arm stored only macro-F1, accuracy and per-class F1 (SELL 0.7615, BUY 0.8095 for the seed-42 refit). Shipped here per the Phase 13/14/15 task — Projects 58–62 did not ship their consolidated CSV; this folder deliberately differs on that one point, and the difference is recorded in the README. PASS.

### Deliverable 15 — `build_log.md` — PASS (this delivery's build record)

Phase 13 build record: what was copied, from where, with byte-identity hashes. PASS.

### Deliverable 16 — `verification_log.md` — PASS (this delivery's QC summary)

Phase 14 QC summary record; the full per-deliverable record is this checklist. PASS.

### Deliverable 17 — `Verification_Checklist.md` — PASS (this document)

Per-deliverable QC results recorded above with PASS/FAIL; 0-md/0-comments counts (§1, deliverable 1); the not-shipped files (§4); licence + NOT SUBMITTED status (§2); Section 18 status recommendation (§6).

### Deliverable 18 — `README.md` — PASS

Delivery index: what each file is, headline results with their qualifications (0.7935 / 0.7917 / 0.8998 / 0.7919 tie / CM / 0.8419 disclosed-inflated / S1 FAIL / per-country and lag structure / no returns arm), licence CC BY 4.0 + paper NOT SUBMITTED, how to reproduce, how to verify checksums (`sha256sum -c SHA256SUMS.txt`), the deliverable-filename decision, the figures-folder name, and the not-shipped files. Headline numbers in the README were checked against the notebook/paper (0.7935, 0.7917, 0.8998, 0.7919, 0.2827, 0.8419, 0.8053, 0.8051, 0.7855, 0.7060, 0.4996, 137,513, 72,916, 40,986, 31,930, 546.6 s). PASS.

### Deliverable 19 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final, covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

## 2. Licence status — CC BY 4.0 (verified, not a placeholder)

- The dataset licence is **CC BY 4.0, Credit: PandorLabs (pandorlabs.com)** — verified from two independent official sources (Kaggle dataset page text fetched 8 Dec 2026 + the publisher's own pandorlabs.com blog; Phase 2 §6). No licence was invented.
- The paper carries the licence + "Manuscript status: NOT SUBMITTED" on its title page in both DOCX and PDF (verified in §1: "CC BY 4.0" ×10 and "NOT SUBMITTED" ×4 in the DOCX body; the PDF's 47 "SUBMITTED" instances are the title-page/reading-note instances plus the same notice in the running footer of all 43 pages).
- Authorship: the paper names the project owner (Muhammad Zain Mushtaq).
- **The paper is NOT SUBMITTED.** Unlike Projects 60/61, where the licence was the blocker, the licence is confirmed here — the blockers are the Phase 11 conditions (13 MUST-FIX executed, S1 executed with its FAIL disclosed) and the missing returns arm (see §6).

## 3. QC failures — NONE

**Nothing failed QC in this phase.** All 19 deliverables passed every check in §1. No file was re-done, no number was altered to pass a check, and no check was waived.

Known non-failures recorded for completeness (all previously disclosed, none blocking):

- The PDF exact-phrase count deltas ("NOT SUBMITTED" ×45 vs "SUBMITTED" ×47; "unlawful insider trading" ×2 vs DOCX ×3; "CC BY 4.0" ×9 vs DOCX ×10) are all pdftotext line-break artefacts — the missing instances are present split across lines in the extraction (verified: "SUBMITTED" ×47, "CC BY" ×10, "4.0" ×10, and the "unlawful insider-" hyphen split). Not content drift.
- The DOCX word count via python-docx (16,371) vs the Phase 22 record (16,348) and PDF `pdftotext` word count (17,336) — counting/extraction artefacts only (running header/footer repeated in the PDF extraction); key-number counts are identical in both outputs. Not a QC failure.
- **REPORT-corrected.md "0.8419" count: 5, not 4.** The Phase 12 log §6 states "0.8419 appears 4 times"; the measured count on the delivered copy is 5 (lines 49, 351, 360, 1041, 1042 — the X6 item spans two lines and was counted once in that log). All five are in disclosed-inflated contexts ("disclosed as inflated by same-timestamp batch filings", "is never presented in this report as the honest result", "cannot be un-published"). The Phase 12 log undercounts by one; the report itself is correct and no wrong number is presented as a fact. Recorded here so the audit log's count is not repeated uncritically. Not a QC failure.
- The Phase 22 cross-check's 24 flagged string-count deltas are all footer/line-break artefacts, investigated in `phase22_crosscheck.md` (18 Table 11 CIs split across lines with all 19 low and 19 high bounds present once each; footer "Page N of 43" explains the short-string deltas exactly). Not content drift.
- The two notebook-vs-report discrepancies resolved in Phase 22 in favour of the notebook (XGBoost macro-F1 bootstrap CI [0.7864, 0.7954] not REPORT's [0.7871, 0.7958]; LightGBM ROC-AUC bootstrap CI [0.8965, 0.9030] is audit-computed, not notebook cell 37 output) are recorded in the cross-check and in the paper, not drift. Not a QC failure.
- S1 composition FAIL, S8 search-only "first", the Zhao arXiv ID/year discrepancy, the undecoded PH code A, Japan price/shares/value 100% missing, and the missing returns arm are **disclosed limitations**, stated in the paper's Abstract and Limitations sections and in `Verification_Checklist.md` §6 — not QC failures, and not hidden.

## 4. Phase 22 residuals — none open; excluded artifacts — none with a wrong number

**No open Phase 22 residuals.** The Phase 22 cross-check record lists no unresolved residual for Project 64: the two notebook-vs-report discrepancies were resolved in favour of the notebook before the build, the paper was built once, passed the cross-check on the first build, and was not rebuilt.

### Excluded artifacts — none

The wrong-number exclusion sweep (the Project 60 `phase5_6_nearduplicates.json` rule) was run over every shipped file: grep for the banned claims as positive assertions — returns/profit/investment-advice wording as a claim, unlawful-trading detection as a claim, SOTA, unqualified "leakage-free", unqualified "past-only" as implemented, "0.8419" as the honest result, "beats LightGBM/XGBoost" as a claim, unqualified "first model on insider trading" — across `Alg/` returns only correction-record negations, disclaimers, and the disclosed-inflated contexts documented in §1 (deliverables 2, 3 and 13). **No shipped file carries a known-wrong number as a fact, so nothing was excluded.**

**Deliberately not shipped (pattern, not a wrong number):** the pre-execution clean notebook (`64-final.pre-exec.ipynb`, 106,049 B) and the build/run artefacts (`final/run/`, `exec_log.txt`, `run_final.log`, `phase22_crosscheck.md`, `crosscheck64.py`, `build_paper64.py`, `build_final.py`, `build_final_cells.py`, `build_corrected.py`, `Project_Final_Report.html`) remain in `working/64/final/` and `working/64/`, unedited. **Deliberately shipped here (differs from 58–62):** `results_summary.csv` — the Phase 13/14/15 task for this project names it as part of the delivery structure; the difference from the 58–62 pattern is recorded in the README and in §1, deliverable 14.

## 5. Checksums and ZIP verification

- `SHA256SUMS.txt` was computed after all files in `Alg/` were final (including this checklist and the README), covering every file in `Alg/` except itself. Re-verification with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.
- ZIP (Phase 15): `~/workspace/master-research-audit/Project_64_Insider_Trading.zip` contains the complete `Project_64_Insider_Trading/` folder (extracts to `Project_64_Insider_Trading/Alg/...`). The ZIP was built fresh (never appended), extracted to a temp dir and verified: all 19 deliverables present (29 files including the 11 graphs), unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside the extracted copy. ZIP size and SHA-256 are recorded in the audit log (they are not repeated here because this checklist is itself inside the ZIP and cannot contain the ZIP's hash of itself — the ZIP hash is in the delivery report and the audit log).
- Originals untouched: nothing under the originals tree was edited, overwritten, or deleted in Phases 13–15 (no notebook execution was performed in this phase, so no `results_summary.csv` side effect could occur). Re-verified after this phase's work: `md5sum -c working/64/pre_run_md5.txt` from inside the project folder — **25/25 OK, 0 FAILED**. Nothing was submitted to or modified on Kaggle or GitHub.

## 6. Section 18 status recommendation — VERIFIED WITH LIMITATIONS (PROPOSED)

**Proposed label: VERIFIED WITH LIMITATIONS** (from the allowed set: VERIFIED, VERIFIED WITH LIMITATIONS, NEEDS CORRECTION, NOT VERIFIED, BLOCKED). Proposed by the Phases 13/14/15 worker; the coordinator/parent confirms the final label.

**Justification.** The work itself is verified to the full extent the audit program can verify it:

- The final notebook (47 code cells, 0 markdown, 0 comments, 0 docstrings) executes clean from a clean kernel (Phase 12, delivered run 546.6 s, 0 errors) and the shipped executed copy is byte-identical to the Phase 12 final notebook.
- Every headline number that can be checked reproduces exactly (Phase 3 clean-kernel re-execution, 0 differing cells; Phase 5+6 independent refits, 0.0000 deltas on all four model rows incl. every CV fold; Phase 12 headline reproduction table, every row matched; Phase 22 DOCX↔PDF key-number cross-check, 0 mismatches across 740 numbers; this phase's 18-number DOCX↔PDF spot-check, 0 deltas).
- All 13 MUST-FIX reviewer items were implemented; the validation redesign R2 conditioned its verdict on was executed (S1: validation split + 7-day embargo + nested CV + burn-in + event/lag arms + 3 seeds) and its composition FAIL is disclosed, not hidden; the Japan/Brazil investigation (S2), event-level sensitivity (S3), lag arms (S4), calibration + thresholds (S5), repeated seeds + regularisation (S6), 300-dpi figures (S7), SHAP/permutation (S10) were all executed.
- The figures are the 300-dpi set, visually checked, byte-identical to the Phase 12 verified figures.
- The licence is verified (CC BY 4.0, Credit: PandorLabs), unlike Projects 60/61 where the licence was the blocker.

**Why not VERIFIED:** six limitations prevent an unqualified label, and marking VERIFIED just because the notebook executes would misrepresent them:

1. **S1 composition FAIL.** Hong Kong is 0.00% of the fit window and 16.33% of validation, over the 0.03 reject rule; no calendar draw can satisfy it, and the validation crown (0.8053, a 0.0002 near-tie) does not transfer to the locked test (0.7855 vs 0.7917). The validation design is therefore not a clean substitute for the spent test set.
2. **The test set was spent on selection (X5).** The original project selected by test accuracy with no validation split; the headline is bounded (winner's curse +0.01 points) but the procedure cannot be retroactively un-spent.
3. **S8 "first" is search-only.** The Kaggle Code tab was not opened live and the Hugging Face starter-notebook fetch failed with HTTP 429, so "first classifier built on this dataset" stands only as "first as far as search can establish".
4. **Zhao arXiv ID/year unresolved (S9).** Zhao is cited by author/title/year only; the paper text says January 2025 while the arXiv identifier returned in search (2602.06198) encodes February 2026.
5. **PH code A undecoded; Japan price/shares/value 100% missing in the clean set.** 413 BUY rows carry an undecodable transaction code, and the planned Japan present-vs-missing accuracy comparison was impossible (n=0 price-present JP test rows).
6. **No market data / no returns arm (X2).** No returns, profit, investment-advice, unlawful-trading or future-behaviour sentence is supportable, so the paper is a benchmarking-methods paper only — Quantitative Finance is a stretch venue until a returns arm exists, and N1–N7 (returns arm, sequence comparator, per-country models, second period, insider-level features, full-dataset re-run, open-market-only variant) are all future work.

**Why not a lower label:** NEEDS CORRECTION would require an uncorrected defect in the deliverables — there is none (every MUST-FIX item is implemented; the residuals above are missing experiments and disclosed limitations, not wrong results in the shipped files). NOT VERIFIED / BLOCKED would misrepresent a package whose numbers, code, figures, and paper all pass QC; the missing items block *submission as-is without the Phase 11 conditions*, not verification of the work that was done. VERIFIED WITH LIMITATIONS is the honest label: the audit is complete, the numbers are verified to the extent the data and machine allow, and the limitations that remain are disclosed in the paper's Abstract and Limitations sections, not hidden.
