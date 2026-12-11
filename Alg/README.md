# Project 64 — Insider Trading: BUY vs SELL Prediction

**Delivery folder:** `~/workspace/master-research-audit/Project_64_Insider_Trading/Alg/`
**Audit:** Master Research Audit, Project 64 (Scope A — Kaggle 58–65). Phases 1–12 + 22 complete; this folder is the Phases 13/14/15 delivery (final structure, quality control, packaging).
**Author:** Muhammad Zain Mushtaq
**Dataset:** Global Insider Trading Filings: 25 Countries — Kaggle `pandorlabs/global-insider-trading-filings` (file `insider_filings_2026q3.csv`, 50,068,429 B, md5 `051d2631bf00e377a794af018f00fc5b`). 137,513 rows, 29 columns, 25 countries raw; clean set 72,916 rows, 31 columns, 19 countries. Time split: train 40,986 / test 31,930. Overall BUY share 0.4741.

## Headline results

**Final notebook (delivered run, 8 Dec 2026 — verified, primary):**

- **LightGBM, test accuracy 0.7935** (n=31,930), Wilson 95% CI [0.7891, 0.7980]
- **Macro-F1 0.7917** (bootstrap 95% CI [0.7874, 0.7960], 1,000 resamples), **ROC-AUC 0.8998**
- **XGBoost 0.7919 — a statistical tie** (McNemar p = 0.2827; discordant pairs 1,153 vs 1,101). LightGBM does not "beat" XGBoost.
- **Confusion matrix [[11,151, 4,802], [1,790, 14,187]]** — SELL recall 0.699 vs BUY recall 0.888; false BUYs 4,802 vs false SELLs 1,790 (2.68×). The errors are not roughly balanced.
- Baselines: majority class 0.4996; per-country majority 0.7060.
- Demo (first three test rows by earliest timestamp): **2 / 3 correct** (BR HAGA S.A. 0.7566 WRONG; CA Etruscus 0.9777 and 0.9774 correct).

**Qualifications (read before quoting any headline):** the published 0.8419 XGBoost test accuracy is **disclosed as inflated** — same-timestamp batch filings leaked into the cluster features (61.7% of all `prior7_buys` counts, 77.4% in train, come from filings published at the exact same timestamp as the current filing). 0.8419 is never presented as the honest result anywhere in this folder. The headline was selected on the test set with no validation split in the original project (winner's-curse bound +0.01 points); the Phase 12 validation redesign (S1) fixes the procedure going forward but its crown does **not** transfer to the locked test (regularised LightGBM validation macro-F1 0.8053, a 0.0002 near-tie over XGBoost 0.8051, scores 0.7855 on the locked test vs the standard split's 0.7917). The S1 composition check **FAILS**: Hong Kong is 0.00% of the fit window and 16.33% of validation, over the 0.03 reject rule — no calendar draw can satisfy it. Per-country accuracy spans 0.44 (BE, n=100) to 0.93 (US, n=9,746); Japan 0.5848 (n=2,755) and Brazil 0.6404 (n=1,243) are weak — Brazil's weakness is a lag story (1,241 of 1,243 test rows are high-lag), Japan's price/shares/value are 100% missing in the clean set. The high-lag third of the test set scores 0.6654 (SELL recall 0.430). Event-level accuracy is 0.7836 vs line-level 0.7935. This is a benchmarking / validation-methodology contribution — **a direction-sorter of already-filed disclosures, not evidence about returns, profit, investment advice, unlawful trading, or future insider behaviour** — no market data exists on disk, so no returns sentence is supportable. The "first classifier built on this dataset (published November 2026)" claim is qualified as "first as far as search can establish": the Kaggle Code tab was not opened live and the Hugging Face starter-notebook fetch failed with HTTP 429.

## Licence — READ BEFORE SUBMISSION

The dataset licence is **CC BY 4.0, Credit: PandorLabs (pandorlabs.com)** — verified from two independent official sources (Kaggle dataset page text fetched 8 Dec 2026 + the publisher's own pandorlabs.com blog; Phase 2 §6). **The paper is NOT SUBMITTED** (stated in the front matter, reading note, licence note and footer of both paper outputs). Target venue: *EPJ Data Science* (Mazzarisi et al. 2024, *EPJ Data Sci* 13:66); fallback: *Expert Systems with Applications* (Baltakys et al. 2023, *Expert Syst. Appl.* 228, 120285); stretch: *Quantitative Finance* — only after a returns arm exists. Framed as a benchmarking-methods paper, NOT a finance/trading paper.

## What is in this folder

| File | What it is |
|---|---|
| `64-final.ipynb` | **The EXECUTED final notebook** (1,987,830 B): 47 code cells, 0 markdown, 0 comments, 0 docstrings; exec 1–47 sequential, 0 errors, 0 stderr, 11 inline PNGs; delivered run 546.6 s (Phase 12). |
| `Project_Final_Report.docx` | Final research paper, DOCX (1,145,546 B): 16,348 words, 14 sections, 18 tables, 11 figures, 23 references. |
| `Project_Final_Report.pdf` | Same paper, PDF (1,465,698 B, 43 pages, A4). DOCX and PDF were built from one content model, so they cannot drift; Phase 22 cross-check PASS, 0 numeric mismatches over 740 key numbers; this phase's 18-number spot-check also 0 deltas (see `Verification_Checklist.md` §1). |
| `REPORT-corrected.md` | The Phase 12 corrected report (70,189 B, 10,997 words) — the paper's source text. Byte-identical to `working/64/final/REPORT-corrected.md`; 0 placeholders. |
| `results_summary.csv` | Consolidated results table (1,748 B, 7 data rows + header) with a provenance column labelling every row as final-notebook run, or Phase 12 validation-redesign arm. Shipped here per the Phase 13/14/15 task — unlike Projects 58–62, which did not ship their consolidated CSV. |
| `graphs/` | The 11 figures (fig01–fig11, PNG, 300 dpi), byte-identical to the Phase 12 verified figures. |
| `phase2_dataset_audit.md` | Phase 2 — dataset authenticity & quality audit (137,513 rows verified exactly from disk; licence CC BY 4.0 verified from two sources; 61.7% same-timestamp cluster share; 9 findings: 2 Major, 4 Minor, 3 Info; verdict PASS WITH QUALIFICATIONS). |
| `phase3_code_audit.md` | Phase 3 — notebook code audit (original re-execution PASS, 0 differing cells; corrected notebook; 14 issues: 2 Major, 5 Minor, 7 Info — incl. the hard-coded cell-30 results rows, verified accurate by independent re-execution). |
| `phase4_novelty.md` | Phase 4 — research gap & novelty (20 sources surveyed, 2020–2026; novelty E Strong / C, D, H Moderate / rest Weak or None; 19 banned claims; 14 open items). |
| `phase5_6_model_validation.md` | Phases 5+6 — model & technology audit + training/validation verification (all four models refit on original AND corrected features, every stored number reproduces to 0.0000 incl. every CV fold; 8-check tally 4 PASS / 1 qualified PASS / 1 PARTIAL / 1 FAIL — selection by test, no validation split; 13 issues C64-1–C64-13). |
| `phase7_8_graphs_consistency.md` | Phases 7+8 — graph audit + report/notebook consistency audit (published figures PASS 5 / FAIL 1 — fig06 title clipped to false "lr=0"; corrected fig06/fig07 FAIL 2; REPORT/README 19 issues: 2 Critical, 3 Major, 14 Minor). |
| `phase9_10_domain_robustness.md` | Phases 9+10 — domain review + statistical robustness (corrected LightGBM CM verified from stored predictions; SELL weak class; per-country and lag-tercile failure structure; calibration; test-selection quantified; 31 verbatim overreaching sentences; 18 issues D64-1–D64-18: 6 Major, 8 Minor, 4 Info). |
| `phase11_reviewer_simulation.md` | Phase 11 — three simulated reviewers (R1 Major Revision; R2 Major Revision conditional on S1 being executed; R3 Reject as a finance/trading paper / Major Revision as a benchmarking-methods paper) + consolidated Major Revision decision and 36 items (MUST-FIX 13 / SHOULD-FIX 10 / NICE-TO-HAVE 7 / CANNOT-FIX 6). |
| `phase12_verification_log.md` | Phase 12 — verification log for the final notebook, figures and corrected report (MUST-FIX 13/13 DONE; SHOULD-FIX 9/10 — S8 partial, search-only; NICE-TO-HAVE 0/7; CANNOT-FIX 6/6 disclosed; S1 composition FAIL; originals 25/25 md5 OK). |
| `build_log.md` | Phase 13 — this delivery's build record (what was copied, from where, with byte-identity hashes). |
| `verification_log.md` | Phase 14 — this delivery's QC record (summary; the full per-deliverable record is `Verification_Checklist.md`). |
| `Verification_Checklist.md` | Phase 14 — full quality-control record (per-deliverable PASS/FAIL with measured values). |
| `README.md` | This file — delivery index. |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in this folder except itself. Verify with `sha256sum -c SHA256SUMS.txt` from inside this folder. |

**Deliverable filenames:** this folder ships `Project_Final_Report.docx` / `.pdf` — the same names as Projects 58/59/60/62/63. Project 61 used `Project_61_Final_Report.*`. The names were **kept as built** (they match the delivery pattern and the Phase 22 build outputs); no rename was made.

**Figures folder name:** the figures live in `graphs/` (the 58–63 delivery-pattern name), not `figures/` — the PNGs are byte-identical to `working/64/final/figures/`.

**Not shipped:** the pre-execution clean notebook (`64-final.pre-exec.ipynb`, 106,049 B) and the archived run artefacts (`final/run/`, `exec_log.txt`, `run_final.log`, `phase22_crosscheck.md`, `crosscheck64.py`, `build_paper64.py`, `build_final.py`, `build_final_cells.py`, `build_corrected.py`, `Project_Final_Report.html`) remain in `working/64/final/` and `working/64/`, unedited. Nothing was excluded for carrying a wrong number (see `Verification_Checklist.md` §4 — the sweep found none in the shipped set).

## How to reproduce

1. Original data and notebooks are under `~/workspace/kaggle-original/64-insider-trading/` (never modified; pre/post-run md5 of 25 files identical — see `phase12_verification_log.md` §3).
2. Open `64-final.ipynb` and run all cells in a clean kernel (`~/workspace/venv_nb/bin/python`: Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, pandas 3.1.1, SHAP 0.54.1; ~9 min on the audit machine — delivered run 546.6 s). The notebook reads the original `insider_filings_2026q3.csv` read-only and writes only into its own run directory.
3. The paper is generated from `working/64/build_paper64.py` (python-docx + WeasyPrint 70.0) from `REPORT-corrected.md` + the Phase 12 log; the DOCX/PDF in this folder are the Phase 22 outputs, not re-rendered here.

## How to verify this delivery

```bash
cd ~/workspace/master-research-audit/Project_64_Insider_Trading/Alg
sha256sum -c SHA256SUMS.txt   # every file must report OK
```

`Verification_Checklist.md` records the full QC: notebook cell/comment/docstring/execution counts, DOCX/PDF section and caption counts, key-number counts identical in DOCX and PDF, all 11 figures at 300 dpi and byte-identical to the Phase 12 verified figures, and md5 byte-identity of every copied file against its source.

## Status

Proposed Section 18 label: **VERIFIED WITH LIMITATIONS** (proposal only — the coordinator/parent confirms the final label). See `Verification_Checklist.md` §6 for the justification. Nothing in this folder has been submitted to, or modified on, Kaggle or GitHub.
