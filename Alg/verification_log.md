# Verification Log — Project 64: Insider Trading: BUY vs SELL Prediction (Phase 14)

- **Date:** 8 December 2026
- **Worker:** Phases 13/14/15 delivery worker (parent orchestrator 0eb536b7)
- **Delivery folder:** `~/workspace/master-research-audit/Project_64_Insider_Trading/Alg/`
- **Full record:** `Verification_Checklist.md` (per-deliverable PASS/FAIL with measured values). This file is the summary.

## Summary — 0 QC failures

All 19 deliverables passed every check. No file was re-done, no number was altered to pass a check, and no check was waived.

| # | Deliverable | Verdict |
|---|---|---|
| 1 | `64-final.ipynb` | PASS — 47 code cells, 0 md, 0 comments, 0 docstrings, exec 1–47, 0 errors, 0 stderr, 11 inline PNGs; md5-identical to Phase 12 final |
| 2 | `Project_Final_Report.docx` | PASS — 199 paras, 18 tables, 11 inline shapes, 14/14 sections, 11/11 figure captions, 18/18 table captions, 23 references; md5-identical to Phase 22 DOCX |
| 3 | `Project_Final_Report.pdf` | PASS — 43 pages A4, 11 embedded images, 14/14 sections; 18-number DOCX↔PDF spot-check, 0 deltas; md5-identical to Phase 22 PDF |
| 4 | `graphs/` (11 PNGs) | PASS — all 300 dpi, md5-identical to Phase 12 verified figures |
| 5 | `phase2_dataset_audit.md` | PASS — byte-identical to source |
| 6 | `phase3_code_audit.md` | PASS — byte-identical to source |
| 7 | `phase4_novelty.md` | PASS — byte-identical to source |
| 8 | `phase5_6_model_validation.md` | PASS — byte-identical to source |
| 9 | `phase7_8_graphs_consistency.md` | PASS — byte-identical to source |
| 10 | `phase9_10_domain_robustness.md` | PASS — byte-identical to source |
| 11 | `phase11_reviewer_simulation.md` | PASS — byte-identical to source |
| 12 | `phase12_verification_log.md` | PASS — byte-identical to source |
| 13 | `REPORT-corrected.md` | PASS — 10,997 words, 0 placeholders, byte-identical to source |
| 14 | `results_summary.csv` | PASS — 7 data rows + header, provenance column, byte-identical to source |
| 15 | `build_log.md` | PASS |
| 16 | `verification_log.md` | PASS (this file) |
| 17 | `Verification_Checklist.md` | PASS |
| 18 | `README.md` | PASS |
| 19 | `SHA256SUMS.txt` | PASS — all files OK in place (see below) |

## Checksums

`SHA256SUMS.txt` (28 entries — every file in `Alg/` except itself) verified with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.

## ZIP verification (Phase 15)

`~/workspace/master-research-audit/Project_64_Insider_Trading.zip` — built fresh (never appended), unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside a full re-extracted copy. ZIP size and SHA-256 are recorded in the audit log (`audit_logs/audit_log_64.md`).

## Originals

Re-verified after this phase's work: `md5sum -c working/64/pre_run_md5.txt` from inside `~/workspace/kaggle-original/64-insider-trading/` — **25/25 OK, 0 FAILED**. Nothing was submitted to or modified on Kaggle or GitHub.

## Residuals carried forward (not QC failures — disclosed limitations)

S1 composition FAIL (HK 0% of fit vs 16.33% of validation — disclosed; no calendar draw can satisfy the rule); S8 "first" search-only (Code tab not opened live; HF starter fetch failed HTTP 429); Zhao arXiv ID/year unresolved (cited by author/title/year only); PH code A undecoded (413 BUY rows); Japan price/shares/value 100% missing in the clean set; no market data / no returns arm (CANNOT-FIX X2); test set spent on selection (X5); single 90-day window (X1); no pre-August history (X3); insider motive unobservable (X4); published 0.8419 cannot be un-published (X6). All are stated in the paper's Abstract and Limitations sections and in `Verification_Checklist.md` §6, which proposes the Section 18 label **VERIFIED WITH LIMITATIONS** (coordinator/parent confirms the final label).
