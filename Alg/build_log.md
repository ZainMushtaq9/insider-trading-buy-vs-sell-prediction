# Build Log — Project 64: Insider Trading: BUY vs SELL Prediction (Phase 13)

- **Date:** 8 December 2026
- **Worker:** Phases 13/14/15 delivery worker (parent orchestrator 0eb536b7)
- **Delivery folder:** `~/workspace/master-research-audit/Project_64_Insider_Trading/Alg/`
- **Pattern:** mirrors the Projects 58–63 delivery folders (`Project_63_Cotton_Leaf_Disease/Alg/` is the closest template), with the same two deliberate, task-directed differences recorded below (shipped `results_summary.csv`; separate `build_log.md` + `verification_log.md`).

## Sources (nothing rebuilt, nothing edited)

All files below were **copied** (not rebuilt, not re-rendered, not edited) from the verified Phase 12 / Phase 22 sources. The paper DOCX/PDF are the Phase 22 builds, byte-identical to `working/64/final/` — the paper was **not** rebuilt in this phase.

| Delivered file | Source | Size (bytes) | md5 (delivered = source) |
|---|---|---|---|
| `64-final.ipynb` | `working/64/final/64-final.ipynb` | 1,987,830 | `a98e0675cfa41deba8985b5e9d3862ea` |
| `Project_Final_Report.docx` | `working/64/final/Project_Final_Report.docx` | 1,145,546 | `b273034bb82c3ec61738155788a40713` |
| `Project_Final_Report.pdf` | `working/64/final/Project_Final_Report.pdf` | 1,465,698 | `f0d946791748e454fab30445765e0b5c` |
| `REPORT-corrected.md` | `working/64/final/REPORT-corrected.md` | 70,189 | `8a35b736e37d8684632d6afddfbb701e` |
| `results_summary.csv` | `working/64/final/results_summary.csv` | 1,748 | `6bf9f08fbb716ab0ec4825b742f9b58b` |
| `graphs/fig01_buy_share_by_country.png` | `working/64/final/figures/fig01_buy_share_by_country.png` | 100,132 | `8dacf7a28f6d1199df2edfb123aed3f6` |
| `graphs/fig02_log_price.png` | `working/64/final/figures/fig02_log_price.png` | 71,978 | `3716b045fb07b7bbad743034e8d4a8cd` |
| `graphs/fig03_log_value.png` | `working/64/final/figures/fig03_log_value.png` | 62,075 | `7e87c2d2ce7fd7fbbe0cafa7bcbbbe82` |
| `graphs/fig04_reporting_lag.png` | `working/64/final/figures/fig04_reporting_lag.png` | 79,102 | `c2d90aafc9e00c49567afc3e56739323` |
| `graphs/fig05_weekly_trend.png` | `working/64/final/figures/fig05_weekly_trend.png` | 250,227 | `e20538fd0886b79056eeaf5f46e37c7a` |
| `graphs/fig06_confusion_matrix.png` | `working/64/final/figures/fig06_confusion_matrix.png` | 65,168 | `67d64825fd90228294da295ff4cef461` |
| `graphs/fig07_feature_importance.png` | `working/64/final/figures/fig07_feature_importance.png` | 162,793 | `5dc73d70de5956622ba10d61547ff015` |
| `graphs/fig08_model_comparison.png` | `working/64/final/figures/fig08_model_comparison.png` | 108,794 | `8c27b00a14a3174629fd1f0c41d7b9fb` |
| `graphs/fig09_per_country.png` | `working/64/final/figures/fig09_per_country.png` | 124,500 | `aeedebbf415b4cdbeedb1a80f5c3124b` |
| `graphs/fig10_reliability.png` | `working/64/final/figures/fig10_reliability.png` | 160,985 | `1f2da8748243788fb5f11c793bcd7a91` |
| `graphs/fig11_shap_importance.png` | `working/64/final/figures/fig11_shap_importance.png` | 164,594 | `4fefd2da1803d8107e92ff8b8e296c4d` |
| `phase2_dataset_audit.md` | `working/64/phase2_dataset_audit.md` | 28,516 | `7757e24c32a62b01ce6274732ef9421d` |
| `phase3_code_audit.md` | `working/64/phase3_code_audit.md` | 27,448 | `ce04135375dc87241b2938257fdd8a8b` |
| `phase4_novelty.md` | `working/64/phase4_novelty.md` | 54,556 | `7fa4c4689288b24adc9ac3498fa72370` |
| `phase5_6_model_validation.md` | `working/64/phase5_6_model_validation.md` | 51,949 | `8d82b592caae91e98b38e97823130b47` |
| `phase7_8_graphs_consistency.md` | `working/64/phase7_8_graphs_consistency.md` | 47,245 | `321ecb927103937c4b2d942d38808d99` |
| `phase9_10_domain_robustness.md` | `working/64/phase9_10_domain_robustness.md` | 110,179 | `4b6c273ac228ea13fa382c04763e23bb` |
| `phase11_reviewer_simulation.md` | `working/64/phase11_reviewer_simulation.md` | 108,901 | `51779e41b7b08cf8f37dd1720b3fd3a1` |
| `phase12_verification_log.md` | `working/64/final/phase12_verification_log.md` | 32,969 | `c29f5b87049e8f1be0f0b6bb75d13258` |

## Files written in this phase (new, not copies)

| File | What it is |
|---|---|
| `README.md` | Delivery index (headlines with qualifications, licence, contents, reproduce/verify instructions). |
| `Verification_Checklist.md` | Phase 14 full QC record (per-deliverable PASS/FAIL with measured values). |
| `build_log.md` | This file. |
| `verification_log.md` | Phase 14 QC summary (points to `Verification_Checklist.md` for the full record). |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in `Alg/` except itself, computed **after** all other files were final. |

## Differences from the 58–62 pattern (deliberate, recorded)

1. **`results_summary.csv` is shipped.** Projects 58–62 did not ship their consolidated results CSV. The Phase 13/14/15 task for Project 64 explicitly names `results_summary.csv` as part of the delivery structure, so it is included (1,748 B, 7 data rows + header, provenance column). Recorded in the README and in `Verification_Checklist.md` §1 deliverable 14 / §4.
2. **`build_log.md` and `verification_log.md` are shipped.** The task names them as part of the delivery structure; Projects 58–62 carried the same information inside `phase12_verification_log.md` and `Verification_Checklist.md`. Both are present here as well, so nothing is lost.
3. **Figures folder is `graphs/`** (the 58–63 pattern name), not `figures/` — the PNGs are byte-identical to `working/64/final/figures/`.

## What was NOT done in this phase

- The final notebook was **not** re-executed (Phase 12 delivered run stands: 546.6 s, 0 errors).
- The paper was **not** rebuilt (Phase 22 builds stand; byte-identical copies).
- No source file under `working/64/` or `~/workspace/kaggle-original/64-insider-trading/` was modified, overwritten, or deleted. Originals re-verified 25/25 md5 OK after this phase's work (see `verification_log.md`).
- Nothing was sent to Kaggle or GitHub.
