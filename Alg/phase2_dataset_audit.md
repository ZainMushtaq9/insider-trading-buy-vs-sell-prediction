# Phase 2 — Dataset Authenticity & Quality Audit — Project 64: Insider Trading — BUY vs SELL Prediction

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026 ~09:00 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Project folder:** `~/workspace/kaggle-original/64-insider-trading/`
- **Dataset:** Kaggle `pandorlabs/global-insider-trading-filings` (file `insider_filings_2026q3.csv`, 50,068,429 B, md5 `051d2631bf00e377a794af018f00fc5b`)
- **Method:** independent recomputation from disk with `working/64/phase2_audit.py`
  (stdlib + pandas + NumPy, run from the project folder; no download — the dataset was already
  on disk). Full numeric output: `working/64/phase2_audit_results.json`. Follow-up quantification
  of the same-timestamp cluster-feature contribution: `working/64/phase2_followup.py` →
  `working/64/phase2_followup_results.json`. Licence verified from the Kaggle dataset page text
  (fetched 8 Dec 2026) and the publisher's own page (pandorlabs.com blog, same statement).
- **Verdict: PASS WITH QUALIFICATIONS.** Every headline count in REPORT.md / the notebook's stored
  outputs was reproduced exactly from disk (see §1), the clean-set derivation replays exactly
  (§4), the time split replays exactly (§5), and the licence (CC BY 4.0) is verified from two
  independent official sources (§6). Two Major qualifications: (a) the "past-only" cluster
  features are dominated by filings published at the *exact same timestamp* as the current filing —
  61.7% of all `prior7_buys` counts, 77.4% in train — so the "only filings published earlier"
  claim is false as implemented, and the top feature (`prior7_buys`, importance 0.1419) is mostly
  a same-batch effect (§7, P2-1); (b) REPORT §7.5 is labelled "(clean set)" but was computed on
  the pre-cleaning BUY+SELL set — on the clean set the lag-days story collapses from +8.70 days
  to +2.17 days (§8, P2-2). Both are corrected in the Phase 3 corrected notebook (P2-1) and
  flagged for Phase 12/22 (P2-2).

## 1. Reproduction summary — every published count verified exactly

| Claim (REPORT.md / notebook stored outputs) | Independent recomputation | Match |
|---|---|---|
| 137,513 rows, 29 columns | Same from disk; column list identical (29 names) | ✅ exact |
| 25 countries; US 52,766, CA 29,188, KR 13,455, HK 12,560, JP 7,633; top 3 = 69.38% | Same counts; top-3 share 69.38% | ✅ exact |
| 26 regulators (`source` distinct) | 26 distinct `source` values | ✅ exact |
| Trade types BUY 35,845 (26.07%), SELL 39,758 (28.91%), OTHER 61,910 (45.02%) | Same counts and shares | ✅ exact |
| BUY+SELL rows 75,603; overall BUY share 0.4741, SELL 0.5259 | Same | ✅ exact |
| filed_at 2026-08-13 → 2026-11-10, 90-day span; 1,549 unparseable | Same range; 1,549 unparseable | ✅ exact |
| transaction_date 1998-04-02 → 2027-10-01; 4,059 unparseable; 2,750 before 2026-01-01; 14 after 2026-11-10; 166 after own filing | Same in every figure | ✅ exact |
| Filings by month Aug 27,693 / Sep 48,232 / Oct 43,668 / Nov 16,371 | Same (sums to 135,964 = 137,513 − 1,549 unparseable) | ✅ exact |
| 0 exact duplicate rows; 49,367 duplicate `accession` values (88,146 unique) | Same; accession is a per-source filing id, not a row key (notebook states this) | ✅ exact |
| 21 currencies; USD 54,899, CAD 27,402, KRW 13,455; 8,143 missing currency | Same | ✅ exact |
| 12,974 unique issuers; 2,498 with 1 filing; 3,455 with 10+; 36,734 unique insiders | Same | ✅ exact |
| Relationships officer 54,747; director 37,499; tenPercentOwner 33,312; other 11,955 | Same | ✅ exact |
| `security_title` missing 12,778; 2,038 unique values; `insider_title` 4,834 unique | Same | ✅ exact |
| Missing per column (isin 122,666; insider_name_en 118,468; venue 84,463; transaction_nature 78,865; issuer_id 52,204; price 34,296; value 34,057; symbol 33,753; shares_owned_after 17,096; shares 15,290; …) | Same in every column; 11 columns with zero missing | ✅ exact |
| BUY share by country (all 25: US 0.182, GB 0.916, KR 0.738, PH 0.857, …; AU 1.000 on n=2, BG 0.500 on n=4) | Same to 3 dp in all 25 countries | ✅ exact |
| Reporting lag median 3, mean 33.38, min −364, max 10,371; 166 negative; 12,072 same-day; 84,915 in 1–5 d; 23,297 in 6–30 d; 5,159 > 90 d; 5,608 missing; Brazil median 25 | Same in every figure | ✅ exact |
| Money fields: price zeros 10,967 / value zeros 11,209 / shares zeros 124 / shares_owned_after zeros 5,589, negatives 63; value vs shares×price: 92,222 rows, max rel. error 0.4729, 12 rows > 10%, 0 rows > 10× | Same | ✅ exact |
| Leakage proofs: `acquired_disposed` A 35,839 BUY / 71 SELL, D 6 BUY / 39,687 SELL (A→BUY 99.8%, D→SELL 99.98%); `transaction_code` 1,124 distinct, top codes single-direction (P 4,906/0, S 0/21,989, 장내매수(+) 7,575/0, 장내매도(-) 0/2,709) | Same crosstabs exactly | ✅ exact |
| Clean set 72,916 (BUY 47.05% / SELL 52.95%); 0 missing in key fields; 0 duplicates | Same (see §4) | ✅ exact |
| Time split train 40,986 / test 31,930; train BUY 0.4472, test BUY 0.5004; train range to 2026-09-30 23:52:20, test from 2026-10-01 00:00:00 | Same (see §5) | ✅ exact |
| Cluster features: prior7_count mean 16.46 / prior7_buys 6.15 / prior7_insiders 1.79 / prior30_count 29.88; 57,271 rows (78.5%) with prior7 > 0; 31,486 (43.2%) with prior7_buys > 0 | Same describe table to 2 dp; same counts | ✅ exact |
| Group means (pre-clean BUY+SELL set): log_price 4.508/4.091, log_value 12.802/12.182, log_shares 8.811/9.141, lag 15.974/24.670; corr with BUY: log_value −0.077, log_price −0.067 | Same — **but see §8: these are pre-cleaning values, not the clean set REPORT §7.5 labels them** | ⚠️ label wrong |
| `results_summary.csv` (702 B) byte-identical top-level vs `github/`; XGB + baseline rows match the notebook's stored outputs exactly | Same; LR/RF/LGBM rows are literals in notebook cell 30, not computed there (Phase 3, C-02) | ✅ for computed rows |
| Clean-set country coverage | **19 countries, not 25** — AT/AU/BG/CH/NL drop out entirely in cleaning (P2-9) | ⚠️ undisclosed |

Evidence commands (all run from the project folder; script `working/64/phase2_audit.py`,
elapsed 31.9 s): shape/columns → 137,513 × 29; cleaning replay → 72,916; split replay →
40,986/31,930; cluster-feature loop replay (same algorithm as notebook cell 26) → describe
table identical; crosstabs → identical; md5 of CSV `051d2631bf00e377a794af018f00fc5b`.

## 2. Source, organisation, and provenance

- **Source:** Kaggle dataset `pandorlabs/global-insider-trading-filings` ("Global Insider Trading
  Filings: 25 Countries"), file `insider_filings_2026q3.csv`. The Kaggle dataset page text (fetched
  8 Dec 2026) states: "137,513 insider transaction filings from 26 regulators and exchanges in 25
  countries, filed between 13 August and 10 November 2026, normalized into a single schema", and
  carries a per-country coverage table whose row counts match disk exactly for all 25 countries
  (US 52,766; CA 29,188; KR 13,455; HK 12,560; JP 7,633; IN 3,578; GB 3,503; AU 3,133; BR 2,747;
  CN 2,308 = Shanghai 1,515 + Shenzhen 793; FR 1,287; NO 766; ES 572; DE 534; CH 530; NZ 514;
  PH 488; IT 442; FI 370; PL 242; NL 226; BE 216; DK 205; BG 189; AT 61).
- **Descriptor:** the page notes the sample is a free 90-day extract of a ~5M-filing dataset updated
  daily; AU/JP/NZ/PL/BG/AT rows carry the announcement but no parsed price/share counts; JP rows
  are large-shareholding (≥5%) reports carrying `shares_owned_after`; the starter notebook shipped
  with the data is descriptive only (counts/plots, no model) — consistent with REPORT §4/§11.
  The page also warns "A few filings contain filer typos in `price` or `value`, so check outliers
  against `filing_url`" — the notebook's value-vs-shares×price check (cell 15) is the response to
  that warning, and it finds max relative error 0.4729 with 0 rows > 10× off.
- **Organisation on disk:** a single flat CSV at the project top level; **no `data/` folder**
  (Phase 1 noted this). The notebook reads the file from a candidate list (Kaggle input mount,
  then `insider_filings_2026q3.csv` beside the notebook, then `data/`), so it runs as stored;
  the docs tell the reader to place the download in `data/`. The 50 MB CSV is present at the top
  level (50,068,429 B) and correctly **absent** from `github/` — no `github/data/` directory exists
  (verified 8 Dec 2026; the staged copy was deleted in the 6 Dec verification loop).
- **No per-row provenance beyond the file:** each row carries `accession` (per-source filing id,
  reused across sources — 49,367 duplicates, correctly not treated as a row key) and `filing_url`
  (link to the original regulator disclosure). No sampling was applied; the notebook uses the full
  file as downloaded.

## 3. Class distribution and imbalance

| Set | Rows | BUY | SELL | BUY share |
|---|---|---|---|---|
| Raw BUY+SELL | 75,603 | 35,845 | 39,758 | 0.4741 |
| Clean | 72,916 | 34,303 | 38,613 | 0.4705 |
| Train (filed < 2026-10-01) | 40,986 | 18,329 | 22,657 | 0.4472 |
| Test (filed ≥ 2026-10-01) | 31,930 | 15,974 | 15,956 | 0.5004 |

- The raw OTHER share (45.02%) is the dominant cleaning step, not a class-imbalance problem: the
  BUY/SELL task itself is near-balanced (47/53 clean; test is almost exactly 50/50, which is why
  the majority baseline scores 0.4996 on test).
- BUY share varies enormously by country (US 0.182 on 26,895 vs GB 0.916 on 2,972, PH 0.857,
  KR 0.738, BR 0.391) — the structural fact that motivates the per-country majority baseline
  (0.7060). Two countries have trivially small BUY+SELL counts (AU n=2, buy share 1.000; BG n=4,
  0.500); REPORT's country table lists only the top 12, which is fine, but any per-country
  statement about AU/BG rests on 2–4 rows.

## 4. Clean-set derivation — 137,513 → 72,916 replays exactly

| Step (notebook cell 22) | Removed | Remaining | Verified |
|---|---|---|---|
| Drop OTHER `trade_type` | 61,910 | 75,603 | ✅ exact |
| Drop missing `filed_at` | 1,517 | 74,086 | ✅ exact |
| Drop unparseable or impossible `transaction_date` | 1,170 | 72,916 | ✅ exact |

Breakdown of the 1,170 bad-transaction-date drops (restricted to BUY/SELL rows with parseable
`filed_at`; the three reasons are mutually exclusive, 0 overlaps): unparseable 46; before
2026-01-01: 970; after its own filing date: 154. Total 46 + 970 + 154 = 1,170. Note the raw-df
counts quoted in REPORT §6 (2,750 before 2026; 166 after filing; 4,059 unparseable) are larger
because they are computed on all 137,513 rows including OTHER trade types and rows with missing
`filed_at` — both framings are correct for their own denominator; the cleaning-step counts are the
ones that sum to the clean set.

Cell 23 value fixes (verified): price = 0 → missing in 794 rows; value = 0 → missing in 1,008
rows; negative `shares_owned_after` → missing in 59 rows; value > 10× off shares×price drops 0
rows (max relative error on the clean set is below 10×). After cleaning: 0 missing in the five
key fields (`filed_dt`, `txn_dt`, `country`, `relationship`, `trade_type`); 0 exact duplicate
rows; `filed_at` range 2026-08-13 → 2026-11-10; `transaction_date` range 2026-01-02 →
2026-11-10. Money fields still carry missing values after cleaning (price 11,358; value 11,363;
shares 6,447; `shares_owned_after` 9,039) — handled downstream by median imputation, so REPORT
§6's "0 missing values in the key fields … 100% ready" is true only for the key fields, not for
the money fields (Info, P2-8).

## 5. Time split — 40,986 / 31,930 replays exactly, no straddle

- Split rule (cell 25): train = `filed_dt` < 2026-10-01 00:00:00 UTC; test = ≥ that instant.
  Replayed: train 40,986 (BUY 0.4472), test 31,930 (BUY 0.5004). Train filed range ends
  2026-09-30 23:52:20; test starts 2026-10-01 00:00:00. **No timestamp straddles the split.**
- The split is by *filing* date, not transaction date: a test filing can describe a transaction
  from before 1 October (median lag 3 days, long tail). That is the correct choice for the stated
  task (predict direction from the filing as it arrives) and matches REPORT §5 step 8.
- Cluster features for train rows cannot see test rows (test filings are all later in time), and
  the train-only medians / top-title / top-security lists (cell 27) are fit on train only — no
  split leakage through those. The one leakage-adjacent defect is *within*-timestamp, not
  across the split (§7).

## 6. Licence and permitted use — CC BY 4.0 VERIFIED

- **Kaggle dataset page (fetched 8 Dec 2026):** "## License — CC BY 4.0. Credit **PandorLabs
  (pandorlabs.com)**. The underlying filings are public disclosures published by the regulators
  listed above."
- **Publisher's own page (pandorlabs.com blog, via search 8 Dec 2026):** "We are releasing the
  last 90 days of it, 13 August to 10 November 2026, as a free dataset on Kaggle and Hugging Face
  under CC BY 4.0, with a starter notebook" and "License: CC BY 4.0. Credit PandorLabs
  (pandorlabs.com)." The Hugging Face dataset card likewise lists the dataset under a CC licence.
- **Conclusion:** CC BY 4.0 is verified from two independent official sources (Kaggle page +
  publisher page). Research use is permitted with attribution to PandorLabs. REPORT §11 states
  the licence correctly; the README does **not** mention a licence (Minor, P2-5) and the repo
  carries no licence file — low risk, since the dataset itself is not redistributed (the 50 MB CSV
  stays out of the repo by design) and REPORT §11 cites the dataset and licence.
- **Use limits:** the sample covers only 90 days; the full dataset (~5M filings) is a separate
  product. Filings are public regulatory disclosures; no personal data beyond insider names as
  published by the regulators. Price/value are in local currency (21 currencies) and are not
  comparable across countries without conversion — the notebook states this and uses
  `log_value_rel_country` (country-median-centred) instead.

## 7. Time-based leakage — the cluster features count same-timestamp filings (Major, P2-1)

The notebook's central leakage claim (REPORT §2/§4/§5, notebook cells 26–27) is that the
7/30-day cluster features are "built only from filings published earlier than the current filing,
so no future information leaks in". The implementation (cell 26) sorts each issuer's filings by
`filed_dt` and counts, for each filing at time `t`, the filings in `[t−7d, t)` — i.e. every earlier
*position* in the sorted order, **including filings whose `filed_dt` is exactly `t`**. The window
is positional, not strictly temporal. Measured independently (same algorithm, plus a same-timestamp
counter — `phase2_followup.py`):

| Measure | Value |
|---|---|
| Rows at exact midnight (00:00:00, batch publication) | 30,810 (42.3% of clean set) |
| Distinct `filed_dt` timestamps in clean set | 19,330 over 90 distinct dates; 6,934 timestamps carry > 1 row (max 2,797 rows at one timestamp) |
| Rows with ≥ 1 same-timestamp prior filing in the 7-day window | **41,776 (57.3% of clean set)** |
| Same-timestamp priors as a share of all `prior7_count` | **465,089 / 1,200,496 = 38.7%** |
| Same-timestamp priors as a share of all `prior7_buys` | **276,668 / 448,183 = 61.7%** |
| Same-timestamp share of `prior7_buys`, train / test | **77.4% / 48.8%** |
| Rows with ≥ 1 same-timestamp prior BUY | 21,823 (29.9%) |
| Rows whose *entire* `prior7_buys` is same-timestamp | 15,243 (20.9%) |
| Rows with a same-timestamp prior filing by the **same insider** | 31,689 (43.5%); 390,187 such filings |
| Rows whose entire `prior7_count` is same-timestamp | 22,913 (31.4%) |
| Max same-timestamp priors for one row | 369 (one issuer, one timestamp: 370 rows) |
| Strictly-earlier `prior7_count` mean | 10.09 (vs 16.46 as computed) |
| Strictly-earlier `prior7_buys` mean | 2.35 (vs 6.15 as computed) |
| Rows with any strictly-earlier prior filing in 7 days | 34,358 (47.1%, vs 57,271 / 78.5% as claimed) |
| Rows with any strictly-earlier prior BUY in 7 days | 16,243 (22.3%, vs 31,486 / 43.2% as claimed) |

What this means:

1. **The prose claim is false as implemented.** For the majority of rows, the "prior" cluster
   features include filings published at the identical instant — not earlier. The strongest model
   feature, `prior7_buys` (importance 0.1419), is 61.7% same-timestamp overall and 77.4% in train.
2. **Same-insider batch-mates are the core of it.** 390,187 same-timestamp priors come from the
   *same insider* as the current filing (43.5% of rows have at least one). These are almost
   certainly multiple transaction lines of a single disclosure event (e.g. one Form 4 with several
   lines, or one DART batch) split across rows — not "what the issuer did before". Counting a
   same-batch BUY line as "recent buying predicts more buying" is near-contemporaneous
   information, not history.
3. **The feature is order-dependent.** Within one timestamp, which rows count as "prior" for
   which is decided by `sort_values("filed_dt")` with the default (unstable) quicksort — an
   arbitrary order for tied timestamps. The feature values for batch-mates are therefore not
   uniquely defined by the data; see also P2-4 (demo tie).
4. **The honest reading, stated both ways:** (a) under a strict "published earlier" rule the
   features as built leak same-instant information, and the headline 0.8419 partly measures a
   same-batch effect — the corrected notebook (Phase 3, C-01) rebuilds the features with a strict
   `< t` bound and re-measures; (b) a defender could argue batch-mates are published
   simultaneously, so their direction *is* known at prediction time in a batch-publication world
   — but that is a different claim from "published earlier", it is not what REPORT states, and it
   still leaves the arbitrary within-batch ordering. Either way the current wording cannot stand.
5. **Not a train/test leak:** the split itself is clean (§5) — no test filing is counted in any
   train row's features, since all test filings are later in time. The defect is within-timestamp,
   not across the split. Note the train/test asymmetry (77.4% vs 48.8% same-timestamp share of
   `prior7_buys`): the feature's meaning drifts across the split, which also weakens the
   train→test generalisation story.

## 8. REPORT §7.5 is computed on the pre-cleaning set, not the clean set (Major, P2-2)

REPORT §7.5 is headed "Group means by direction (clean set)" and narrates: "BUY filings are
smaller in price and value, slightly larger in share count, and reported later (mean lag 24.7
days vs 16.0 days). … the strongest single correlation with BUY is only −0.077 (log value)".
Notebook cell 21, which produces those numbers, operates on `bs` — the BUY+SELL rows **before**
cleaning (75,603 rows, including unparseable/impossible dates and the extreme-lag rows the
cleaning step removes). Recomputed on the actual clean set (72,916 rows, same code):

| Feature | Pre-clean (REPORT §7.5) | Clean set (recomputed) |
|---|---|---|
| log_price SELL / BUY | 4.508 / 4.091 (diff −0.416) | 4.551 / 4.209 (diff −0.342) |
| log_value SELL / BUY | 12.802 / 12.182 (diff −0.620) | 12.884 / 12.570 (diff −0.314) |
| log_shares SELL / BUY | 8.811 / 9.141 (diff +0.330) | 8.792 / 9.163 (diff +0.372) |
| lag_days SELL / BUY | **15.974 / 24.670 (diff +8.696)** | **7.802 / 9.968 (diff +2.166)** |
| Corr with BUY: log_value / log_price / log_shares / lag_days | −0.077 / −0.067 / +0.049 / +0.030 | −0.042 / −0.055 / **+0.055** / +0.047 |
| Median lag BUY / SELL | 3.0 / 2.0 | 3.0 / 2.0 (unchanged) |

The directional statements survive (BUY filings are still smaller and slightly later), but the
lag story — the largest claimed group difference — shrinks 4× (from +8.70 days to +2.17 days)
because the pre-clean set contains the impossible/ancient transaction dates (lags up to 10,371
days) that cleaning removes. And the "strongest single correlation is −0.077 (log value)" claim
is wrong on the clean set: the strongest is log_shares at +0.055, and log_value's correlation
halves to −0.042. The table must be relabelled (pre-cleaning set) or recomputed on the clean set
(Phase 12/22; the corrected notebook emits the clean-set table in Phase 3).

## 9. Other quality observations

- **No unreadable/missing dataset file:** the 50 MB CSV reads cleanly (137,513 × 29, 0 unreadable
  rows); `pd.read_csv` with `low_memory=False` produces no dtype warnings in the audit run.
- **Outliers:** price max 2.83e7, value max 1.03e13, shares max 7.40e11, `shares_owned_after` max
  6.33e10 and min −1.77e6 — extreme but real (multi-currency, large holders); the notebook's
  value-vs-shares×price check finds no row more than 10× inconsistent, and only 12 rows > 10%
  off, so there is no evidence of systematic corruption. `log1p` transforms tame the tails for
  modelling.
- **Bias / coverage:** filings are regulator disclosures, not a sample — coverage is whatever the
  26 regulators publish. US dominates (38.4% of rows) and its BUY share (0.182) is an outlier;
  the model leans on `country`/`source` one-hots (importance 0.1152 for `source_SEC EDGAR`,
  0.0824 for `country_US`). No demographic fields exist, so no fairness analysis is possible.
  The 90-day window means no seasonal or annual pattern can be estimated.
- **Label quality:** `trade_type` is a normalised direction supplied by the data publisher
  (BUY/SELL/OTHER); the notebook does not relabel anything. The two leak fields are excluded
  from modelling and are absent from the feature lists (verified in notebook cell 27 source:
  neither `acquired_disposed` nor `transaction_code` appears in NUM/CAT). `transaction_nature`,
  `filing_url`, `accession`, `issuer_id`, `symbol`, `isin`, `insider_name` are likewise unused.
- **`holding_ratio` division by zero (Minor, P2-3):** cell 27 computes
  `shares / shares_owned_after` clipped to [0, 2]. In the clean set, 1,416 rows have
  `shares_owned_after == 0`; of those, 1,220 have shares > 0, so their ratio is inf and is
  silently clipped to 2.0 — the clip ceiling — conflating "sold everything / zero holding" with
  "genuinely large ratio" (a further 640 rows have a genuine ratio > 2 and are also clipped to
  2.0). 13 rows are 0/0 → NaN → median-imputed. The fix (Phase 3, C-06) is to set the ratio to
  NaN where the holding is 0 and let the imputer handle it.
- **Demo tie fragility (Minor, P2-4):** 193 test rows share the earliest test timestamp
  (2026-10-01 00:00:00). The demo's "first 3 test filings in chronological order" are chosen
  among those 193 by `sort_values("filed_dt")` with the default unstable quicksort (no `kind=`
  anywhere in the notebook). The stored demo rows (KR 오이솔루션 / 솔트룩스 / 벡트로보틱스)
  reproduced exactly in this audit's replay on pandas 3.1.1, but the selection is not defined by
  the data alone and could change across pandas versions. Fix: `kind="stable"` plus a secondary
  sort key (Phase 3, C-05).
- **Five countries drop out of the clean set entirely (Minor, P2-9):** the clean set covers
  **19 countries, not 25**. AT (37 BUY+SELL rows), AU (2) and BG (4) lose every row because all
  their `transaction_date` values are unparseable; CH (519) and NL (205) lose every row because
  all their `filed_at` values are missing. The three missing-`filed_at` sources (SIX Exchange
  Regulation, AFM, Shenzhen Stock Exchange — 519 + 205 + 793 = 1,517 rows) account for *all*
  1,517 missing-`filed_at` drops in the raw file. CN keeps only its Shanghai rows (1,509 of
  2,308); IT keeps 194 of 329; JP loses 168 rows to pre-2026 transaction dates. Train and test
  cover the same 19 countries (no test country is unseen in train, so the per-country baseline's
  `fillna(maj)` fallback never triggers). REPORT's "25 countries" framing is true of the raw
  file only; the modelled set is 19 countries and REPORT never states that.
- **Figure/CSV staging:** `figures/` (7 PNGs) and `github/figures/` (7 PNGs) are byte-identical
  sets; `results_summary.csv` is byte-identical at top level and in `github/` (702 B both).
  The staged CSV's XGB/baseline rows match the notebook's stored outputs exactly; the LR/RF/LGBM
  rows are literals transcribed from the model-selection run (see Phase 3, C-02 — they are
  re-verified by independent re-execution there, not by this dataset audit).

## 10. Findings register (Phase 2)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| P2-1 | **Major** | Cluster features count same-timestamp filings as "prior": 61.7% of all `prior7_buys` (77.4% in train) comes from filings at the exact same `filed_dt`; 43.5% of rows have a same-timestamp prior filing by the same insider (390,187 filings). The "only filings published earlier" claim (REPORT §2/§4/§5, cell 26) is false as implemented; the top feature is mostly a same-batch effect, and within-batch ordering is arbitrary (unstable sort). | §7; `phase2_followup_results.json` |
| P2-2 | **Major** | REPORT §7.5 labelled "(clean set)" but computed on the pre-cleaning BUY+SELL set (cell 21 on `bs`). Clean-set lag difference is +2.17 days, not +8.70; strongest correlation is log_shares +0.055, not log_value −0.077. Table + narrative must be corrected (Phase 12/22). | §8 |
| P2-3 | **Minor** | `holding_ratio`: 1,220 clean rows (1.67%) have shares > 0 with `shares_owned_after` = 0 → inf silently clipped to 2.0, conflated with genuine ratios ≥ 2; 13 rows are 0/0 → NaN. | §9; `phase2_audit_results.json` |
| P2-4 | **Minor** | Demo tie fragility: 193 test rows share the earliest test timestamp; first-3 selection depends on unstable sort order. | §9; §5 |
| P2-5 | **Minor** | README states no licence; REPORT §11 states CC BY 4.0 (verified). No licence file in the repo. Add licence + attribution to README in Phase 12/22. | §6 |
| P2-6 | **Info** | All headline counts reproduced exactly (see §1 table): 137,513 rows, cleaning 137,513 → 72,916, split 40,986/31,930, leakage proofs, lag stats, monthly counts, cluster describe. No fabrication or arithmetic error found in the dataset counts. | §1, §4, §5 |
| P2-7 | **Info** | 50 MB CSV present at project top level (50,068,429 B, md5 `051d…fc5b`), correctly absent from `github/`; `results_summary.csv` byte-identical top-level vs `github/`; figures byte-identical in both locations. | §2, §9 |
| P2-8 | **Info** | "0 missing in key fields / 100% ready" (§6) holds only for the five key fields; money fields still carry 6,447–11,363 missing values each, handled by median imputation. `accession` duplicates (49,367) are per-source ids, not row keys — correctly handled. | §4, §9 |
| P2-9 | **Minor** | Clean set covers 19 countries, not 25: AT/AU/BG lose all BUY+SELL rows (all `transaction_date` unparseable); CH/NL lose all rows (all `filed_at` missing); the three missing-`filed_at` sources (SIX, AFM, Shenzhen) are exactly the 1,517 missing-`filed_at` drops. REPORT's "25 countries" is raw-only and the clean-set count is never stated. | §9 |

## 11. Open items for later phases

1. Rebuild the cluster features with a strict `< t` bound and re-measure the headline (Phase 3
   corrected notebook, C-01) — the key question for Phases 5/6 is how much of 0.8419 survives
   without the same-batch signal.
2. Correct REPORT §7.5 (relabel as pre-cleaning or recompute on the clean set; fix the lag narrative
   and the strongest-correlation claim) — Phase 12/22.
3. Decide the `holding_ratio` zero-holding treatment and the demo sort stabilisation (Phase 3,
   C-05/C-06 — both fixed in the corrected notebook).
4. Add the CC BY 4.0 licence + PandorLabs attribution to the README — Phase 12/22.
5. Re-verify the LR/RF/LGBM `results_summary.csv` rows by independent re-execution (Phase 3, C-02
   verification) — they are literals in the final notebook, not computed there. **DONE in Phase 3:
   all 8 metrics × 3 models reproduce the staged values exactly at 4 dp** (see `phase3_code_audit.md` §3).
6. State the clean-set coverage (19 countries) in REPORT §6 and correct the "25 countries"
   framing to raw-only — Phase 12/22 (P2-9).

---
*Phase 2 complete. All numbers above are recomputed from disk in this audit; stored CSVs were used
only as the comparison target, never as the source of a claimed number. Licence verified from the
Kaggle dataset page and the publisher's page (both fetched 8 Dec 2026).*
