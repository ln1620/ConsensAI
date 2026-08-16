# RAMDocs — dataset inspection (Phase 2)

Fetched from `HanNight/RAMDocs` (Wang et al., COLM 2025). 500 total examples.
Split frozen with seed=42, calibration_fraction=0.2, test_subset_size=250.

**No leakage**: the test split below must not influence any trust-model
parameter, threshold (τ_high, ε), or evidence-weight coefficient. Those are
fit only on the calibration split.

## Document type totals (whole dataset)

| type | count |
|---|---|
| correct | 1918 |
| misinfo | 307 |
| noise | 541 |

## Documents-per-example distribution

1:4, 2:37, 3:59, 4:78, 5:84, 6:78, 7:59, 8:46, 9:29, 10:19, 11:5, 12:2

## Stratification: (ambiguity_level, misinfo_level) — whole dataset

ambiguity_level = len(gold_answers) ∈ {1,2,3}; misinfo_level = len(wrong_answers) ∈ {0,1,2}.
No explicit noise_level/misinfo_level field exists in RAMDocs — these are derived, confirmed against the raw data.

| ambiguity_level | misinfo_level | n |
|---|---|---|
| 1 | 0 | 34 |
| 1 | 1 | 37 |
| 1 | 2 | 29 |
| 2 | 0 | 82 |
| 2 | 1 | 73 |
| 2 | 2 | 45 |
| 3 | 0 | 78 |
| 3 | 1 | 71 |
| 3 | 2 | 51 |

## Split sizes

- calibration: 100
- test: 250
- unused reserve: 150

### Calibration split strata

| ambiguity_level | misinfo_level | n |
|---|---|---|
| 1 | 0 | 7 |
| 1 | 1 | 7 |
| 1 | 2 | 6 |
| 2 | 0 | 16 |
| 2 | 1 | 15 |
| 2 | 2 | 9 |
| 3 | 0 | 16 |
| 3 | 1 | 14 |
| 3 | 2 | 10 |

### Test split strata

| ambiguity_level | misinfo_level | n |
|---|---|---|
| 1 | 0 | 19 |
| 1 | 1 | 22 |
| 1 | 2 | 16 |
| 2 | 0 | 41 |
| 2 | 1 | 36 |
| 2 | 2 | 21 |
| 3 | 0 | 36 |
| 3 | 1 | 36 |
| 3 | 2 | 23 |
