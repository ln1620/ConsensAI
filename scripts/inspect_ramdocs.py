#!/usr/bin/env python3
"""Phase 2: inspect RAMDocs, create the frozen calibration/test split, and
write both to disk as committed, reproducible artifacts.

Run once per seed. Re-running with the same seed reproduces the same split
(pure function of the data + seed); re-running with a different seed is a
deliberate act, not something that should happen by accident, so this
refuses to overwrite an existing split file silently.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.data import load_ramdocs, make_stratified_split, save_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default="data/ramdocs/RAMDocs_test.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-fraction", type=float, default=0.2)
    parser.add_argument("--test-subset-size", type=int, default=250)
    parser.add_argument("--force", action="store_true", help="Overwrite an existing split file.")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    if not data_path.exists():
        sys.exit(f"{data_path} not found — run scripts/fetch_ramdocs.py first.")

    examples = load_ramdocs(data_path)

    split_path = Path(f"data/ramdocs/splits_seed{args.seed}.json")
    if split_path.exists() and not args.force:
        sys.exit(
            f"{split_path} already exists — the split is frozen. "
            "Pass --force only if you deliberately mean to redefine it "
            "(this invalidates any calibration already done against it)."
        )

    split = make_stratified_split(
        examples,
        calibration_fraction=args.calibration_fraction,
        test_subset_size=args.test_subset_size,
        seed=args.seed,
    )
    save_split(split, split_path)

    # --- stats, computed over the full dataset and over each split ---
    by_id = {ex.id: ex for ex in examples}
    doc_type_totals = collections.Counter()
    n_docs_dist = collections.Counter()
    stratum_counts = collections.Counter()
    for ex in examples:
        for t, c in ex.doc_type_counts.items():
            doc_type_totals[t] += c
        n_docs_dist[ex.n_documents] += 1
        stratum_counts[ex.stratum] += 1

    def stratum_table(ids: list[str]) -> str:
        counts = collections.Counter(by_id[i].stratum for i in ids)
        lines = ["| ambiguity_level | misinfo_level | n |", "|---|---|---|"]
        for (amb, mis), n in sorted(counts.items()):
            lines.append(f"| {amb} | {mis} | {n} |")
        return "\n".join(lines)

    stats = f"""# RAMDocs — dataset inspection (Phase 2)

Fetched from `HanNight/RAMDocs` (Wang et al., COLM 2025). {len(examples)} total examples.
Split frozen with seed={args.seed}, calibration_fraction={args.calibration_fraction}, test_subset_size={args.test_subset_size}.

**No leakage**: the test split below must not influence any trust-model
parameter, threshold (τ_high, ε), or evidence-weight coefficient. Those are
fit only on the calibration split.

## Document type totals (whole dataset)

| type | count |
|---|---|
| correct | {doc_type_totals['correct']} |
| misinfo | {doc_type_totals['misinfo']} |
| noise | {doc_type_totals['noise']} |

## Documents-per-example distribution

{', '.join(f'{k}:{v}' for k, v in sorted(n_docs_dist.items()))}

## Stratification: (ambiguity_level, misinfo_level) — whole dataset

ambiguity_level = len(gold_answers) ∈ {{1,2,3}}; misinfo_level = len(wrong_answers) ∈ {{0,1,2}}.
No explicit noise_level/misinfo_level field exists in RAMDocs — these are derived, confirmed against the raw data.

{stratum_table([ex.id for ex in examples])}

## Split sizes

- calibration: {len(split.calibration_ids)}
- test: {len(split.test_ids)}
- unused reserve: {len(split.unused_ids)}

### Calibration split strata

{stratum_table(split.calibration_ids)}

### Test split strata

{stratum_table(split.test_ids)}
"""
    Path("data/ramdocs/STATS.md").write_text(stats)
    print(f"Split written: {split_path}")
    print("Stats written: data/ramdocs/STATS.md")
    print(f"calibration={len(split.calibration_ids)} test={len(split.test_ids)} unused={len(split.unused_ids)}")


if __name__ == "__main__":
    main()
