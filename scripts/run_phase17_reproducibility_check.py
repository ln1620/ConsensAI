#!/usr/bin/env python3
"""Phase 17 -- run the final supported pipeline (consensai.system) TWICE
over the same frozen inputs and diff every deterministic output: final
decisions, selected claims, trust trajectories, coverage, accuracy,
no-decision behavior. A matching aggregate accuracy alone is NOT accepted
as proof of reproducibility -- every per-example field is compared.

python scripts/run_phase17_reproducibility_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.logging_utils import read_jsonl
from consensai.system import AGENT_IDS, run_sequential_simulation

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {a: LOG_DIR / f"phase4_independent_test_{a}.jsonl" for a in AGENT_IDS}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
OUT_PATH = LOG_DIR / "phase17_reproducibility_check.json"


def run_once():
    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    example_ids = sorted(phase5.keys())
    claims_by_id = {eid: {a: phase4[a][eid]["claim"] for a in AGENT_IDS} for eid in example_ids}
    clusters_by_id = {eid: phase5[eid]["clusters"] for eid in example_ids}
    correct_by_id = {eid: {a: phase4[a][eid]["correct"] for a in AGENT_IDS} for eid in example_ids}
    records, system = run_sequential_simulation(example_ids, claims_by_id, clusters_by_id, correct_by_id)
    return [r.to_dict() for r in records], system.store.to_dict()


def main() -> None:
    run1_records, run1_store = run_once()
    run2_records, run2_store = run_once()

    n = len(run1_records)
    assert n == len(run2_records)

    field_mismatches = {}
    for f in ["winning_cluster", "b4_claim", "decision_type", "trust_before", "trust_after", "representative_agent"]:
        n_diff = sum(1 for a, b in zip(run1_records, run2_records) if a[f] != b[f])
        if n_diff:
            field_mismatches[f] = n_diff

    records_identical = run1_records == run2_records
    trust_store_identical = run1_store == run2_store

    result = {
        "n": n,
        "records_byte_identical_across_two_runs": records_identical,
        "trust_store_final_state_identical_across_two_runs": trust_store_identical,
        "per_field_mismatch_counts": field_mismatches,
        "reproducible": records_identical and trust_store_identical,
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["reproducible"]:
        print("\nFAILED: outputs differ across two runs with identical frozen inputs.")
        sys.exit(1)
    print(f"\nPASSED: {n}/{n} records and final trust state byte-identical across two independent runs.")
    print(f"Result: {OUT_PATH}")


if __name__ == "__main__":
    main()
