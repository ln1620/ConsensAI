#!/usr/bin/env python3
"""Phase 18 -- run the EVALUATION (clustering + B1 + B4) twice from the
already-frozen Phase 18 holdout agent claims, and diff every deterministic
field. This tests EVALUATION reproducibility, not generation
reproducibility -- Ollama generation is only run once and frozen to
`phase18_holdout_agents_*.jsonl`; whether repeating generation itself is
byte-identical is a separate question, checked instead by
scripts/run_phase17_e2e_smoke_test.py's precedent (live claims matched
frozen ones months later) rather than repeated here at holdout scale.

python scripts/run_phase18_reproducibility_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.baselines.majority_vote import compute_b1_decision
from consensai.clustering import cluster_claims
from consensai.logging_utils import read_jsonl
from consensai.nli import NLIClassifier
from consensai.system import AGENT_IDS, PrimarySystem

LOG_DIR = Path("experiments/logs")
HOLDOUT_AGENT_PATHS = {a: LOG_DIR / f"phase18_holdout_agents_{a}.jsonl" for a in AGENT_IDS}
OUT_PATH = LOG_DIR / "phase18_reproducibility_check.json"


def run_once(nli):
    per_agent = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in HOLDOUT_AGENT_PATHS.items()}
    example_ids = sorted(set.intersection(*(set(d.keys()) for d in per_agent.values())))

    system = PrimarySystem(AGENT_IDS)
    records = []
    for ex_id in example_ids:
        claims = {a: per_agent[a][ex_id]["claim"] for a in AGENT_IDS}
        clusters = cluster_claims(ex_id, claims, nli).clusters
        b1 = compute_b1_decision(ex_id, claims, clusters)
        b4 = system.decide(ex_id, claims, clusters)
        per_agent_correct = {a: per_agent[a][ex_id]["correct"] for a in AGENT_IDS}
        for a in AGENT_IDS:
            system.observe(a, per_agent_correct[a], sequence_id=ex_id)
        records.append({
            "example_id": ex_id, "b1_claim": b1.b1_claim, "b4_claim": b4.b4_claim,
            "winning_cluster": b4.winning_cluster, "decision_type": b4.decision_type,
            "trust_before": b4.trust_before, "trust_after": system.snapshot(),
        })
    return records, system.store.to_dict()


def main() -> None:
    for p in HOLDOUT_AGENT_PATHS.values():
        if not p.exists():
            sys.exit(f"Required input missing: {p}. Run scripts/run_phase18_holdout_agents.py first.")

    nli = NLIClassifier()
    run1_records, run1_store = run_once(nli)
    run2_records, run2_store = run_once(nli)

    n = len(run1_records)
    field_mismatches = {}
    for f in ["b1_claim", "b4_claim", "winning_cluster", "decision_type", "trust_before", "trust_after"]:
        n_diff = sum(1 for a, b in zip(run1_records, run2_records) if a[f] != b[f])
        if n_diff:
            field_mismatches[f] = n_diff

    records_identical = run1_records == run2_records
    trust_identical = run1_store == run2_store

    result = {
        "n": n,
        "records_byte_identical_across_two_runs": records_identical,
        "trust_store_final_state_identical_across_two_runs": trust_identical,
        "per_field_mismatch_counts": field_mismatches,
        "evaluation_reproducible": records_identical and trust_identical,
        "note": "This checks EVALUATION reproducibility (clustering+B1+B4) from already-frozen agent "
                "claims, not LLM generation reproducibility -- generation happened once and was frozen.",
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if not result["evaluation_reproducible"]:
        print("\nFAILED: evaluation outputs differ across two runs with identical frozen inputs.")
        sys.exit(1)
    print(f"\nPASSED: {n}/{n} records and final trust state byte-identical across two independent evaluation runs.")


if __name__ == "__main__":
    main()
