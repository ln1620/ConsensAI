#!/usr/bin/env python3
"""Phase 17 -- structural end-to-end smoke test: ONE example, live agent
calls -> live clustering -> compute_b4_decision, proving the true
Question -> Agents -> Claims -> Decision path composes and runs, not just
the frozen-artifact replay path exercised by the reproduction test.

Bonus reproducibility check: same seed/model/prompt as Phase 4, so each
agent's live claim is compared against its own frozen Phase 4 claim for
this example -- if they match, generation is still deterministic months
later, not just within a single run.

This is NOT a metrics-producing run (n=1) and must never be cited as an
accuracy result. 3 new model calls + 1 new clustering call (Phase 4/5's
exact frozen code paths, unmodified).

python scripts/run_phase17_e2e_smoke_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.clustering import cluster_claims
from consensai.config import load_config
from consensai.cost_tracker import CostTracker
from consensai.data import load_ramdocs
from consensai.logging_utils import read_jsonl
from consensai.nli import NLIClassifier
from consensai.system import AGENT_IDS, PrimarySystem, run_agent_claims_live

LOG_DIR = Path("experiments/logs")
SMOKE_EXAMPLE_ID = "ramdocs_0001"  # first frozen test_id -- has a known frozen claim to diff against
OUT_PATH = LOG_DIR / "phase17_e2e_smoke_test.json"


def main() -> None:
    cfg = load_config("configs/phase4_independent.yaml")
    examples = load_ramdocs(cfg.dataset.path)
    example = next(ex for ex in examples if ex.id == SMOKE_EXAMPLE_ID)

    frozen_claims = {
        a: {r["example_id"]: r for r in read_jsonl(LOG_DIR / f"phase4_independent_test_{a}.jsonl")}[SMOKE_EXAMPLE_ID]
        for a in AGENT_IDS
    }

    tracker = CostTracker(ledger_path="experiments/cost_ledger_phase17_smoke.jsonl")
    print(f"=== Live agent calls for {SMOKE_EXAMPLE_ID} (question -> claims) ===")
    live_records = run_agent_claims_live(example, seed=cfg.seed, tracker=tracker)

    claim_matches = {a: live_records[a]["claim"] == frozen_claims[a]["claim"] for a in AGENT_IDS}
    for a in AGENT_IDS:
        print(f"  {a}: live={live_records[a]['claim']!r}  frozen={frozen_claims[a]['claim']!r}  "
              f"match={claim_matches[a]}")

    print("\n=== Live clustering (claims -> clusters) ===")
    nli = NLIClassifier()
    claims = {a: live_records[a]["claim"] for a in AGENT_IDS}
    cluster_result = cluster_claims(SMOKE_EXAMPLE_ID, claims, nli)
    print(f"  clusters: {cluster_result.clusters}")

    print("\n=== Decision (clusters -> B4 decision) ===")
    system = PrimarySystem(AGENT_IDS)  # fresh cold-start store, n=1 example -- decision, not trust, is being tested
    decision = system.decide(SMOKE_EXAMPLE_ID, claims, cluster_result.clusters)
    print(f"  b4_claim: {decision.b4_claim!r}  decision_type: {decision.decision_type}")

    result = {
        "example_id": SMOKE_EXAMPLE_ID,
        "note": "Structural smoke test only (n=1) -- NOT a metrics-producing run.",
        "live_claims": {a: live_records[a]["claim"] for a in AGENT_IDS},
        "frozen_phase4_claims": {a: frozen_claims[a]["claim"] for a in AGENT_IDS},
        "claim_matches_frozen": claim_matches,
        "all_claims_reproduced_exactly": all(claim_matches.values()),
        "clusters": cluster_result.clusters,
        "decision_type": decision.decision_type, "b4_claim": decision.b4_claim,
        "pipeline_executed_successfully": True,
        "n_new_model_calls": 3, "n_new_nli_calls": len(cluster_result.pairwise),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(f"\nResult: {OUT_PATH}")
    print(f"All 3 live claims reproduced their frozen Phase 4 counterparts exactly: {result['all_claims_reproduced_exactly']}")


if __name__ == "__main__":
    main()
