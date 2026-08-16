#!/usr/bin/env python3
"""Phase 5: consume the existing Phase 4 test-split logs (750 records, 3
agents x 250 examples) and compute claim clusters per example. Does NOT
call any LLM and does NOT regenerate Phase 4 data -- reads the frozen logs
only.

python scripts/run_claim_clustering.py --limit 20   # smoke test first
python scripts/run_claim_clustering.py              # full 250 examples
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.clustering import cluster_claims
from consensai.logging_utils import append_jsonl, read_jsonl
from consensai.nli import NLIClassifier

AGENT_IDS = ["agent_a", "agent_b", "agent_c"]
LOG_DIR = Path("experiments/logs")


def load_phase4_test_claims() -> dict[str, dict[str, str]]:
    """example_id -> {agent_id: claim}, from the frozen Phase 4 test logs."""
    per_agent = {}
    for agent_id in AGENT_IDS:
        path = LOG_DIR / f"phase4_independent_test_{agent_id}.jsonl"
        if not path.exists():
            sys.exit(f"{path} not found — Phase 4 must be complete before Phase 5 runs.")
        per_agent[agent_id] = {r["example_id"]: r["claim"] for r in read_jsonl(path)}

    example_ids = set(per_agent["agent_a"].keys())
    for agent_id in AGENT_IDS[1:]:
        if set(per_agent[agent_id].keys()) != example_ids:
            sys.exit(f"{agent_id} covers a different example set than agent_a — Phase 4 logs are inconsistent.")

    return {
        ex_id: {agent_id: per_agent[agent_id][ex_id] for agent_id in AGENT_IDS}
        for ex_id in sorted(example_ids)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test on the first N examples.")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    claims_by_example = load_phase4_test_claims()
    example_ids = list(claims_by_example.keys())
    if args.limit:
        example_ids = example_ids[: args.limit]

    tag = f"n{args.limit}" if args.limit else "full"
    out_path = Path(args.out) if args.out else LOG_DIR / f"phase5_clustering_test_{tag}.jsonl"
    if out_path.exists():
        sys.exit(f"{out_path} already exists — remove it or pass --out to avoid clobbering a prior run.")

    print(f"Loading NLI model...")
    t0 = time.time()
    nli = NLIClassifier()
    print(f"  loaded in {time.time() - t0:.1f}s (snapshot: {nli.resolved_snapshot()})")

    print(f"Clustering {len(example_ids)} examples...")
    t0 = time.time()
    relation_counts = Counter()
    method_counts = Counter()
    n_conflict = 0
    n_contradiction = 0
    n_partial = 0

    for i, ex_id in enumerate(example_ids, 1):
        result = cluster_claims(ex_id, claims_by_example[ex_id], nli)
        append_jsonl(out_path, result.to_dict())
        for p in result.pairwise:
            relation_counts[p.relation] += 1
            method_counts[p.method] += 1
        n_conflict += result.has_conflict
        n_contradiction += result.has_contradiction
        n_partial += result.has_partial_entailment
        if i % 50 == 0 or i == len(example_ids):
            print(f"  [{i}/{len(example_ids)}]")

    dt = time.time() - t0
    n = len(example_ids)
    summary = {
        "n_examples": n,
        "seconds": round(dt, 2),
        "n_examples_with_conflict": n_conflict,
        "fraction_with_conflict": n_conflict / n,
        "n_examples_with_contradiction": n_contradiction,
        "n_examples_with_partial_entailment": n_partial,
        "pairwise_relation_counts": dict(relation_counts),
        "pairwise_method_counts": dict(method_counts),
        "nli_model": nli.model_name,
        "nli_snapshot": nli.resolved_snapshot(),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nLog: {out_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
