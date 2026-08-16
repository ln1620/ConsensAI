#!/usr/bin/env python3
"""Phase 11 -- targeted retrieval for the 127 challenge events Phase 10
already identified. Retrieval/scoring only: does NOT touch B4/B5 decision
logic, does NOT create a new baseline, does NOT feed back into any
decision. Zero new LLM calls; NLI calls reuse the already-installed
Phase 5/8 classifier.

python scripts/run_phase11_retrieval.py [--limit N]   # smoke test
python scripts/run_phase11_retrieval.py               # full 127 events
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.data import load_ramdocs
from consensai.logging_utils import append_jsonl, read_jsonl
from consensai.nli import NLIClassifier
from consensai.retrieval import find_new_evidence

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
B5_PATH = LOG_DIR / "b5_challenge_test.jsonl"
B3_PATH = LOG_DIR / "b3_evidence_quality_test.jsonl"  # for the diagnostic only
RAMDOCS_PATH = Path("data/ramdocs/RAMDocs_test.jsonl")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def extract_challenge_events(b5_records: list[dict]) -> list[dict]:
    """Reads Phase 10's frozen `actions`/`representative_agent` fields --
    no re-derivation of what counts as a challenge, direct reuse."""
    events = []
    for r in b5_records:
        for agent_id, action in r["actions"].items():
            if action == "challenge":
                events.append({
                    "example_id": r["example_id"],
                    "sequence_position": r["sequence_position"],
                    "challenger": agent_id,
                    "leader": r["representative_agent"],
                })
    return events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    for path in [*PHASE4_PATHS.values(), B5_PATH, B3_PATH, RAMDOCS_PATH]:
        if not path.exists():
            sys.exit(f"Required input missing: {path}. Phases 4, 5, 8, 10 must be complete before Phase 11 runs.")

    tag = f"n{args.limit}" if args.limit else "full"
    out_path = Path(args.out) if args.out else LOG_DIR / f"phase11_retrieval_test_{tag}.jsonl"
    if out_path.exists():
        sys.exit(f"{out_path} already exists -- remove it first to re-run.")

    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    b5_records = read_jsonl(B5_PATH)
    b3 = {r["example_id"]: r for r in read_jsonl(B3_PATH)}
    examples = {ex.id: ex for ex in load_ramdocs(RAMDOCS_PATH)}

    events = extract_challenge_events(b5_records)
    print(f"Extracted {len(events)} challenge events from {B5_PATH.name}")
    if args.limit:
        events = events[: args.limit]

    print("Loading NLI model (reusing Phase 5/8's already-installed classifier)...")
    t_load = time.time()
    nli = NLIClassifier()
    print(f"  loaded in {time.time() - t_load:.1f}s (snapshot: {nli.resolved_snapshot()})")

    t0 = time.time()
    n_nli_calls = 0
    results = []
    for i, ev in enumerate(events, 1):
        ex_id, challenger, leader = ev["example_id"], ev["challenger"], ev["leader"]
        doc_texts = [d.text for d in examples[ex_id].documents]
        challenger_claim = phase4[challenger][ex_id]["claim"]
        leader_claim = phase4[leader][ex_id]["claim"]
        cited_by_challenger = phase4[challenger][ex_id]["evidence_cited"]
        cited_by_leader = phase4[leader][ex_id]["evidence_cited"]

        result = find_new_evidence(
            ex_id, challenger, leader, challenger_claim, leader_claim,
            cited_by_challenger, cited_by_leader, doc_texts, nli,
        )
        n_nli_calls += 2 * len(result.new_evidence_pool)  # challenger-side + leader-side per doc

        record = {
            "sequence_position": ev["sequence_position"],
            **result.to_dict(),
            "challenger_claim": challenger_claim,
            "leader_claim": leader_claim,
            "n_documents_total": len(doc_texts),
        }
        append_jsonl(out_path, record)
        results.append(record)
        if i % 25 == 0 or i == len(events):
            print(f"  [{i}/{len(events)}]")

    wall_time_s = time.time() - t0

    # ---- metrics ----
    n = len(results)
    n_nonempty = sum(1 for r in results if r["new_evidence_pool"])
    docs_scored_counts = [len(r["scored_documents"]) for r in results]
    all_entailment_challenger = [d["entailment_vs_challenger"] for r in results for d in r["scored_documents"]]
    all_contradiction_challenger = [d["contradiction_vs_challenger"] for r in results for d in r["scored_documents"]]
    all_entailment_leader = [d["entailment_vs_leader"] for r in results for d in r["scored_documents"]]
    all_contradiction_leader = [d["contradiction_vs_leader"] for r in results for d in r["scored_documents"]]

    favors_challenger = favors_leader = favors_neither = 0
    for r in results:
        if not r["scored_documents"]:
            continue
        best = max(r["scored_documents"], key=lambda d: max(d["entailment_vs_challenger"], d["entailment_vs_leader"]))
        if best["entailment_vs_challenger"] > best["entailment_vs_leader"] and best["entailment_vs_challenger"] > 0.5:
            favors_challenger += 1
        elif best["entailment_vs_leader"] > best["entailment_vs_challenger"] and best["entailment_vs_leader"] > 0.5:
            favors_leader += 1
        else:
            favors_neither += 1

    n_already_cited_filtered = sum(len(r["already_cited_filtered"]) for r in results)

    summary = {
        "n_challenge_events": n,
        "hit_rate": n_nonempty / n if n else None,
        "n_empty_retrieval": n - n_nonempty,
        "mean_docs_scored_per_challenge": statistics.mean(docs_scored_counts) if docs_scored_counts else 0,
        "max_docs_scored_for_a_challenge": max(docs_scored_counts) if docs_scored_counts else 0,
        "mean_entailment_vs_challenger": statistics.mean(all_entailment_challenger) if all_entailment_challenger else None,
        "max_entailment_vs_challenger": max(all_entailment_challenger) if all_entailment_challenger else None,
        "mean_contradiction_vs_challenger": statistics.mean(all_contradiction_challenger) if all_contradiction_challenger else None,
        "max_contradiction_vs_challenger": max(all_contradiction_challenger) if all_contradiction_challenger else None,
        "mean_entailment_vs_leader": statistics.mean(all_entailment_leader) if all_entailment_leader else None,
        "max_entailment_vs_leader": max(all_entailment_leader) if all_entailment_leader else None,
        "mean_contradiction_vs_leader": statistics.mean(all_contradiction_leader) if all_contradiction_leader else None,
        "max_contradiction_vs_leader": max(all_contradiction_leader) if all_contradiction_leader else None,
        "n_strongest_evidence_favors_challenger": favors_challenger,
        "n_strongest_evidence_favors_leader": favors_leader,
        "n_strongest_evidence_favors_neither_or_no_evidence": favors_neither + (n - n_nonempty),
        "n_documents_filtered_already_cited": n_already_cited_filtered,
        "n_new_nli_calls": n_nli_calls,
        "wall_time_s": wall_time_s,
        "n_new_model_calls": 0,
        "n_new_cost_usd": 0.0,
    }

    # ---- diagnostic: would this have changed the Phase 8 evidence-quality
    # signal? Purely descriptive -- no threshold decision, no feedback into
    # any baseline. Compares each challenger's ORIGINAL Phase 8 entailment
    # score (from cited docs only) against the max entailment_vs_challenger
    # among newly-scored uncited docs.
    diagnostic_deltas = []
    for r in results:
        ex_id, challenger = r["example_id"], r["challenger"]
        if ex_id not in b3 or not r["scored_documents"]:
            continue
        original_score = b3[ex_id]["evidence_scores"].get(challenger)
        if original_score is None:
            continue
        new_max = max(d["entailment_vs_challenger"] for d in r["scored_documents"])
        diagnostic_deltas.append({
            "example_id": ex_id, "challenger": challenger,
            "phase8_original_score": original_score, "phase11_new_max_entailment": new_max,
            "delta": new_max - original_score,
        })
    delta_values = [d["delta"] for d in diagnostic_deltas]
    diagnostic_summary = {
        "n_comparable": len(diagnostic_deltas),
        "mean_delta": statistics.mean(delta_values) if delta_values else None,
        "median_delta": statistics.median(delta_values) if delta_values else None,
        "n_delta_positive_gt_0.05": sum(1 for d in delta_values if d > 0.05),
        "n_delta_negligible_within_0.05": sum(1 for d in delta_values if abs(d) <= 0.05),
        "n_delta_negative_lt_neg0.05": sum(1 for d in delta_values if d < -0.05),
        "note": "0.05 buckets are a REPORTING convenience only, not a decision threshold -- "
                "no decision or baseline uses this diagnostic.",
    }

    # ---- representative cases ----
    def best_doc(r):
        return max(r["scored_documents"], key=lambda d: max(d["entailment_vs_challenger"], d["entailment_vs_leader"])) if r["scored_documents"] else None

    strongest_challenger_supported = max(
        (r for r in results if r["scored_documents"]),
        key=lambda r: best_doc(r)["entailment_vs_challenger"], default=None,
    )
    strongest_leader_supported = max(
        (r for r in results if r["scored_documents"]),
        key=lambda r: best_doc(r)["entailment_vs_leader"], default=None,
    )
    strongest_neutral = min(
        (r for r in results if r["scored_documents"]),
        key=lambda r: max(best_doc(r)["entailment_vs_challenger"], best_doc(r)["entailment_vs_leader"]), default=None,
    )
    no_new_evidence_examples = [r["example_id"] for r in results if not r["new_evidence_pool"]][:10]

    notable_cases = {
        "strongest_challenger_supported": strongest_challenger_supported,
        "strongest_leader_supported": strongest_leader_supported,
        "strongest_neutral_or_irrelevant": strongest_neutral,
        "sample_no_new_evidence_example_ids": no_new_evidence_examples,
        "diagnostic_top_positive_deltas": sorted(diagnostic_deltas, key=lambda d: -d["delta"])[:5],
        "diagnostic_top_negative_deltas": sorted(diagnostic_deltas, key=lambda d: d["delta"])[:5],
    }

    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps({**summary, "diagnostic": diagnostic_summary}, indent=2))
    cases_path = out_path.with_name(out_path.stem + "_notable_cases.json")
    cases_path.write_text(json.dumps(notable_cases, indent=2))

    manifest = {
        "experiment_name": "phase11_targeted_retrieval",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "methodology_version": "phase11_v1 -- new_evidence_pool = all_documents - cited(challenger) - "
                                "cited(leader); NLI hypothesis = claim text only, no query construction; "
                                "diagnostic only, no decision feedback",
        "nli_model": nli.model_name,
        "nli_snapshot": nli.resolved_snapshot(),
        "challenge_event_source": str(B5_PATH),
        "n_challenge_events_in_source": len(extract_challenge_events(b5_records)),
        "n_challenge_events_processed": n,
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "b5_challenge": sha256_of(B5_PATH),
            "b3_evidence_quality_for_diagnostic_only": sha256_of(B3_PATH),
            "ramdocs_test": sha256_of(RAMDOCS_PATH),
        },
        "output_file": str(out_path),
    }
    manifest_path = out_path.with_name(out_path.stem + "_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2))
    print(json.dumps({"diagnostic": diagnostic_summary}, indent=2))
    print(f"\nPer-event log: {out_path}")
    print(f"Summary: {summary_path}")
    print(f"Notable cases: {cases_path}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
