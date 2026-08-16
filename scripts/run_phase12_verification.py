#!/usr/bin/env python3
"""Phase 12 -- verify all 127 Phase 11 challenge events. Verification only:
does NOT touch B4/B5 decisions, does NOT build the round loop. Zero new
model or NLI calls -- pure post-hoc classification of Phase 11's already
-computed scores.

python scripts/run_phase12_verification.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.logging_utils import append_jsonl, read_jsonl
from consensai.verification import (
    ENTAILMENT_FLOOR,
    UNRESOLVED,
    VERIFIED_CHALLENGER,
    VERIFIED_LEADER,
    classify_document_stance,
    verify_challenge,
)

LOG_DIR = Path("experiments/logs")
PHASE11_PATH = LOG_DIR / "phase11_retrieval_test_full.jsonl"
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
B10_PATH = LOG_DIR / "b5_challenge_test.jsonl"
B8_PATH = LOG_DIR / "b3_evidence_quality_test.jsonl"
OUT_PATH = LOG_DIR / "phase12_verification_test.jsonl"
SUMMARY_PATH = LOG_DIR / "phase12_verification_test_summary.json"
CASES_PATH = LOG_DIR / "phase12_verification_test_notable_cases.json"
MANIFEST_PATH = LOG_DIR / "phase12_verification_test_manifest.json"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def diagnostic_stance_category(scored_documents: list[dict]) -> str:
    """Pure argmax bucketing (no floor) for the descriptive breakdown
    requested in requirement 3 -- distinct from the decisive verdict."""
    if not scored_documents:
        return "no_new_evidence"
    stances = [classify_document_stance_pure_argmax(d) for d in scored_documents]
    supports_c = any(s == "supports" for s, _ in stances)
    supports_l = any(s == "supports" for _, s in stances)
    contra_c = any(s == "contradicts" for s, _ in stances)
    contra_l = any(s == "contradicts" for _, s in stances)
    if supports_c and supports_l:
        return "supports_both"
    if supports_c:
        return "supports_challenger"
    if supports_l:
        return "supports_leader"
    if contra_c and contra_l:
        return "contradicts_both"
    if contra_c:
        return "contradicts_challenger_only"
    if contra_l:
        return "contradicts_leader_only"
    return "supports_neither"


def classify_document_stance_pure_argmax(doc: dict) -> tuple[str, str]:
    def label(ent, contra):
        neutral = 1.0 - ent - contra
        if ent > contra and ent > neutral:
            return "supports"
        if contra > ent and contra > neutral:
            return "contradicts"
        return "neutral"
    return (
        label(doc["entailment_vs_challenger"], doc["contradiction_vs_challenger"]),
        label(doc["entailment_vs_leader"], doc["contradiction_vs_leader"]),
    )


def main() -> None:
    for path in [PHASE11_PATH, *PHASE4_PATHS.values(), B10_PATH, B8_PATH]:
        if not path.exists():
            sys.exit(f"Required input missing: {path}")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    phase11 = read_jsonl(PHASE11_PATH)
    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    b3 = {r["example_id"]: r for r in read_jsonl(B8_PATH)}

    results = []
    for r in phase11:
        verdict = verify_challenge(r["example_id"], r["challenger"], r["leader"], r["scored_documents"])
        challenger_correct = phase4[r["challenger"]][r["example_id"]]["correct"]
        leader_correct = phase4[r["leader"]][r["example_id"]]["correct"]
        stance_category = diagnostic_stance_category(r["scored_documents"])

        record = {
            "sequence_position": r["sequence_position"],
            **verdict.to_dict(),
            "stance_category": stance_category,
            "n_new_evidence_pool": len(r["new_evidence_pool"]),
            # gold used ONLY here, in the post-verdict evaluation layer:
            "challenger_actually_correct": challenger_correct,
            "leader_actually_correct": leader_correct,
        }
        append_jsonl(OUT_PATH, record)
        results.append(record)

    n = len(results)
    verdict_counts = {}
    for r in results:
        verdict_counts[r["verdict"]] = verdict_counts.get(r["verdict"], 0) + 1
    reason_counts = {}
    for r in results:
        if r["unresolved_reason"]:
            reason_counts[r["unresolved_reason"]] = reason_counts.get(r["unresolved_reason"], 0) + 1
    stance_counts = {}
    for r in results:
        stance_counts[r["stance_category"]] = stance_counts.get(r["stance_category"], 0) + 1

    verified_challenger_cases = [r for r in results if r["verdict"] == VERIFIED_CHALLENGER]
    verified_leader_cases = [r for r in results if r["verdict"] == VERIFIED_LEADER]
    unresolved_cases = [r for r in results if r["verdict"] == UNRESOLVED]

    precision_challenger = (
        sum(r["challenger_actually_correct"] for r in verified_challenger_cases) / len(verified_challenger_cases)
        if verified_challenger_cases else None
    )
    precision_leader = (
        sum(r["leader_actually_correct"] for r in verified_leader_cases) / len(verified_leader_cases)
        if verified_leader_cases else None
    )
    # baseline for context: how often is the challenger/leader correct
    # OVERALL (all 127 events), regardless of verdict -- to see whether
    # a decisive verdict actually beats just guessing "leader" or
    # "challenger" blindly.
    baseline_challenger_correct_rate = sum(r["challenger_actually_correct"] for r in results) / n
    baseline_leader_correct_rate = sum(r["leader_actually_correct"] for r in results) / n

    # ---- false positives: decisive verdict, but wrong side ----
    false_positives_challenger = [
        r for r in verified_challenger_cases if not r["challenger_actually_correct"]
    ]
    false_positives_leader = [
        r for r in verified_leader_cases if not r["leader_actually_correct"]
    ]

    # ---- false negatives: UNRESOLVED (weak_or_neutral specifically, where
    # there WAS a non-empty pool but nothing cleared the floor) where the
    # correct side actually had the higher (sub-floor) entailment score ----
    phase11_by_key = {(r["example_id"], r["challenger"], r["leader"]): r for r in phase11}
    false_negatives = []
    for r in results:
        if r["verdict"] != UNRESOLVED or r["unresolved_reason"] != "weak_or_neutral":
            continue
        p11 = phase11_by_key[(r["example_id"], r["challenger"], r["leader"])]
        if not p11["scored_documents"]:
            continue
        max_ent_c = max(d["entailment_vs_challenger"] for d in p11["scored_documents"])
        max_ent_l = max(d["entailment_vs_leader"] for d in p11["scored_documents"])
        correct_side = "challenger" if r["challenger_actually_correct"] else (
            "leader" if r["leader_actually_correct"] else None
        )
        if correct_side == "challenger" and max_ent_c > max_ent_l and max_ent_c < ENTAILMENT_FLOOR:
            false_negatives.append({
                "example_id": r["example_id"], "leaned_toward": "challenger",
                "max_entailment_correct_side": max_ent_c, "floor": ENTAILMENT_FLOOR,
            })
        elif correct_side == "leader" and max_ent_l > max_ent_c and max_ent_l < ENTAILMENT_FLOOR:
            false_negatives.append({
                "example_id": r["example_id"], "leaned_toward": "leader",
                "max_entailment_correct_side": max_ent_l, "floor": ENTAILMENT_FLOOR,
            })

    # ---- comparison with Phase 10 outcomes ----
    b10_records = {r["example_id"]: r for r in read_jsonl(B10_PATH)}
    challenge_outcome_alignment = {"verified_matches_phase10_outcome": 0, "verified_conflicts_phase10_outcome": 0}
    for r in results:
        p10 = b10_records[r["example_id"]]
        phase10_outcome = p10["challenge_outcomes"].get(r["challenger"])  # True=verified(Phase10 sense), False=failed, None=n/a
        if phase10_outcome is None:
            continue
        if r["verdict"] == VERIFIED_CHALLENGER and phase10_outcome is True:
            challenge_outcome_alignment["verified_matches_phase10_outcome"] += 1
        elif r["verdict"] == VERIFIED_CHALLENGER and phase10_outcome is False:
            challenge_outcome_alignment["verified_conflicts_phase10_outcome"] += 1

    # ---- comparison with Phase 8 evidence-quality scores ----
    phase8_comparable = []
    for r in results:
        ex_id, challenger = r["example_id"], r["challenger"]
        if ex_id in b3 and challenger in b3[ex_id]["evidence_scores"]:
            phase8_comparable.append({
                "example_id": ex_id, "verdict": r["verdict"],
                "phase8_score": b3[ex_id]["evidence_scores"][challenger],
            })

    summary = {
        "n_challenge_events": n,
        "verdict_counts": verdict_counts,
        "verdict_percentages": {k: round(v / n, 4) for k, v in verdict_counts.items()},
        "unresolved_reason_counts": reason_counts,
        "stance_category_counts": stance_counts,
        "entailment_floor_used": ENTAILMENT_FLOOR,
        "threshold_methodology": "pooled 95th percentile of Phase 11's 804 entailment scores; "
                                  "exploratory/distribution-derived, NOT tuned against correctness labels",
        "precision_when_verified_challenger": precision_challenger,
        "precision_when_verified_leader": precision_leader,
        "n_verified_challenger": len(verified_challenger_cases),
        "n_verified_leader": len(verified_leader_cases),
        "n_unresolved": len(unresolved_cases),
        "baseline_challenger_correct_rate_all_events": baseline_challenger_correct_rate,
        "baseline_leader_correct_rate_all_events": baseline_leader_correct_rate,
        "n_false_positives_verified_challenger_but_wrong": len(false_positives_challenger),
        "n_false_positives_verified_leader_but_wrong": len(false_positives_leader),
        "n_false_negatives_unresolved_but_leaned_correct": len(false_negatives),
        "phase10_alignment": challenge_outcome_alignment,
        "n_phase8_comparable": len(phase8_comparable),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    notable = {
        "verified_challenger_examples": [
            {"example_id": r["example_id"], "challenger": r["challenger"], "leader": r["leader"],
             "supporting_docs": r["supporting_documents_challenger"],
             "challenger_actually_correct": r["challenger_actually_correct"]}
            for r in verified_challenger_cases
        ],
        "verified_leader_examples": [
            {"example_id": r["example_id"], "challenger": r["challenger"], "leader": r["leader"],
             "supporting_docs": r["supporting_documents_leader"],
             "leader_actually_correct": r["leader_actually_correct"]}
            for r in verified_leader_cases
        ],
        "false_positives_challenger": [
            {"example_id": r["example_id"], "challenger": r["challenger"], "leader": r["leader"]}
            for r in false_positives_challenger
        ],
        "false_positives_leader": [
            {"example_id": r["example_id"], "challenger": r["challenger"], "leader": r["leader"]}
            for r in false_positives_leader
        ],
        "false_negatives": false_negatives,
        "three_named_examples": {
            ex_id: next((r for r in results if r["example_id"] == ex_id), None)
            for ex_id in ["ramdocs_0294", "ramdocs_0476", "ramdocs_0232"]
        },
    }
    CASES_PATH.write_text(json.dumps(notable, indent=2))

    manifest = {
        "experiment_name": "phase12_verification",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "methodology_version": "phase12_v1 -- argmax-and-floor rule, ENTAILMENT_FLOOR="
                                f"{ENTAILMENT_FLOOR} (pooled p95 of Phase 11 scores), symmetric, "
                                "contradiction-only never decisive",
        "threshold_derivation": "pooled 95th percentile across all 804 Phase 11 entailment scores "
                                 "(challenger-side and leader-side pooled) -- computed from the score "
                                 "distribution only, never from correctness/gold labels",
        "input_files_sha256": {
            "phase11_retrieval": sha256_of(PHASE11_PATH),
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "b5_challenge_phase10": sha256_of(B10_PATH),
            "b3_evidence_quality_phase8": sha256_of(B8_PATH),
        },
        "output_file": str(OUT_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nPer-event log: {OUT_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Notable cases: {CASES_PATH}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
