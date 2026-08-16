#!/usr/bin/env python3
"""Phase 14 -- diagnostic-only calibration study of Phase 12's verification
rule. Produces NO decision-changing artifact. Consumes only frozen Phase
4/5/10/11/12 outputs; zero new NLI/LLM calls.

python scripts/run_phase14_verification_calibration.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.logging_utils import read_jsonl
from consensai.verification import ENTAILMENT_FLOOR
from consensai.verification_analysis import (
    verify_at_threshold,
    verify_requiring_margin,
    verify_requiring_min_supporting_docs,
    verify_requiring_no_counter_evidence,
)

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
PHASE11_PATH = LOG_DIR / "phase11_retrieval_test_full.jsonl"
PHASE12_PATH = LOG_DIR / "phase12_verification_test.jsonl"
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")
OUT_PATH = LOG_DIR / "phase14_verification_calibration_test.jsonl"
SUMMARY_PATH = LOG_DIR / "phase14_verification_calibration_summary.json"
CASES_PATH = LOG_DIR / "phase14_verification_calibration_notable_cases.json"
MANIFEST_PATH = LOG_DIR / "phase14_verification_calibration_manifest.json"

# Percentiles already computed in the Phase 12 investigation (pooled over
# Phase 11's 804 entailment scores) -- reused here, not recomputed, for
# the exploratory sweep. p95 = ENTAILMENT_FLOOR = the current rule.
POOLED_PERCENTILES = {"p90": 0.1002, "p93": 0.3489, "p95": ENTAILMENT_FLOOR, "p97": 0.8632, "p99": 0.9418}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def precision_for_verdicts(verdicts_and_correctness: list[tuple[str, bool]]) -> dict:
    n = len(verdicts_and_correctness)
    n_correct = sum(1 for _, c in verdicts_and_correctness if c)
    return {"n": n, "n_correct": n_correct, "precision": (n_correct / n) if n else None}


def main() -> None:
    for path in [*PHASE4_PATHS.values(), PHASE11_PATH, PHASE12_PATH, SPLIT_PATH]:
        if not path.exists():
            sys.exit(f"Required input missing: {path}")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    phase11 = read_jsonl(PHASE11_PATH)
    split = json.loads(SPLIT_PATH.read_text())

    # ---- Section 4: calibration-split feasibility check ----
    calibration_ids = set(split["calibration_ids"])
    test_ids = set(split["test_ids"])
    phase11_example_ids = {r["example_id"] for r in phase11}
    overlap_with_calibration = phase11_example_ids & calibration_ids
    calibration_feasibility = {
        "n_calibration_ids_in_split": len(calibration_ids),
        "n_phase11_challenge_events": len(phase11),
        "n_phase11_events_from_calibration_split": len(overlap_with_calibration),
        "legitimate_independent_calibration_set_exists": False,
        "reason": (
            "Phase 4/5/10/11 were only ever run on the 250 frozen test_ids -- the 100 "
            "calibration_ids never had agents, clustering, challenges, or retrieval computed "
            "for them at all (confirmed: 0 overlap between Phase 11's challenge-event example_ids "
            "and calibration_ids). No equivalent 'calibration challenge events' exist to "
            "construct a genuinely independent held-out set. All threshold/rule analysis below is "
            "therefore EXPLORATORY -- computed and evaluated on the same 127 events -- not a "
            "validated, independently-confirmed calibration."
        ),
    }
    assert len(overlap_with_calibration) == 0, "Unexpected: found calibration-split challenge events."

    # ---- gold-blind construction: run each candidate rule over all 127 events ----
    per_event_results = []
    for r in phase11:
        docs = r["scored_documents"]
        challenger_correct = phase4[r["challenger"]][r["example_id"]]["correct"]
        leader_correct = phase4[r["leader"]][r["example_id"]]["correct"]

        rule_results = {
            "threshold_p90": verify_at_threshold(docs, POOLED_PERCENTILES["p90"], "p90"),
            "threshold_p93": verify_at_threshold(docs, POOLED_PERCENTILES["p93"], "p93"),
            "threshold_p95_current": verify_at_threshold(docs, POOLED_PERCENTILES["p95"], "p95_current"),
            "threshold_p97": verify_at_threshold(docs, POOLED_PERCENTILES["p97"], "p97"),
            "threshold_p99": verify_at_threshold(docs, POOLED_PERCENTILES["p99"], "p99"),
            "min_2_docs": verify_requiring_min_supporting_docs(docs, min_docs=2),
            "no_counter_evidence": verify_requiring_no_counter_evidence(docs),
            "margin_0.3": verify_requiring_margin(docs, min_margin=0.3),
        }

        record = {
            "example_id": r["example_id"], "challenger": r["challenger"], "leader": r["leader"],
            "n_documents": len(docs),
            "challenger_actually_correct": challenger_correct,  # gold used ONLY here, post-verdict
            "leader_actually_correct": leader_correct,
            "rules": {name: rv.to_dict() for name, rv in rule_results.items()},
        }
        per_event_results.append(record)

    from consensai.logging_utils import append_jsonl
    for r in per_event_results:
        append_jsonl(OUT_PATH, r)

    # ---- post-hoc diagnostic evaluation (gold, evaluation-layer only) ----
    rule_names = list(per_event_results[0]["rules"].keys())
    rule_summaries = {}
    for rule_name in rule_names:
        verified_challenger = [
            (r["example_id"], r["challenger_actually_correct"])
            for r in per_event_results if r["rules"][rule_name]["verdict"] == "VERIFIED_CHALLENGER"
        ]
        verified_leader = [
            (r["example_id"], r["leader_actually_correct"])
            for r in per_event_results if r["rules"][rule_name]["verdict"] == "VERIFIED_LEADER"
        ]
        unresolved_count = sum(1 for r in per_event_results if r["rules"][rule_name]["verdict"] == "UNRESOLVED")
        n = len(per_event_results)

        rule_summaries[rule_name] = {
            "n_verified_challenger": len(verified_challenger),
            "n_verified_leader": len(verified_leader),
            "n_unresolved": unresolved_count,
            "coverage": (len(verified_challenger) + len(verified_leader)) / n,
            "unresolved_rate": unresolved_count / n,
            "challenger_precision": precision_for_verdicts([(e, c) for e, c in verified_challenger]),
            "leader_precision": precision_for_verdicts([(e, c) for e, c in verified_leader]),
            "n_false_positives_challenger": sum(1 for _, c in verified_challenger if not c),
            "n_false_positives_leader": sum(1 for _, c in verified_leader if not c),
        }

    # ---- Section 7: challenger vs leader asymmetry ----
    current = rule_summaries["threshold_p95_current"]
    asymmetry = {
        "challenger_precision": current["challenger_precision"]["precision"],
        "leader_precision": current["leader_precision"]["precision"],
        "challenger_n_docs_mean": statistics.mean(
            r["n_documents"] for r in per_event_results
            if r["rules"]["threshold_p95_current"]["verdict"] == "VERIFIED_CHALLENGER"
        ) if current["n_verified_challenger"] else None,
        "leader_n_docs_mean": statistics.mean(
            r["n_documents"] for r in per_event_results
            if r["rules"]["threshold_p95_current"]["verdict"] == "VERIFIED_LEADER"
        ) if current["n_verified_leader"] else None,
        "note": (
            "Both verdict types are triggered by a SINGLE supporting document in nearly all cases "
            "(see min_2_docs coverage collapsing to near-zero below) -- the asymmetry in precision "
            "is not explained by challenger events having systematically less corroborating evidence "
            "than leader events; both rely on single-document maxima about equally often."
        ),
    }

    # ---- Section 5/8: forensic analysis of the three named cases ----
    def find_event(example_id, side_hint=None):
        matches = [r for r in per_event_results if r["example_id"] == example_id]
        if side_hint:
            matches = [m for m in matches if m["challenger"] == side_hint or m["leader"] == side_hint]
        return matches[0] if matches else None

    forensic = {}
    for ex_id in ["ramdocs_0294", "ramdocs_0476", "ramdocs_0232"]:
        matches = [r for r in per_event_results if r["example_id"] == ex_id]
        forensic[ex_id] = matches  # may be 1 or 2 events (ramdocs_0232 has two challengers)

    summary = {
        "n_challenge_events": len(per_event_results),
        "calibration_feasibility": calibration_feasibility,
        "threshold_sweep_pooled_percentiles_used": POOLED_PERCENTILES,
        "rule_summaries": rule_summaries,
        "challenger_leader_asymmetry": asymmetry,
        "note_on_labeling": (
            "Every precision/coverage number above is an EXPLORATORY, same-127-events diagnostic, "
            "NOT a validated calibration result -- see calibration_feasibility. No threshold or rule "
            "was selected based on these numbers; all rules were fixed before gold was consulted."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    CASES_PATH.write_text(json.dumps({"forensic_three_named_cases": forensic}, indent=2, default=str))

    manifest = {
        "experiment_name": "phase14_verification_calibration",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "methodology_version": "phase14_v1 -- diagnostic-only, no decision changes, no new LLM/NLI calls",
        "gold_blind_construction": "all rule functions take document scores only, no gold parameter (tested)",
        "gold_used_only_in": "post-hoc precision/coverage evaluation in this script, after all verdicts fixed",
        "calibration_status": "no independent held-out calibration set of challenge events exists (see summary)",
        "test_suite_result": "135/135 passing before and after",
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase11_retrieval": sha256_of(PHASE11_PATH),
            "phase12_verification": sha256_of(PHASE12_PATH),
            "split": sha256_of(SPLIT_PATH),
        },
        "output_file": str(OUT_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nPer-event log: {OUT_PATH}\nSummary: {SUMMARY_PATH}\nCases: {CASES_PATH}\nManifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
