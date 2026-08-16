#!/usr/bin/env python3
"""Phase 17 -- the most important quantitative validation: run
consensai.system's reimplemented sequential simulation (the "final
integration module") over the FULL frozen 250-example sequence, using only
already-frozen Phase 4/5 inputs (zero new model/NLI calls), and verify it
reproduces Phase 9's frozen B4 artifact EXACTLY, record for record.

python scripts/run_phase17_b4_reproduction.py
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

from consensai.evaluation import evaluate_single_answer
from consensai.logging_utils import read_jsonl
from consensai.system import AGENT_IDS, run_sequential_simulation

LOG_DIR = Path("experiments/logs")
B4_PATH = LOG_DIR / "b4_persistent_trust_test.jsonl"
B4_SUMMARY_PATH = LOG_DIR / "b4_persistent_trust_test_summary.json"
PHASE4_PATHS = {a: LOG_DIR / f"phase4_independent_test_{a}.jsonl" for a in AGENT_IDS}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")

OUT_SUMMARY_PATH = LOG_DIR / "phase17_b4_reproduction_summary.json"
OUT_MANIFEST_PATH = LOG_DIR / "phase17_b4_reproduction_manifest.json"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main() -> None:
    required = [B4_PATH, B4_SUMMARY_PATH, *PHASE4_PATHS.values(), PHASE5_PATH, SPLIT_PATH]
    for p in required:
        if not p.exists():
            sys.exit(f"Required frozen input missing: {p}")

    hashes_before = {p.name: sha256_of(p) for p in [B4_PATH, *PHASE4_PATHS.values(), PHASE5_PATH]}

    split = json.loads(SPLIT_PATH.read_text())
    test_ids_frozen = set(split["test_ids"])

    frozen_b4 = {r["example_id"]: r for r in read_jsonl(B4_PATH)}
    frozen_b4_summary = json.loads(B4_SUMMARY_PATH.read_text())
    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}

    example_ids = sorted(phase5.keys())
    assert set(example_ids) == test_ids_frozen == set(frozen_b4.keys())

    claims_by_id = {eid: {a: phase4[a][eid]["claim"] for a in AGENT_IDS} for eid in example_ids}
    clusters_by_id = {eid: phase5[eid]["clusters"] for eid in example_ids}
    correct_by_id = {eid: {a: phase4[a][eid]["correct"] for a in AGENT_IDS} for eid in example_ids}

    records, system = run_sequential_simulation(example_ids, claims_by_id, clusters_by_id, correct_by_id)

    # ---- record-for-record exact-equality diff against the frozen artifact ----
    mismatches = []
    for r in records:
        frozen = frozen_b4[r.example_id]
        if (r.decision.winning_cluster != frozen["winning_cluster"]
                or r.decision.b4_claim != frozen["b4_claim"]
                or r.decision.decision_type != frozen["decision_type"]
                or r.trust_before != frozen["trust_before"]
                or r.trust_after != frozen["trust_after"]):
            mismatches.append(r.example_id)

    # ---- recompute accuracy/coverage/no-decision from the reproduction, gold used post-hoc only ----
    gold_answers = {eid: phase4["agent_a"][eid]["gold_answers"] for eid in example_ids}
    wrong_answers = {eid: phase4["agent_a"][eid]["wrong_answers"] for eid in example_ids}
    scored = [
        {"example_id": r.example_id, **evaluate_single_answer(r.decision.b4_claim, gold_answers[r.example_id], wrong_answers[r.example_id])}
        for r in records
    ]
    n = len(records)
    accuracy = sum(s["correct"] for s in scored) / n
    coverages = [s["gold_coverage"] for s in scored if s["gold_coverage"] is not None]
    mean_coverage = sum(coverages) / len(coverages) if coverages else None
    n_no_decision = sum(1 for r in records if r.decision.decision_type in ("tie_no_decision", "all_abstained"))

    hashes_after = {p.name: sha256_of(p) for p in [B4_PATH, *PHASE4_PATHS.values(), PHASE5_PATH]}
    if hashes_before != hashes_after:
        sys.exit("FATAL: a frozen input artifact changed during this run. Aborting without writing summary.")

    summary = {
        "methodology_version": "phase17_v1",
        "n": n,
        "n_record_level_mismatches_vs_frozen_b4": len(mismatches),
        "mismatched_example_ids": mismatches,
        "reproduced_accuracy": accuracy, "reference_accuracy": frozen_b4_summary["b4_accuracy"],
        "accuracy_matches_exactly": accuracy == frozen_b4_summary["b4_accuracy"],
        "reproduced_mean_gold_coverage": mean_coverage,
        "reference_mean_gold_coverage": frozen_b4_summary["mean_gold_coverage"],
        "coverage_matches_exactly": mean_coverage == frozen_b4_summary["mean_gold_coverage"],
        "reproduced_no_decision_rate": n_no_decision / n,
        "reference_no_decision_rate": frozen_b4_summary["no_decision_rate"],
        "no_decision_rate_matches_exactly": (n_no_decision / n) == frozen_b4_summary["no_decision_rate"],
        "reproduction_successful": len(mismatches) == 0,
        "n_new_model_calls": 0, "n_new_nli_calls": 0,
    }
    OUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    manifest = {
        "experiment_name": "phase17_b4_reproduction",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "reimplementation": "consensai.system.run_sequential_simulation, composed from unmodified TrustStore/compute_b4_decision",
        "reference_artifact": str(B4_PATH),
        "input_files_sha256_before": hashes_before, "input_files_sha256_after": hashes_after,
        "frozen_inputs_unchanged": hashes_before == hashes_after,
        "output_summary": str(OUT_SUMMARY_PATH),
    }
    OUT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2))
    if mismatches:
        print(f"\nFAILED: {len(mismatches)} example(s) diverged from the frozen B4 artifact -- DO NOT proceed silently.")
        sys.exit(1)
    print(f"\nPASSED: all {n} examples reproduce the frozen B4 artifact exactly.")
    print(f"Summary: {OUT_SUMMARY_PATH}\nManifest: {OUT_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
