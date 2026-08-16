#!/usr/bin/env python3
"""Phase 16 -- B4 final deep-error-analysis on the frozen 250-example
sequence. Reads ONLY existing frozen logs (B1, B4, Phase 4); makes ZERO
new model or NLI calls; calls no decision function -- purely descriptive.
B1/B4 artifacts are verified byte-identical before and after.

python scripts/run_phase16_b4_final_evaluation.py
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

from consensai.analysis.b4_final_analysis import (
    AGENT_IDS,
    STRONGEST_AGENT,
    agent_correctness_distribution,
    build_full_diagnostic,
    decision_margin_analysis,
    gain_loss_decomposition,
    minority_truth_analysis,
    qwen_analysis,
    trust_trajectory_analysis,
)
from consensai.analysis.complementary_errors import build_complementary_error_report
from consensai.logging_utils import append_jsonl, read_jsonl

LOG_DIR = Path("experiments/logs")
B1_PATH = LOG_DIR / "b1_majority_vote_test.jsonl"
B4_PATH = LOG_DIR / "b4_persistent_trust_test.jsonl"
PHASE4_PATHS = {a: LOG_DIR / f"phase4_independent_test_{a}.jsonl" for a in AGENT_IDS}
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")

OUT_PATH = LOG_DIR / "phase16_b4_final_analysis.jsonl"
SUMMARY_PATH = LOG_DIR / "phase16_b4_final_analysis_summary.json"
CASES_PATH = LOG_DIR / "phase16_b4_final_analysis_notable_cases.json"
MANIFEST_PATH = LOG_DIR / "phase16_b4_final_analysis_manifest.json"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main() -> None:
    required = [B1_PATH, B4_PATH, *PHASE4_PATHS.values(), SPLIT_PATH]
    for path in required:
        if not path.exists():
            sys.exit(f"Required frozen input missing: {path}")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    hashes_before = {p.name: sha256_of(p) for p in [B1_PATH, B4_PATH, *PHASE4_PATHS.values()]}

    split = json.loads(SPLIT_PATH.read_text())
    test_ids_frozen = set(split["test_ids"])

    b1_by_id = {r["example_id"]: r for r in read_jsonl(B1_PATH)}
    b4_by_id = {r["example_id"]: r for r in read_jsonl(B4_PATH)}
    phase4_by_agent = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}

    example_ids = sorted(b4_by_id.keys())
    assert set(example_ids) == test_ids_frozen, "B4 log does not cover the frozen test split exactly."
    assert set(b1_by_id.keys()) == test_ids_frozen, "B1 log does not cover the frozen test split exactly."

    records = build_full_diagnostic(example_ids, b1_by_id, b4_by_id, phase4_by_agent)
    for r in records:
        append_jsonl(OUT_PATH, r)

    gain_loss = gain_loss_decomposition(records)
    complementarity = build_complementary_error_report(
        {a: [phase4_by_agent[a][ex_id] for ex_id in example_ids] for a in AGENT_IDS}
    )
    correctness_dist = agent_correctness_distribution(records)
    trust_traj = trust_trajectory_analysis(records)
    margin_analysis = decision_margin_analysis(records)
    qwen = qwen_analysis(records, STRONGEST_AGENT)
    minority = minority_truth_analysis(records)

    n = len(records)
    n_ties = sum(1 for r in records if r["is_tie_no_decision"])
    n_differed = sum(1 for r in records if r["b4_differed_from_b1"])

    summary = {
        "methodology_version": "phase16_v1",
        "n": n,
        "b1_accuracy": gain_loss["b1_accuracy"], "b4_accuracy": gain_loss["b4_accuracy"],
        "b4_minus_b1": gain_loss["b4_accuracy"] - gain_loss["b1_accuracy"],
        "n_ties_no_decision": n_ties, "no_decision_rate": n_ties / n,
        "n_b4_differed_from_b1": n_differed, "fraction_b4_differed_from_b1": n_differed / n,
        "gain_loss_decomposition": gain_loss,
        "agent_correctness_distribution": correctness_dist,
        "complementarity": complementarity,
        "trust_trajectory_final_state": {
            a: {k: v for k, v in trust_traj[a].items()
                if k not in ("trust_trajectory", "cumulative_accuracy_trajectory")}
            for a in AGENT_IDS
        },
        "trust_final_order_matches_empirical_order": trust_traj["_orderings_match"],
        "trust_lock_max_gap": trust_traj["_trust_lock_max_gap"],
        "decision_margin_analysis": margin_analysis,
        "qwen_analysis": qwen,
        "minority_truth_analysis": {k: v for k, v in minority.items() if k != "example_ids"},
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    notable = {
        "rescue_examples": gain_loss["rescue_examples"],
        "regression_examples": gain_loss["regression_examples"],
        "minority_truth_example_ids": minority["example_ids"],
        "qwen_overridden_examples": [r["example_id"] for r in records if r["qwen_overridden"]],
        "qwen_rescued_examples": [r["example_id"] for r in records if r["qwen_rescued"]],
        "trust_trajectories": {a: trust_traj[a]["trust_trajectory"] for a in AGENT_IDS},
        "cumulative_accuracy_trajectories": {a: trust_traj[a]["cumulative_accuracy_trajectory"] for a in AGENT_IDS},
        "trust_lock_diagnostic_by_agent": trust_traj["_trust_lock_diagnostic"],
    }
    CASES_PATH.write_text(json.dumps(notable, indent=2))

    hashes_after = {p.name: sha256_of(p) for p in [B1_PATH, B4_PATH, *PHASE4_PATHS.values()]}
    if hashes_before != hashes_after:
        sys.exit("FATAL: a frozen input artifact changed during this run. Aborting without writing manifest.")

    manifest = {
        "experiment_name": "phase16_b4_final_analysis",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "n_new_model_calls": 0, "n_new_nli_calls": 0,
        "descriptive_only": "no decision function is called anywhere in this script",
        "input_files_sha256_before": hashes_before, "input_files_sha256_after": hashes_after,
        "frozen_artifacts_unchanged": hashes_before == hashes_after,
        "split_file_sha256": sha256_of(SPLIT_PATH),
        "output_file": str(OUT_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps({k: v for k, v in summary.items() if k not in ("complementarity",)}, indent=2, default=str)[:3000])
    print(f"\nPer-example log: {OUT_PATH}\nSummary: {SUMMARY_PATH}\nCases: {CASES_PATH}\nManifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
