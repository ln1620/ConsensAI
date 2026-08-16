#!/usr/bin/env python3
"""Phase 15 -- real-data diagnostic (NOT optimization). Applies each
adaptive-trust candidate to the frozen 250-example sequential simulation
using ONLY base per-example correctness updates (no challenge bonuses, no
verification, no retrieval -- see Phase 15 report Section 12), reusing
compute_b4_decision UNCHANGED. B4's own frozen artifact
(experiments/logs/b4_persistent_trust_test.jsonl) is read as the exact
control and never regenerated or modified.

Zero new model or NLI calls. Gold-blind: compute_b4_decision and every
*TrustStore.update() call never receive gold_answers/wrong_answers/type --
gold is consulted only via evaluate_single_answer, strictly after each
decision, exactly like Phase 9.

python scripts/run_phase15_trust_robustness.py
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

from consensai.adaptive_trust import DecayedTrustStore, WindowedTrustStore
from consensai.baselines.persistent_trust import compute_b4_decision
from consensai.evaluation import evaluate_single_answer
from consensai.logging_utils import append_jsonl, read_jsonl

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")
B4_CONTROL_PATH = LOG_DIR / "b4_persistent_trust_test.jsonl"  # frozen, read-only

OUT_PATH = LOG_DIR / "phase15_trust_robustness_test.jsonl"
SUMMARY_PATH = LOG_DIR / "phase15_trust_robustness_summary.json"
CASES_PATH = LOG_DIR / "phase15_trust_robustness_notable_cases.json"
MANIFEST_PATH = LOG_DIR / "phase15_trust_robustness_manifest.json"

AGENT_IDS = list(PHASE4_PATHS.keys())
STRONGEST_AGENT = "agent_b"

HORIZONS = [10, 25, 50, 100]
DECAYS = {h: round(1 - 1 / h, 4) for h in HORIZONS}
WINDOWS = {h: h for h in HORIZONS}
CANDIDATES = (
    [(f"decayed_h{h}", "decay", DECAYS[h], lambda ids, d=DECAYS[h]: DecayedTrustStore(ids, decay=d)) for h in HORIZONS]
    + [(f"windowed_h{h}", "window", WINDOWS[h], lambda ids, w=WINDOWS[h]: WindowedTrustStore(ids, window=w)) for h in HORIZONS]
)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def margin_of(b4_record: dict) -> float | None:
    """Winner weight minus best runner-up weight, from B4's OWN frozen
    cluster_weights -- used only for the post-hoc decision-margin analysis
    (Section 8), never fed back into any decision function."""
    weights = b4_record["cluster_weights"]
    winning = b4_record["winning_cluster"]
    if not winning or len(weights) < 2:
        return None
    winner_key = ",".join(sorted(winning))
    winner_w = weights[winner_key]
    runner_up = max((w for k, w in weights.items() if k != winner_key), default=None)
    return None if runner_up is None else winner_w - runner_up


def run_one_candidate(name: str, make_store, phase4: dict, phase5: dict, example_ids: list[str],
                       b4_by_id: dict) -> tuple[list[dict], dict]:
    store = make_store(AGENT_IDS)
    records = []
    for position, ex_id in enumerate(example_ids):
        trust_before = store.snapshot()
        claims = {a: phase4[a][ex_id]["claim"] for a in AGENT_IDS}
        clusters = phase5[ex_id]["clusters"]

        decision = compute_b4_decision(ex_id, claims, trust_before, clusters)

        gold_answers = phase4["agent_a"][ex_id]["gold_answers"]
        wrong_answers = phase4["agent_a"][ex_id]["wrong_answers"]
        scored = evaluate_single_answer(decision.b4_claim, gold_answers, wrong_answers)

        per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in AGENT_IDS}
        for a in AGENT_IDS:
            store.update(a, per_agent_correct[a], sequence_id=ex_id, update_type="base")
        trust_after = store.snapshot()

        b4 = b4_by_id[ex_id]
        record = {
            "candidate": name, "sequence_position": position, "example_id": ex_id,
            "trust_before": trust_before, **decision.to_dict(),
            "gold_answers": gold_answers, "wrong_answers": wrong_answers, **scored,
            "per_agent_correct": per_agent_correct, "trust_after": trust_after,
            "b4_winning_cluster": b4["winning_cluster"], "b4_correct": b4["correct"],
            "b4_representative_agent": b4["representative_agent"], "b4_claim": b4["b4_claim"],
            "b4_margin": margin_of(b4),
            "decision_changed_vs_b4": decision.winning_cluster != b4["winning_cluster"],
        }
        append_jsonl(OUT_PATH, record)
        records.append(record)

    n = len(records)
    coverages = [r["gold_coverage"] for r in records if r["gold_coverage"] is not None]
    n_no_decision = sum(1 for r in records if r["decision_type"] in ("tie_no_decision", "all_abstained"))

    changed = [r for r in records if r["decision_changed_vs_b4"]]
    confusion = {
        "b4_correct_candidate_correct": sum(1 for r in records if r["b4_correct"] and r["correct"]),
        "b4_correct_candidate_wrong": sum(1 for r in records if r["b4_correct"] and not r["correct"]),
        "b4_wrong_candidate_correct": sum(1 for r in records if not r["b4_correct"] and r["correct"]),
        "b4_wrong_candidate_wrong": sum(1 for r in records if not r["b4_correct"] and not r["correct"]),
    }
    qwen_correct_overridden = [
        r["example_id"] for r in records
        if r["per_agent_correct"][STRONGEST_AGENT] and not r["correct"]
        and STRONGEST_AGENT not in (r["winning_cluster"] or [])
    ]
    qwen_wrong_rescued = [r["example_id"] for r in records if not r["per_agent_correct"][STRONGEST_AGENT] and r["correct"]]

    minority_decisions = [
        r for r in records
        if r["decision_type"] == "weighted_decision"
        and len(r["winning_cluster"] or []) < len(r["active_agents"]) - len(r["winning_cluster"] or [])
    ]
    minority_accuracy = (
        sum(r["correct"] for r in minority_decisions) / len(minority_decisions) if minority_decisions else None
    )

    changed_with_margin = [r for r in changed if r["b4_margin"] is not None]
    close_margin_changed = sum(1 for r in changed_with_margin if abs(r["b4_margin"]) < 0.1)

    summary = {
        "n": n, "accuracy": sum(r["correct"] for r in records) / n,
        "mean_gold_coverage": sum(coverages) / len(coverages) if coverages else None,
        "n_no_decision": n_no_decision, "no_decision_rate": n_no_decision / n,
        "final_trust": store.snapshot(),
        "n_decisions_changed_vs_b4": len(changed), "decision_sequence_equality_pct": 1 - len(changed) / n,
        "confusion_vs_b4": confusion,
        "n_qwen_correct_overridden": len(qwen_correct_overridden), "n_qwen_wrong_rescued": len(qwen_wrong_rescued),
        "n_minority_decisions": len(minority_decisions), "minority_decision_accuracy": minority_accuracy,
        "n_changed_with_known_margin": len(changed_with_margin),
        "n_changed_in_close_margin_lt_0.1": close_margin_changed,
        "fraction_of_changes_in_close_margin": (
            close_margin_changed / len(changed_with_margin) if changed_with_margin else None
        ),
        "changed_examples": [
            {"example_id": r["example_id"], "sequence_position": r["sequence_position"],
             "b4_margin": r["b4_margin"], "b4_correct": r["b4_correct"], "candidate_correct": r["correct"],
             "b4_winning_cluster": r["b4_winning_cluster"], "candidate_winning_cluster": r["winning_cluster"]}
            for r in changed
        ],
    }
    return records, summary


def main() -> None:
    for path in [*PHASE4_PATHS.values(), PHASE5_PATH, SPLIT_PATH, B4_CONTROL_PATH]:
        if not path.exists():
            sys.exit(f"Required input missing: {path}")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    b4_before_hash = sha256_of(B4_CONTROL_PATH)  # verified unchanged again after the run

    split = json.loads(SPLIT_PATH.read_text())
    test_ids_frozen = set(split["test_ids"])

    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    b4_records = read_jsonl(B4_CONTROL_PATH)
    b4_by_id = {r["example_id"]: r for r in b4_records}

    example_ids = sorted(phase5.keys())
    assert set(example_ids) == test_ids_frozen, "Sequence does not match the frozen test split exactly."
    assert set(b4_by_id.keys()) == test_ids_frozen, "B4 control does not cover the frozen test split exactly."

    all_summaries = {}
    for name, param_name, param_value, make in CANDIDATES:
        _, summary = run_one_candidate(name, make, phase4, phase5, example_ids, b4_by_id)
        summary["hyperparameter"] = {param_name: param_value}
        all_summaries[name] = summary
        print(f"{name:16s} acc={summary['accuracy']:.3f}  coverage={summary['mean_gold_coverage']:.3f}  "
              f"no_decision={summary['no_decision_rate']:.3f}  changed_vs_b4={summary['n_decisions_changed_vs_b4']}  "
              f"(equality={summary['decision_sequence_equality_pct']:.3f})")

    assert sha256_of(B4_CONTROL_PATH) == b4_before_hash, "B4 control artifact was modified during this run -- aborting."

    b4_control_summary = {
        "accuracy": sum(r["correct"] for r in b4_records) / len(b4_records),
        "n": len(b4_records),
    }

    overall = {
        "methodology_version": "phase15_v1",
        "note": (
            "This is a diagnostic-only comparison against B4's frozen artifact, NOT a "
            "hyperparameter-selection run -- decay/window values are the same illustrative "
            "horizon points used in the synthetic benchmark (see analyze_trust_regime_change.py)."
        ),
        "b4_control_summary": b4_control_summary,
        "candidates": all_summaries,
    }
    SUMMARY_PATH.write_text(json.dumps(overall, indent=2))

    notable = {
        name: {
            "changed_examples": s["changed_examples"],
            "n_qwen_correct_overridden": s["n_qwen_correct_overridden"],
            "n_qwen_wrong_rescued": s["n_qwen_wrong_rescued"],
        }
        for name, s in all_summaries.items()
    }
    CASES_PATH.write_text(json.dumps(notable, indent=2))

    manifest = {
        "experiment_name": "phase15_trust_robustness",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "candidates": [name for name, *_ in CANDIDATES],
        "decays_by_horizon": DECAYS, "windows_by_horizon": WINDOWS,
        "gold_blind_construction": "compute_b4_decision and *TrustStore.update() take no gold-derived parameter (tested)",
        "gold_used_only_in": "evaluate_single_answer, strictly after each decision, identical to Phase 9",
        "b4_control_file": str(B4_CONTROL_PATH), "b4_control_sha256_before": b4_before_hash,
        "b4_control_sha256_after": sha256_of(B4_CONTROL_PATH),
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase5_clustering": sha256_of(PHASE5_PATH), "split": sha256_of(SPLIT_PATH),
        },
        "n_new_model_calls": 0, "n_new_nli_calls": 0,
        "output_file": str(OUT_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(overall["b4_control_summary"], indent=2))
    print(f"\nPer-example log: {OUT_PATH}\nSummary: {SUMMARY_PATH}\nCases: {CASES_PATH}\nManifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
