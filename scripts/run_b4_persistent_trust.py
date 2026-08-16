#!/usr/bin/env python3
"""Phase 9 -- B4 persistent-trust-weighted vote, run as a strict sequential
simulation over the frozen 250-example test set (deterministic sorted
order). Zero new model or NLI calls: consumes Phase 4 claims/per-agent
correctness and Phase 5 clusters exactly as already produced.

Leakage discipline, enforced structurally, not just by convention: for each
example, `store.snapshot()` is captured and used for the decision BEFORE
`store.update()` is ever called for that example. The decision function
(`compute_b4_decision`) never receives gold answers or this example's own
outcome -- only the trust snapshot taken before it.

python scripts/run_b4_persistent_trust.py
"""
from __future__ import annotations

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

from consensai.baselines.persistent_trust import AGENT_PRIORITY_ORDER, compute_b4_decision
from consensai.evaluation import evaluate_single_answer
from consensai.logging_utils import append_jsonl, read_jsonl
from consensai.trust_store import TrustStore

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
B1_PATH = LOG_DIR / "b1_majority_vote_test.jsonl"
B2_PATH = LOG_DIR / "b2_confidence_weighted_test.jsonl"
B3_PATH = LOG_DIR / "b3_evidence_quality_test.jsonl"
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")
OUT_PATH = LOG_DIR / "b4_persistent_trust_test.jsonl"
SUMMARY_PATH = LOG_DIR / "b4_persistent_trust_test_summary.json"
MANIFEST_PATH = LOG_DIR / "b4_persistent_trust_test_manifest.json"
CASES_PATH = LOG_DIR / "b4_persistent_trust_test_notable_cases.json"
TRUST_STORE_FINAL_PATH = LOG_DIR / "b4_trust_store_final.json"
TRUST_TRAJECTORY_PATH = LOG_DIR / "b4_trust_trajectory.json"

STRONGEST_AGENT = "agent_b"
AGENT_IDS = list(PHASE4_PATHS.keys())


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main() -> None:
    required = [*PHASE4_PATHS.values(), PHASE5_PATH, B1_PATH, B2_PATH, B3_PATH, SPLIT_PATH]
    for path in required:
        if not path.exists():
            sys.exit(f"Required input missing: {path}. Phases 4-8 must be complete before Phase 9 runs.")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    split = json.loads(SPLIT_PATH.read_text())
    test_ids_frozen = set(split["test_ids"])
    calibration_ids = set(split["calibration_ids"])
    assert test_ids_frozen.isdisjoint(calibration_ids), "Split integrity violated -- refusing to run."

    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    b1 = {r["example_id"]: r for r in read_jsonl(B1_PATH)}
    b2 = {r["example_id"]: r for r in read_jsonl(B2_PATH)}
    b3 = {r["example_id"]: r for r in read_jsonl(B3_PATH)}

    example_ids = sorted(phase5.keys())
    assert set(example_ids) == test_ids_frozen, "Sequence does not match the frozen test split exactly."

    t0 = time.time()
    store = TrustStore(AGENT_IDS)  # cold start: 0.5 for every agent, per the Phase 9 methodological decision
    records = []

    for position, ex_id in enumerate(example_ids):
        trust_before = store.snapshot()  # <-- captured strictly before this example's decision
        claims = {a: phase4[a][ex_id]["claim"] for a in AGENT_IDS}
        clusters = phase5[ex_id]["clusters"]

        decision = compute_b4_decision(ex_id, claims, trust_before, clusters)

        gold_answers = phase4["agent_a"][ex_id]["gold_answers"]
        wrong_answers = phase4["agent_a"][ex_id]["wrong_answers"]
        scored = evaluate_single_answer(decision.b4_claim, gold_answers, wrong_answers)

        per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in AGENT_IDS}

        # Update happens strictly AFTER the decision and its evaluation.
        for a in AGENT_IDS:
            store.update(a, per_agent_correct[a], sequence_id=ex_id)
        trust_after = store.snapshot()

        record = {
            "sequence_position": position,
            "example_id": ex_id,
            "question": phase4["agent_a"][ex_id]["question"],
            "claims": claims,
            "trust_before": trust_before,
            **decision.to_dict(),
            "gold_answers": gold_answers,
            "wrong_answers": wrong_answers,
            **scored,
            "per_agent_correct": per_agent_correct,
            "trust_after": trust_after,
            "trust_changed": {a: trust_before[a] != trust_after[a] for a in AGENT_IDS},
            "n_observations_after": {a: store.observations_snapshot()[a]["n_observations"] for a in AGENT_IDS},
            "b1_claim": b1[ex_id]["b1_claim"], "b1_correct": b1[ex_id]["correct"],
            "b2_claim": b2[ex_id]["b2_claim"], "b2_correct": b2[ex_id]["correct"],
            "b3_claim": b3[ex_id]["b3_claim"], "b3_correct": b3[ex_id]["correct"],
        }
        append_jsonl(OUT_PATH, record)
        records.append(record)

    wall_time_s = time.time() - t0
    store.save(TRUST_STORE_FINAL_PATH)
    TRUST_TRAJECTORY_PATH.write_text(json.dumps(store.to_dict()["history"], indent=2))

    # ---- aggregate summary ----
    n = len(records)
    b4_accuracy = sum(r["correct"] for r in records) / n
    coverages = [r["gold_coverage"] for r in records if r["gold_coverage"] is not None]
    n_tie = sum(1 for r in records if r["decision_type"] == "tie_no_decision")
    n_abstained = sum(1 for r in records if r["decision_type"] == "all_abstained")
    n_no_decision = n_tie + n_abstained
    decision_type_counts: dict[str, int] = {}
    for r in records:
        decision_type_counts[r["decision_type"]] = decision_type_counts.get(r["decision_type"], 0) + 1

    individual_accuracy = {a: sum(phase4[a][eid]["correct"] for eid in example_ids) / n for a in AGENT_IDS}
    b1_accuracy = sum(r["b1_correct"] for r in records) / n
    b2_accuracy = sum(r["b2_correct"] for r in records) / n
    b3_accuracy = sum(r["b3_correct"] for r in records) / n

    def confusion_vs(get_baseline_correct) -> dict:
        cc = sum(1 for r in records if get_baseline_correct(r) and r["correct"])
        cw = sum(1 for r in records if get_baseline_correct(r) and not r["correct"])
        wc = sum(1 for r in records if not get_baseline_correct(r) and r["correct"])
        ww = sum(1 for r in records if not get_baseline_correct(r) and not r["correct"])
        return {"correct_b4_correct": cc, "correct_b4_wrong": cw, "wrong_b4_correct": wc, "wrong_b4_wrong": ww,
                "net_gain": wc - cw, "implied_accuracy_delta": (wc - cw) / n}

    confusion_vs_agent = {a: confusion_vs(lambda r, a=a: r["per_agent_correct"][a]) for a in AGENT_IDS}
    confusion_vs_b1 = confusion_vs(lambda r: r["b1_correct"])
    confusion_vs_b2 = confusion_vs(lambda r: r["b2_correct"])
    confusion_vs_b3 = confusion_vs(lambda r: r["b3_correct"])

    for a in AGENT_IDS:
        assert abs(confusion_vs_agent[a]["implied_accuracy_delta"] - (b4_accuracy - individual_accuracy[a])) < 1e-9
    assert abs(confusion_vs_b1["implied_accuracy_delta"] - (b4_accuracy - b1_accuracy)) < 1e-9
    assert abs(confusion_vs_b2["implied_accuracy_delta"] - (b4_accuracy - b2_accuracy)) < 1e-9
    assert abs(confusion_vs_b3["implied_accuracy_delta"] - (b4_accuracy - b3_accuracy)) < 1e-9

    # ---- trust evolution per agent ----
    trust_trajectories = {a: [] for a in AGENT_IDS}
    for r in records:
        for a in AGENT_IDS:
            trust_trajectories[a].append(r["trust_after"][a])

    trust_evolution = {}
    for a in AGENT_IDS:
        traj = trust_trajectories[a]
        final_state = store.observations_snapshot()[a]
        trust_evolution[a] = {
            "initial_trust": 0.5,
            "final_trust": traj[-1],
            "min_trust": min(traj),
            "max_trust": max(traj),
            "n_updates": len(traj),
            "n_correct": final_state["n_correct"],
            "n_incorrect": final_state["n_incorrect"],
            "empirical_accuracy": final_state["n_correct"] / final_state["n_observations"],
        }

    # Trust-lock diagnostic on the REAL (i.i.d.) sequence: trailing-50
    # accuracy vs. cumulative trust at several checkpoints, per agent.
    window = 50
    lock_diagnostic = {a: [] for a in AGENT_IDS}
    for a in AGENT_IDS:
        for i in range(window, n, 25):
            recent = [records[j]["per_agent_correct"][a] for j in range(i - window, i)]
            recent_acc = sum(recent) / window
            cumulative_trust = records[i - 1]["trust_after"][a]
            lock_diagnostic[a].append({
                "position": i, "trailing_50_accuracy": recent_acc, "cumulative_trust": cumulative_trust,
                "gap": cumulative_trust - recent_acc,
            })
    max_lock_gap = {
        a: max((abs(d["gap"]) for d in lock_diagnostic[a]), default=0.0) for a in AGENT_IDS
    }

    # Mathematical lock-in property of the update rule itself (not data
    # -dependent): marginal trust shift from one more observation, early
    # vs. late in the sequence.
    def marginal_shift(n_obs: int) -> float:
        return 1 / (n_obs + 2)  # d(trust)/d(one observation), Beta(1,1) posterior

    mathematical_lockin = {
        "marginal_shift_at_n=1": marginal_shift(1),
        "marginal_shift_at_n=10": marginal_shift(10),
        "marginal_shift_at_n=50": marginal_shift(50),
        "marginal_shift_at_n=250": marginal_shift(250),
    }

    # ---- minority-truth analysis (trust-weighted version) ----
    minority_wins_by_trust = []
    for r in records:
        if r["decision_type"] not in ("weighted_decision",):
            continue
        winners = set(r["winning_cluster"] or [])
        losers = [a for a in r["active_agents"] if a not in winners]
        if len(winners) < len(losers):
            minority_wins_by_trust.append({
                "example_id": r["example_id"], "sequence_position": r["sequence_position"],
                "minority_cluster": sorted(winners), "minority_claim": r["b4_claim"],
                "minority_trust": {a: r["trust_before"][a] for a in winners},
                "majority_agents": losers, "majority_trust": {a: r["trust_before"][a] for a in losers},
                "b4_correct": r["correct"], "gold_answers": r["gold_answers"],
            })

    majority_correct_minority_wrong_preserved = [
        r["example_id"] for r in records
        if r["decision_type"] == "unanimous" or (
            r["winning_cluster"] and len(r["winning_cluster"]) > len(r["active_agents"]) - len(r["winning_cluster"])
            and r["correct"]
        )
    ]

    qwen_wrong_rescued = [r["example_id"] for r in records if not r["per_agent_correct"][STRONGEST_AGENT] and r["correct"]]
    qwen_correct_overridden = [
        {"example_id": r["example_id"], "sequence_position": r["sequence_position"],
         "qwen_claim": r["claims"][STRONGEST_AGENT], "qwen_trust": r["trust_before"][STRONGEST_AGENT],
         "b4_claim": r["b4_claim"], "winning_cluster": r["winning_cluster"], "gold_answers": r["gold_answers"]}
        for r in records
        if r["per_agent_correct"][STRONGEST_AGENT] and not r["correct"]
        and STRONGEST_AGENT not in (r["winning_cluster"] or [])
    ]

    summary = {
        "n": n,
        "b4_accuracy": b4_accuracy,
        "mean_gold_coverage": sum(coverages) / len(coverages) if coverages else None,
        "n_no_decision": n_no_decision, "no_decision_rate": n_no_decision / n,
        "n_ties": n_tie, "n_all_abstained": n_abstained,
        "n_clear_decisions": n - n_no_decision,
        "decision_type_counts": decision_type_counts,
        "individual_accuracy": individual_accuracy,
        "b1_accuracy": b1_accuracy, "b2_accuracy": b2_accuracy, "b3_accuracy": b3_accuracy,
        "b4_minus_agent_a_llama": b4_accuracy - individual_accuracy["agent_a"],
        "b4_minus_agent_b_qwen": b4_accuracy - individual_accuracy["agent_b"],
        "b4_minus_agent_c_gemma": b4_accuracy - individual_accuracy["agent_c"],
        "b4_minus_b1_equal_trust_control": b4_accuracy - b1_accuracy,
        "b4_minus_b2": b4_accuracy - b2_accuracy,
        "b4_minus_b3": b4_accuracy - b3_accuracy,
        "confusion_vs_each_agent": confusion_vs_agent,
        "confusion_vs_b1": confusion_vs_b1, "confusion_vs_b2": confusion_vs_b2, "confusion_vs_b3": confusion_vs_b3,
        "trust_evolution": trust_evolution,
        "trust_lock_diagnostic_max_gap": max_lock_gap,
        "mathematical_lockin_marginal_shift": mathematical_lockin,
        "n_minority_wins_by_trust": len(minority_wins_by_trust),
        "minority_wins_by_trust_accuracy": (
            sum(c["b4_correct"] for c in minority_wins_by_trust) / len(minority_wins_by_trust)
            if minority_wins_by_trust else None
        ),
        "n_qwen_wrong_rescued_by_b4": len(qwen_wrong_rescued),
        "n_qwen_correct_overridden_by_b4": len(qwen_correct_overridden),
        "wall_time_s": wall_time_s,
        "n_new_model_calls": 0, "n_new_nli_calls": 0, "n_new_cost_usd": 0.0,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    CASES_PATH.write_text(json.dumps({
        "minority_wins_by_trust": minority_wins_by_trust,
        "qwen_correct_overridden_by_b4": qwen_correct_overridden,
        "qwen_wrong_rescued_by_b4": qwen_wrong_rescued,
        "trust_lock_diagnostic_by_agent": lock_diagnostic,
    }, indent=2))

    manifest = {
        "experiment_name": "b4_persistent_trust",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "trust_algorithm": "Beta(1,1) posterior mean (Laplace-smoothed running accuracy), no decay, cold start at 0.5",
        "trust_algorithm_version": "phase9_v1",
        "sequence_order": "sorted(example_id), deterministic",
        "cold_start": "calibration split NOT used to pre-set trust -- see Phase 9 report ambiguity resolution #5",
        "dataset_split": "data/ramdocs/splits_seed42.json test_ids (n=250), verified disjoint from calibration_ids",
        "agent_priority_order_tiebreak_only": AGENT_PRIORITY_ORDER,
        "strongest_agent_for_comparison": STRONGEST_AGENT,
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase5_clustering": sha256_of(PHASE5_PATH),
            "b1_majority_vote": sha256_of(B1_PATH),
            "b2_confidence_weighted": sha256_of(B2_PATH),
            "b3_evidence_quality": sha256_of(B3_PATH),
            "split": sha256_of(SPLIT_PATH),
        },
        "output_file": str(OUT_PATH),
        "trust_store_final": str(TRUST_STORE_FINAL_PATH),
        "trust_trajectory": str(TRUST_TRAJECTORY_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nPer-example log: {OUT_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Notable cases: {CASES_PATH}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Final trust store: {TRUST_STORE_FINAL_PATH}")


if __name__ == "__main__":
    main()
