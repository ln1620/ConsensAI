#!/usr/bin/env python3
"""Phase 10 -- B5 Support/Challenge/Abstain, run as a strict sequential
simulation over the frozen 250-example test set (same deterministic order
as Phase 9). Zero new model or NLI calls.

THIS EXAMPLE'S DECISION IS IDENTICAL TO B4 (compute_b4_decision, reused
unchanged) -- per the approved plan, actions/challenges never alter the
current decision, only future trust. A FRESH cold-start TrustStore is used
(not a continuation of Phase 9's finalized one) so B4 and B5 differ in
exactly one respect: whether challenge outcomes add extra pseudo
-observations on top of the same base per-example update.

python scripts/run_b5_challenge.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.baselines.challenge import ACTION_CHALLENGE, derive_actions, resolve_challenge_outcomes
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
B4_PATH = LOG_DIR / "b4_persistent_trust_test.jsonl"
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")
OUT_PATH = LOG_DIR / "b5_challenge_test.jsonl"
SUMMARY_PATH = LOG_DIR / "b5_challenge_test_summary.json"
MANIFEST_PATH = LOG_DIR / "b5_challenge_test_manifest.json"
CASES_PATH = LOG_DIR / "b5_challenge_test_notable_cases.json"
TRUST_STORE_FINAL_PATH = LOG_DIR / "b5_trust_store_final.json"
TRUST_TRAJECTORY_PATH = LOG_DIR / "b5_trust_trajectory.json"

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
    required = [*PHASE4_PATHS.values(), PHASE5_PATH, B1_PATH, B2_PATH, B3_PATH, B4_PATH, SPLIT_PATH]
    for path in required:
        if not path.exists():
            sys.exit(f"Required input missing: {path}. Phases 4-9 must be complete before Phase 10 runs.")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    split = json.loads(SPLIT_PATH.read_text())
    test_ids_frozen = set(split["test_ids"])
    assert test_ids_frozen.isdisjoint(set(split["calibration_ids"])), "Split integrity violated -- refusing to run."

    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    b1 = {r["example_id"]: r for r in read_jsonl(B1_PATH)}
    b2 = {r["example_id"]: r for r in read_jsonl(B2_PATH)}
    b3 = {r["example_id"]: r for r in read_jsonl(B3_PATH)}
    b4_reference = {r["example_id"]: r for r in read_jsonl(B4_PATH)}  # Phase 9's own run -- reference only

    example_ids = sorted(phase5.keys())
    assert set(example_ids) == test_ids_frozen, "Sequence does not match the frozen test split exactly."

    t0 = time.time()
    store = TrustStore(AGENT_IDS)  # fresh cold start -- independent of Phase 9's finalized store
    records = []
    n_challenges_issued = {a: 0 for a in AGENT_IDS}
    n_challenges_verified = {a: 0 for a in AGENT_IDS}
    n_challenges_failed = {a: 0 for a in AGENT_IDS}

    for position, ex_id in enumerate(example_ids):
        trust_before = store.snapshot()
        claims = {a: phase4[a][ex_id]["claim"] for a in AGENT_IDS}
        clusters = phase5[ex_id]["clusters"]
        pairwise = phase5[ex_id]["pairwise"]

        # Decision: IDENTICAL mechanism to B4. No action/challenge input.
        decision = compute_b4_decision(ex_id, claims, trust_before, clusters)
        b5_claim = decision.b4_claim  # renamed locally only to avoid confusion with the Phase 9 reference below

        gold_answers = phase4["agent_a"][ex_id]["gold_answers"]
        wrong_answers = phase4["agent_a"][ex_id]["wrong_answers"]
        scored = evaluate_single_answer(b5_claim, gold_answers, wrong_answers)

        per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in AGENT_IDS}

        # Actions derived from Phase 5 relations + this decision's own
        # leading cluster -- no gold, no outcome information used here.
        actions = derive_actions(decision.active_agents, decision.winning_cluster, pairwise)
        challenge_outcomes = resolve_challenge_outcomes(actions, per_agent_correct)  # gold used ONLY here, post-decision

        # Base update: identical to Phase 9, every active agent, every example.
        for a in AGENT_IDS:
            if a in decision.active_agents:
                store.update(a, per_agent_correct[a], sequence_id=ex_id, update_type="base")

        # Challenge-outcome pseudo-observation: stacks with the base update.
        for a, verified in challenge_outcomes.items():
            n_challenges_issued[a] += 1
            if verified:
                n_challenges_verified[a] += 1
            else:
                n_challenges_failed[a] += 1
            store.update(a, verified, sequence_id=ex_id, update_type="challenge")

        trust_after = store.snapshot()
        b4_ref = b4_reference[ex_id]

        record = {
            "sequence_position": position,
            "example_id": ex_id,
            "question": phase4["agent_a"][ex_id]["question"],
            "claims": claims,
            "trust_before": trust_before,
            "active_agents": decision.active_agents,
            "n_active": decision.n_active,
            "cluster_weights": decision.cluster_weights,
            "winning_cluster": decision.winning_cluster,
            "decision_type": decision.decision_type,
            "representative_agent": decision.representative_agent,
            "b5_claim": b5_claim,
            "actions": {a: act.action for a, act in actions.items()},
            "challenge_relations": {a: act.relation_to_leader for a, act in actions.items() if act.action == ACTION_CHALLENGE},
            "challenge_outcomes": challenge_outcomes,
            "gold_answers": gold_answers,
            "wrong_answers": wrong_answers,
            **scored,
            "per_agent_correct": per_agent_correct,
            "trust_after": trust_after,
            "b1_claim": b1[ex_id]["b1_claim"], "b1_correct": b1[ex_id]["correct"],
            "b2_claim": b2[ex_id]["b2_claim"], "b2_correct": b2[ex_id]["correct"],
            "b3_claim": b3[ex_id]["b3_claim"], "b3_correct": b3[ex_id]["correct"],
            "b4_reference_claim": b4_ref["b4_claim"], "b4_reference_correct": b4_ref["correct"],
        }
        append_jsonl(OUT_PATH, record)
        records.append(record)

    wall_time_s = time.time() - t0
    store.save(TRUST_STORE_FINAL_PATH)
    TRUST_TRAJECTORY_PATH.write_text(json.dumps(store.to_dict()["history"], indent=2))

    n = len(records)
    b5_accuracy = sum(r["correct"] for r in records) / n
    coverages = [r["gold_coverage"] for r in records if r["gold_coverage"] is not None]
    n_tie = sum(1 for r in records if r["decision_type"] == "tie_no_decision")
    n_abstained = sum(1 for r in records if r["decision_type"] == "all_abstained")
    n_no_decision = n_tie + n_abstained

    individual_accuracy = {a: sum(phase4[a][eid]["correct"] for eid in example_ids) / n for a in AGENT_IDS}
    b1_accuracy = sum(r["b1_correct"] for r in records) / n
    b2_accuracy = sum(r["b2_correct"] for r in records) / n
    b3_accuracy = sum(r["b3_correct"] for r in records) / n
    b4_accuracy_reference = sum(r["b4_reference_correct"] for r in records) / n

    def confusion_vs(get_baseline_correct) -> dict:
        cc = sum(1 for r in records if get_baseline_correct(r) and r["correct"])
        cw = sum(1 for r in records if get_baseline_correct(r) and not r["correct"])
        wc = sum(1 for r in records if not get_baseline_correct(r) and r["correct"])
        ww = sum(1 for r in records if not get_baseline_correct(r) and not r["correct"])
        return {"correct_b5_correct": cc, "correct_b5_wrong": cw, "wrong_b5_correct": wc, "wrong_b5_wrong": ww,
                "net_gain": wc - cw, "implied_accuracy_delta": (wc - cw) / n}

    confusion_vs_agent = {a: confusion_vs(lambda r, a=a: r["per_agent_correct"][a]) for a in AGENT_IDS}
    confusion_vs_b1 = confusion_vs(lambda r: r["b1_correct"])
    confusion_vs_b2 = confusion_vs(lambda r: r["b2_correct"])
    confusion_vs_b3 = confusion_vs(lambda r: r["b3_correct"])
    confusion_vs_b4 = confusion_vs(lambda r: r["b4_reference_correct"])

    for a in AGENT_IDS:
        assert abs(confusion_vs_agent[a]["implied_accuracy_delta"] - (b5_accuracy - individual_accuracy[a])) < 1e-9
    assert abs(confusion_vs_b1["implied_accuracy_delta"] - (b5_accuracy - b1_accuracy)) < 1e-9
    assert abs(confusion_vs_b2["implied_accuracy_delta"] - (b5_accuracy - b2_accuracy)) < 1e-9
    assert abs(confusion_vs_b3["implied_accuracy_delta"] - (b5_accuracy - b3_accuracy)) < 1e-9
    assert abs(confusion_vs_b4["implied_accuracy_delta"] - (b5_accuracy - b4_accuracy_reference)) < 1e-9

    trust_evolution = {}
    for a in AGENT_IDS:
        traj = [r["trust_after"][a] for r in records]
        final_state = store.observations_snapshot()[a]
        trust_evolution[a] = {
            "initial_trust": 0.5, "final_trust": traj[-1], "min_trust": min(traj), "max_trust": max(traj),
            "n_updates_total": final_state["n_observations"],
            "n_correct": final_state["n_correct"], "n_incorrect": final_state["n_incorrect"],
            "n_challenges_issued": n_challenges_issued[a],
            "n_challenges_verified": n_challenges_verified[a],
            "n_challenges_failed": n_challenges_failed[a],
            "challenge_success_rate": (
                n_challenges_verified[a] / n_challenges_issued[a] if n_challenges_issued[a] else None
            ),
        }

    minority_wins_by_trust = []
    for r in records:
        if r["decision_type"] != "weighted_decision":
            continue
        winners = set(r["winning_cluster"] or [])
        losers = [a for a in r["active_agents"] if a not in winners]
        if len(winners) < len(losers):
            minority_wins_by_trust.append({
                "example_id": r["example_id"], "sequence_position": r["sequence_position"],
                "minority_cluster": sorted(winners), "minority_claim": r["b5_claim"],
                "b5_correct": r["correct"], "gold_answers": r["gold_answers"],
            })

    qwen_wrong_rescued = [r["example_id"] for r in records if not r["per_agent_correct"][STRONGEST_AGENT] and r["correct"]]
    qwen_correct_overridden = [
        {"example_id": r["example_id"], "sequence_position": r["sequence_position"],
         "qwen_claim": r["claims"][STRONGEST_AGENT], "qwen_trust": r["trust_before"][STRONGEST_AGENT],
         "b5_claim": r["b5_claim"], "winning_cluster": r["winning_cluster"], "gold_answers": r["gold_answers"]}
        for r in records
        if r["per_agent_correct"][STRONGEST_AGENT] and not r["correct"]
        and STRONGEST_AGENT not in (r["winning_cluster"] or [])
    ]

    summary = {
        "n": n,
        "b5_accuracy": b5_accuracy,
        "mean_gold_coverage": sum(coverages) / len(coverages) if coverages else None,
        "n_no_decision": n_no_decision, "no_decision_rate": n_no_decision / n,
        "n_ties": n_tie, "n_all_abstained": n_abstained,
        "individual_accuracy": individual_accuracy,
        "b1_accuracy": b1_accuracy, "b2_accuracy": b2_accuracy, "b3_accuracy": b3_accuracy,
        "b4_accuracy_phase9_reference_run": b4_accuracy_reference,
        "b5_minus_agent_a_llama": b5_accuracy - individual_accuracy["agent_a"],
        "b5_minus_agent_b_qwen": b5_accuracy - individual_accuracy["agent_b"],
        "b5_minus_agent_c_gemma": b5_accuracy - individual_accuracy["agent_c"],
        "b5_minus_b1": b5_accuracy - b1_accuracy,
        "b5_minus_b2": b5_accuracy - b2_accuracy,
        "b5_minus_b3": b5_accuracy - b3_accuracy,
        "b5_minus_b4_phase9_reference": b5_accuracy - b4_accuracy_reference,
        "confusion_vs_each_agent": confusion_vs_agent,
        "confusion_vs_b1": confusion_vs_b1, "confusion_vs_b2": confusion_vs_b2,
        "confusion_vs_b3": confusion_vs_b3, "confusion_vs_b4_phase9_reference": confusion_vs_b4,
        "trust_evolution": trust_evolution,
        "total_challenges_issued": sum(n_challenges_issued.values()),
        "total_challenges_verified": sum(n_challenges_verified.values()),
        "total_challenges_failed": sum(n_challenges_failed.values()),
        "n_minority_wins_by_trust": len(minority_wins_by_trust),
        "minority_wins_by_trust_accuracy": (
            sum(c["b5_correct"] for c in minority_wins_by_trust) / len(minority_wins_by_trust)
            if minority_wins_by_trust else None
        ),
        "n_qwen_wrong_rescued_by_b5": len(qwen_wrong_rescued),
        "n_qwen_correct_overridden_by_b5": len(qwen_correct_overridden),
        "wall_time_s": wall_time_s,
        "n_new_model_calls": 0, "n_new_nli_calls": 0, "n_new_cost_usd": 0.0,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))
    CASES_PATH.write_text(json.dumps({
        "minority_wins_by_trust": minority_wins_by_trust,
        "qwen_correct_overridden_by_b5": qwen_correct_overridden,
        "qwen_wrong_rescued_by_b5": qwen_wrong_rescued,
    }, indent=2))

    manifest = {
        "experiment_name": "b5_challenge",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "methodology_version": "phase10_v1 -- decision identical to B4; challenge outcome adds a "
                                "Beta(1,1) pseudo-observation (+1 correct if verified, +1 incorrect if "
                                "failed), stacking with the base per-example update. No same-round weight "
                                "change from challenges (deferred to Phase 13).",
        "trust_algorithm": "Beta(1,1) posterior mean, no decay, cold start at 0.5 (fresh store, independent of Phase 9's)",
        "sequence_order": "sorted(example_id), deterministic, identical order to Phase 9",
        "dataset_split": "data/ramdocs/splits_seed42.json test_ids (n=250)",
        "agent_priority_order_tiebreak_only": AGENT_PRIORITY_ORDER,
        "strongest_agent_for_comparison": STRONGEST_AGENT,
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase5_clustering": sha256_of(PHASE5_PATH),
            "b1_majority_vote": sha256_of(B1_PATH), "b2_confidence_weighted": sha256_of(B2_PATH),
            "b3_evidence_quality": sha256_of(B3_PATH), "b4_persistent_trust": sha256_of(B4_PATH),
            "split": sha256_of(SPLIT_PATH),
        },
        "output_file": str(OUT_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nPer-example log: {OUT_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Notable cases: {CASES_PATH}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
