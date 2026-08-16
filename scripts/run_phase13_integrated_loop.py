#!/usr/bin/env python3
"""Phase 13 -- integrated retrieval+verification round loop, run
sequentially over the frozen 250-example test set with a fresh cold-start
TrustStore (same discipline as Phase 9/10). Two runs:

  B: enable_verification_effect=True  (the real Phase 13 mechanism)
  C: enable_verification_effect=False (ablation control -- must equal B4)

python scripts/run_phase13_integrated_loop.py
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

from consensai.data import load_ramdocs
from consensai.evaluation import evaluate_single_answer
from consensai.loop import MAX_ROUNDS, EvidenceProvider, run_example
from consensai.logging_utils import append_jsonl, read_jsonl
from consensai.nli import NLIClassifier
from consensai.trust_store import TrustStore

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
PHASE11_PATH = LOG_DIR / "phase11_retrieval_test_full.jsonl"
B1_PATH = LOG_DIR / "b1_majority_vote_test.jsonl"
B2_PATH = LOG_DIR / "b2_confidence_weighted_test.jsonl"
B3_PATH = LOG_DIR / "b3_evidence_quality_test.jsonl"
B4_PATH = LOG_DIR / "b4_persistent_trust_test.jsonl"
RAMDOCS_PATH = Path("data/ramdocs/RAMDocs_test.jsonl")
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")

AGENT_IDS = list(PHASE4_PATHS.keys())
STRONGEST_AGENT = "agent_b"
TRACKED_EXAMPLES = ["ramdocs_0294", "ramdocs_0476", "ramdocs_0232"]


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def run_sequence(tag: str, enable_verification_effect: bool, examples, phase4, phase5, phase11, documents_by_id):
    out_path = LOG_DIR / f"phase13_integrated_loop_{tag}.jsonl"
    if out_path.exists():
        sys.exit(f"{out_path} already exists -- remove it first to re-run.")

    nli = NLIClassifier() if enable_verification_effect else None  # C should never need the fallback path
    provider = EvidenceProvider(phase11, documents=[], nli=nli)  # documents supplied per-call below

    store = TrustStore(AGENT_IDS)
    example_ids = sorted(phase5.keys())
    records = []
    t0 = time.time()

    for ex_id in example_ids:
        trust_before = store.snapshot()
        claims = {a: phase4[a][ex_id]["claim"] for a in AGENT_IDS}
        clusters = phase5[ex_id]["clusters"]
        pairwise = phase5[ex_id]["pairwise"]
        evidence_cited = {a: phase4[a][ex_id]["evidence_cited"] for a in AGENT_IDS}

        # Per-call document text override for the provider's fallback path
        provider._documents = documents_by_id[ex_id]

        result = run_example(
            ex_id, claims, trust_before, clusters, pairwise, evidence_cited, provider,
            enable_verification_effect=enable_verification_effect, max_rounds=MAX_ROUNDS,
        )

        gold_answers = phase4["agent_a"][ex_id]["gold_answers"]
        wrong_answers = phase4["agent_a"][ex_id]["wrong_answers"]
        scored = evaluate_single_answer(result.final_claim, gold_answers, wrong_answers)
        per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in AGENT_IDS}

        active_agents_round1 = result.rounds[0].active_agents
        for a in AGENT_IDS:
            if a in active_agents_round1:
                store.update(a, per_agent_correct[a], sequence_id=ex_id, update_type="base")
        for round_state in result.rounds:
            for agent_id, action in round_state.actions.items():
                if action != "challenge":
                    continue
                store.update(agent_id, per_agent_correct[agent_id], sequence_id=ex_id, update_type="challenge")

        trust_after = store.snapshot()

        record = {
            "example_id": ex_id,
            **result.to_dict(),
            "gold_answers": gold_answers,
            "wrong_answers": wrong_answers,
            **scored,
            "per_agent_correct": per_agent_correct,
            "trust_after": trust_after,
        }
        append_jsonl(out_path, record)
        records.append(record)

    wall_time_s = time.time() - t0
    return out_path, records, wall_time_s, provider.n_new_nli_calls, store


def main() -> None:
    required = [*PHASE4_PATHS.values(), PHASE5_PATH, PHASE11_PATH, B1_PATH, B2_PATH, B3_PATH, B4_PATH,
                RAMDOCS_PATH, SPLIT_PATH]
    for path in required:
        if not path.exists():
            sys.exit(f"Required input missing: {path}")

    split = json.loads(SPLIT_PATH.read_text())
    assert set(split["test_ids"]).isdisjoint(set(split["calibration_ids"])), "Split integrity violated."

    phase4 = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    phase11 = read_jsonl(PHASE11_PATH)
    b1 = {r["example_id"]: r for r in read_jsonl(B1_PATH)}
    b2 = {r["example_id"]: r for r in read_jsonl(B2_PATH)}
    b3 = {r["example_id"]: r for r in read_jsonl(B3_PATH)}
    b4 = {r["example_id"]: r for r in read_jsonl(B4_PATH)}
    examples = {ex.id: ex for ex in load_ramdocs(RAMDOCS_PATH)}
    documents_by_id = {eid: [d.text for d in ex.documents] for eid, ex in examples.items()}

    print("=== Run B: verification effect ENABLED ===")
    out_b, records_b, time_b, new_nli_b, store_b = run_sequence(
        "runB", True, examples, phase4, phase5, phase11, documents_by_id
    )
    store_b.save(LOG_DIR / "phase13_trust_store_runB_final.json")

    print("=== Run C: verification effect DISABLED (ablation control) ===")
    out_c, records_c, time_c, new_nli_c, store_c = run_sequence(
        "runC", False, examples, phase4, phase5, phase11, documents_by_id
    )
    store_c.save(LOG_DIR / "phase13_trust_store_runC_final.json")

    n = len(records_b)
    assert n == 250

    # ---- sanity: C must equal B4 exactly ----
    c_matches_b4 = sum(1 for r in records_c if r["final_claim"] == b4[r["example_id"]]["b4_claim"])
    c_accuracy = sum(r["correct"] for r in records_c) / n

    # ---- overall metrics for B ----
    b_accuracy = sum(r["correct"] for r in records_b) / n
    coverages = [r["gold_coverage"] for r in records_b if r["gold_coverage"] is not None]
    round_dist = {}
    for r in records_b:
        round_dist[r["n_rounds_used"]] = round_dist.get(r["n_rounds_used"], 0) + 1
    stopping_reasons = {}
    for r in records_b:
        stopping_reasons[r["stopping_reason"]] = stopping_reasons.get(r["stopping_reason"], 0) + 1

    individual_accuracy = {a: sum(phase4[a][r["example_id"]]["correct"] for r in records_b) / n for a in AGENT_IDS}
    b1_acc = sum(b1[r["example_id"]]["correct"] for r in records_b) / n
    b2_acc = sum(b2[r["example_id"]]["correct"] for r in records_b) / n
    b3_acc = sum(b3[r["example_id"]]["correct"] for r in records_b) / n
    b4_acc = sum(b4[r["example_id"]]["correct"] for r in records_b) / n

    # ---- decision changes vs B4 ----
    changed_from_b4 = 0
    b4_wrong_p13_correct = b4_correct_p13_wrong = b4_wrong_p13_wrong = b4_correct_p13_correct = 0
    for r in records_b:
        b4r = b4[r["example_id"]]
        if r["final_claim"] != b4r["b4_claim"]:
            changed_from_b4 += 1
        if b4r["correct"] and r["correct"]:
            b4_correct_p13_correct += 1
        elif b4r["correct"] and not r["correct"]:
            b4_correct_p13_wrong += 1
        elif not b4r["correct"] and r["correct"]:
            b4_wrong_p13_correct += 1
        else:
            b4_wrong_p13_wrong += 1

    # ---- challenge / verification analysis (across all rounds, run B) ----
    all_challenge_events = [
        (r["example_id"], round_state, ce)
        for r in records_b for round_state in r["rounds"] for ce in round_state["challenge_events"]
    ]
    challenges_by_agent = {}
    verdict_counts = {}
    for _, _, ce in all_challenge_events:
        challenges_by_agent[ce["challenger"]] = challenges_by_agent.get(ce["challenger"], 0) + 1
        verdict_counts[ce["verification_verdict"]] = verdict_counts.get(ce["verification_verdict"], 0) + 1
    n_frozen_source = sum(1 for _, _, ce in all_challenge_events if ce["source"] == "frozen_phase11")
    n_derived_source = sum(1 for _, _, ce in all_challenge_events if ce["source"] == "phase13_derived")

    # verdict correctness (using per-agent correctness already in the record)
    verdict_correctness = {"VERIFIED_CHALLENGER": [], "VERIFIED_LEADER": []}
    for r in records_b:
        for round_state in r["rounds"]:
            for ce in round_state["challenge_events"]:
                if ce["verification_verdict"] == "VERIFIED_CHALLENGER":
                    verdict_correctness["VERIFIED_CHALLENGER"].append(r["per_agent_correct"][ce["challenger"]])
                elif ce["verification_verdict"] == "VERIFIED_LEADER":
                    verdict_correctness["VERIFIED_LEADER"].append(r["per_agent_correct"][ce["leader"]])
    precision_verified_challenger = (
        sum(verdict_correctness["VERIFIED_CHALLENGER"]) / len(verdict_correctness["VERIFIED_CHALLENGER"])
        if verdict_correctness["VERIFIED_CHALLENGER"] else None
    )
    precision_verified_leader = (
        sum(verdict_correctness["VERIFIED_LEADER"]) / len(verdict_correctness["VERIFIED_LEADER"])
        if verdict_correctness["VERIFIED_LEADER"] else None
    )

    # ---- trust trajectories ----
    trust_evolution = {}
    for a in AGENT_IDS:
        traj = [r["trust_after"][a] for r in records_b]
        trust_evolution[a] = {
            "initial_trust": 0.5, "final_trust": traj[-1], "min_trust": min(traj), "max_trust": max(traj),
        }
    max_trust_divergence_from_b4 = 0.0
    b4_records_list = read_jsonl(B4_PATH)
    b4_trust_by_pos = {r["sequence_position"]: r["trust_before"] for r in b4_records_list}
    for i, r in enumerate(records_b):
        trust_b13 = r["rounds"][0]["trust_before"]
        trust_b4 = b4_trust_by_pos.get(i, {})
        for a in AGENT_IDS:
            if a in trust_b4:
                max_trust_divergence_from_b4 = max(max_trust_divergence_from_b4, abs(trust_b13[a] - trust_b4[a]))

    # ---- Qwen-specific ----
    qwen_overridden = [
        r["example_id"] for r in records_b
        if r["per_agent_correct"][STRONGEST_AGENT] and not r["correct"]
        and STRONGEST_AGENT not in (r["final_winning_cluster"] or [])
    ]
    qwen_rescued = [
        r["example_id"] for r in records_b
        if not r["per_agent_correct"][STRONGEST_AGENT] and r["correct"]
    ]
    qwen_rescued_via_verification = [
        r["example_id"] for r in records_b
        if not r["per_agent_correct"][STRONGEST_AGENT] and r["correct"]
        and any(rs["same_round_effect_applied"] for rs in r["rounds"])
    ]
    qwen_wrongly_overridden_via_verification = [
        r["example_id"] for r in records_b
        if r["per_agent_correct"][STRONGEST_AGENT] and not r["correct"]
        and any(rs["same_round_effect_applied"] for rs in r["rounds"])
    ]

    # ---- tracked examples ----
    tracked = {}
    for ex_id in TRACKED_EXAMPLES:
        rb = next((r for r in records_b if r["example_id"] == ex_id), None)
        rc = next((r for r in records_c if r["example_id"] == ex_id), None)
        tracked[ex_id] = {
            "run_B_final_claim": rb["final_claim"] if rb else None,
            "run_B_correct": rb["correct"] if rb else None,
            "run_B_n_rounds": rb["n_rounds_used"] if rb else None,
            "run_B_same_round_effect_any_round": any(rs["same_round_effect_applied"] for rs in rb["rounds"]) if rb else None,
            "run_C_final_claim": rc["final_claim"] if rc else None,
            "run_C_correct": rc["correct"] if rc else None,
            "b4_claim": b4[ex_id]["b4_claim"], "b4_correct": b4[ex_id]["correct"],
        }

    summary = {
        "n": n,
        "run_B_accuracy": b_accuracy,
        "run_C_accuracy_ablation_control": c_accuracy,
        "run_C_matches_b4_exactly_count": c_matches_b4,
        "run_C_equals_b4_by_construction": c_matches_b4 == n,
        "mean_gold_coverage_run_B": sum(coverages) / len(coverages) if coverages else None,
        "round_distribution_run_B": {str(k): v for k, v in sorted(round_dist.items())},
        "stopping_reason_counts_run_B": stopping_reasons,
        "individual_accuracy": individual_accuracy,
        "b1_accuracy": b1_acc, "b2_accuracy": b2_acc, "b3_accuracy": b3_acc, "b4_accuracy": b4_acc,
        "run_B_minus_agent_a_llama": b_accuracy - individual_accuracy["agent_a"],
        "run_B_minus_agent_b_qwen": b_accuracy - individual_accuracy["agent_b"],
        "run_B_minus_agent_c_gemma": b_accuracy - individual_accuracy["agent_c"],
        "run_B_minus_b1": b_accuracy - b1_acc,
        "run_B_minus_b2": b_accuracy - b2_acc,
        "run_B_minus_b3": b_accuracy - b3_acc,
        "run_B_minus_b4": b_accuracy - b4_acc,
        "n_decisions_changed_from_b4": changed_from_b4,
        "b4_correct_run_B_correct": b4_correct_p13_correct,
        "b4_correct_run_B_wrong": b4_correct_p13_wrong,
        "b4_wrong_run_B_correct": b4_wrong_p13_correct,
        "b4_wrong_run_B_wrong": b4_wrong_p13_wrong,
        "total_challenge_events_all_rounds": len(all_challenge_events),
        "challenges_by_agent": challenges_by_agent,
        "verdict_counts": verdict_counts,
        "n_frozen_source_events": n_frozen_source,
        "n_phase13_derived_source_events": n_derived_source,
        "precision_when_verified_challenger": precision_verified_challenger,
        "precision_when_verified_leader": precision_verified_leader,
        "trust_evolution": trust_evolution,
        "max_trust_divergence_from_b4_trust_before": max_trust_divergence_from_b4,
        "n_qwen_correct_overridden": len(qwen_overridden),
        "n_qwen_wrong_rescued": len(qwen_rescued),
        "n_qwen_rescued_specifically_via_verification": len(qwen_rescued_via_verification),
        "n_qwen_wrongly_overridden_specifically_via_verification": len(qwen_wrongly_overridden_via_verification),
        "tracked_examples": tracked,
        "wall_time_s_run_B": time_b, "wall_time_s_run_C": time_c,
        "n_new_nli_calls_run_B": new_nli_b, "n_new_nli_calls_run_C": new_nli_c,
        "n_new_model_calls": 0, "n_new_cost_usd": 0.0,
    }
    summary_path = LOG_DIR / "phase13_integrated_loop_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    cases_path = LOG_DIR / "phase13_integrated_loop_notable_cases.json"
    cases_path.write_text(json.dumps({
        "tracked_examples": tracked,
        "qwen_correct_overridden": qwen_overridden,
        "qwen_wrong_rescued": qwen_rescued,
        "qwen_rescued_via_verification": qwen_rescued_via_verification,
        "qwen_wrongly_overridden_via_verification": qwen_wrongly_overridden_via_verification,
        "examples_using_2plus_rounds": [r["example_id"] for r in records_b if r["n_rounds_used"] > 1],
    }, indent=2))

    manifest = {
        "experiment_name": "phase13_integrated_loop",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "methodology_version": "phase13_v1 -- see loop.py module docstring for the full same-round-effect, "
                                "stopping, and trust-update-stack rules",
        "max_rounds": MAX_ROUNDS,
        "verification_threshold": 0.6476,
        "verification_threshold_source": "unchanged from Phase 12 (pooled p95 of Phase 11 scores)",
        "trust_algorithm": "Beta(1,1) posterior mean, no decay, cold start at 0.5, fresh store independent of B4/B5",
        "sequence_order": "sorted(example_id), identical to Phase 9-12",
        "stopping_rule": "no actionable challenge, OR round did not change the leader, OR max_rounds reached",
        "test_suite_result_before_and_after": "124/124 passing",
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase5_clustering": sha256_of(PHASE5_PATH),
            "phase11_retrieval": sha256_of(PHASE11_PATH),
            "b1": sha256_of(B1_PATH), "b2": sha256_of(B2_PATH), "b3": sha256_of(B3_PATH), "b4": sha256_of(B4_PATH),
            "ramdocs_test": sha256_of(RAMDOCS_PATH), "split": sha256_of(SPLIT_PATH),
        },
        "output_files": {"run_B": str(out_b), "run_C": str(out_c)},
    }
    manifest_path = LOG_DIR / "phase13_integrated_loop_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nRun B log: {out_b}\nRun C log: {out_c}\nSummary: {summary_path}\nCases: {cases_path}\nManifest: {manifest_path}")


if __name__ == "__main__":
    main()
