#!/usr/bin/env python3
"""Phase 18 -- run the FROZEN B1 and B4 mechanisms, exactly once, over the
Phase 18 holdout (92 genuinely untouched examples). Imports
consensai.system.PrimarySystem (Phase 17's packaged B4) and
compute_b1_decision (unchanged) -- no reimplementation of either
algorithm. Same TrustStore algorithm, same cold start (0.5), same
sequential update discipline, same agent priority, same tie handling as
every prior phase.

Leakage discipline (per-example, matching Phase 9/16/17 exactly): for
each example, decide() reads a trust snapshot captured strictly before
it; both the B1 and B4 decisions are appended to the output log
immediately (frozen, never revised); ONLY THEN is gold consulted via
evaluate_single_answer; ONLY THEN is observe() called to advance trust.
No decision for example i can see example i's own gold, and no decision
for example i can see any example j>i's gold or trust state.

No tuning happens after seeing these results -- computed once.

python scripts/run_phase18_holdout_evaluation.py
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from consensai.baselines.majority_vote import compute_b1_decision
from consensai.clustering import cluster_claims
from consensai.data import load_split
from consensai.evaluation import evaluate_single_answer
from consensai.logging_utils import append_jsonl, read_jsonl
from consensai.nli import NLIClassifier
from consensai.system import AGENT_IDS, PrimarySystem

LOG_DIR = Path("experiments/logs")
HOLDOUT_AGENT_PATHS = {a: LOG_DIR / f"phase18_holdout_agents_{a}.jsonl" for a in AGENT_IDS}
IDS_MANIFEST_PATH = LOG_DIR / "phase18_holdout_ids.json"
SPLIT_PATH = Path("data/ramdocs/splits_seed42.json")
CLUSTER_OUT_PATH = LOG_DIR / "phase18_holdout_clustering.jsonl"

OUT_PATH = LOG_DIR / "phase18_independent_holdout.jsonl"
SUMMARY_PATH = LOG_DIR / "phase18_independent_holdout_summary.json"
CASES_PATH = LOG_DIR / "phase18_independent_holdout_notable_cases.json"
MANIFEST_PATH = LOG_DIR / "phase18_independent_holdout_manifest.json"

STRONGEST_AGENT = "agent_b"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def exact_mcnemar_p_value(b_rescues: int, c_regressions: int) -> float:
    """Exact two-sided McNemar's test on discordant pairs -- identical
    formula to Phase 16's run_phase16_holdout_evaluation.py, reused
    exactly (not reinvented) per the Phase 18 instructions."""
    n = b_rescues + c_regressions
    if n == 0:
        return 1.0
    k = min(b_rescues, c_regressions)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2 * p)


def wilson_ci(n_correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval -- identical to Phase 16's, reused exactly."""
    if n == 0:
        return (0.0, 0.0)
    phat = n_correct / n
    denom = 1 + z ** 2 / n
    center = (phat + z ** 2 / (2 * n)) / denom
    half = (z * math.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main() -> None:
    for p in [*HOLDOUT_AGENT_PATHS.values(), IDS_MANIFEST_PATH, SPLIT_PATH]:
        if not p.exists():
            sys.exit(f"Required input missing: {p}. Run scripts/run_phase18_holdout_agents.py first.")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    split = load_split(SPLIT_PATH)
    ids_manifest = json.loads(IDS_MANIFEST_PATH.read_text())
    holdout_ids_expected = set(ids_manifest["ids"])

    per_agent = {a: {r["example_id"]: r for r in read_jsonl(p)} for a, p in HOLDOUT_AGENT_PATHS.items()}
    example_ids = sorted(set.intersection(*(set(d.keys()) for d in per_agent.values())))

    # Runtime provenance re-check -- not assumed from the earlier audit.
    assert set(example_ids) == holdout_ids_expected, "Holdout claim set does not match the recorded id manifest."
    assert set(example_ids).isdisjoint(split.test_ids), "FATAL: holdout overlaps test_ids"
    assert set(example_ids).isdisjoint(split.unused_ids), "FATAL: holdout overlaps Phase 16 unused_ids"
    print(f"Holdout: {len(example_ids)} examples, disjoint from test_ids and Phase 16 unused_ids (verified).")

    print("Loading NLI model...")
    t0 = time.time()
    nli = NLIClassifier()
    print(f"  loaded in {time.time() - t0:.1f}s")

    clusters_by_id = {}
    t0 = time.time()
    for i, ex_id in enumerate(example_ids, 1):
        claims = {a: per_agent[a][ex_id]["claim"] for a in AGENT_IDS}
        result = cluster_claims(ex_id, claims, nli)
        append_jsonl(CLUSTER_OUT_PATH, result.to_dict())
        clusters_by_id[ex_id] = result.clusters
        if i % 25 == 0 or i == len(example_ids):
            print(f"  clustered [{i}/{len(example_ids)}]")
    print(f"Clustering: {time.time() - t0:.1f}s")

    # ---- DECISION PHASE + FREEZE + GOLD EVALUATION + TRUST UPDATE, per example, in order ----
    system = PrimarySystem(AGENT_IDS)
    records = []
    for position, ex_id in enumerate(example_ids):
        claims = {a: per_agent[a][ex_id]["claim"] for a in AGENT_IDS}
        clusters = clusters_by_id[ex_id]

        b1_decision = compute_b1_decision(ex_id, claims, clusters)
        b4_decision = system.decide(ex_id, claims, clusters)  # trust_before captured inside decide()
        # --- both decisions are now FROZEN: nothing below this line may change them ---

        gold_answers = per_agent["agent_a"][ex_id]["gold_answers"]
        wrong_answers = per_agent["agent_a"][ex_id]["wrong_answers"]
        b1_scored = evaluate_single_answer(b1_decision.b1_claim, gold_answers, wrong_answers)
        b4_scored = evaluate_single_answer(b4_decision.b4_claim, gold_answers, wrong_answers)

        per_agent_correct = {a: per_agent[a][ex_id]["correct"] for a in AGENT_IDS}
        trust_before = b4_decision.trust_before
        for a in AGENT_IDS:
            system.observe(a, per_agent_correct[a], sequence_id=ex_id)
        trust_after = system.snapshot()

        record = {
            "sequence_position": position, "example_id": ex_id,
            "claims": claims, "gold_answers": gold_answers, "wrong_answers": wrong_answers,
            "b1_claim": b1_decision.b1_claim, "b1_correct": b1_scored["correct"],
            "b1_majority_type": b1_decision.majority_type,
            "b4_claim": b4_decision.b4_claim, "b4_correct": b4_scored["correct"],
            "b4_decision_type": b4_decision.decision_type,
            "b4_gold_coverage": b4_scored["gold_coverage"],
            "trust_before": trust_before, "trust_after": trust_after,
            "winning_cluster": b4_decision.winning_cluster, "cluster_weights": b4_decision.cluster_weights,
            "representative_agent": b4_decision.representative_agent,
            "per_agent_correct": per_agent_correct,
        }
        records.append(record)
        append_jsonl(OUT_PATH, record)

    n = len(records)
    b1_acc = sum(r["b1_correct"] for r in records) / n
    b4_acc = sum(r["b4_correct"] for r in records) / n
    individual_acc = {a: sum(per_agent[a][eid]["correct"] for eid in example_ids) / n for a in AGENT_IDS}
    coverages = [r["b4_gold_coverage"] for r in records if r["b4_gold_coverage"] is not None]
    mean_coverage = sum(coverages) / len(coverages) if coverages else None
    n_no_decision = sum(1 for r in records if r["b4_decision_type"] in ("tie_no_decision", "all_abstained"))

    # ---- confusion / change matrix ----
    cc = sum(1 for r in records if r["b1_correct"] and r["b4_correct"])
    cw = sum(1 for r in records if r["b1_correct"] and not r["b4_correct"])  # regressions
    wc = sum(1 for r in records if not r["b1_correct"] and r["b4_correct"])  # rescues
    ww = sum(1 for r in records if not r["b1_correct"] and not r["b4_correct"])
    assert cc + cw + wc + ww == n
    n_disagree = sum(1 for r in records if r["b1_claim"] != r["b4_claim"])

    mcnemar_p = exact_mcnemar_p_value(wc, cw)
    b1_ci = wilson_ci(sum(r["b1_correct"] for r in records), n)
    b4_ci = wilson_ci(sum(r["b4_correct"] for r in records), n)

    # ---- rescue / regression case records (complete, not cherry-picked) ----
    rescue_cases = [r for r in records if not r["b1_correct"] and r["b4_correct"]]
    regression_cases = [r for r in records if r["b1_correct"] and not r["b4_correct"]]

    # ---- trust trajectory ----
    trust_traj = {a: [r["trust_after"][a] for r in records] for a in AGENT_IDS}
    trust_summary = {
        a: {
            "initial_trust": 0.5, "final_trust": trust_traj[a][-1],
            "min_trust": min(trust_traj[a]), "max_trust": max(trust_traj[a]),
            "empirical_accuracy": individual_acc[a],
            "final_trust_minus_empirical_accuracy": trust_traj[a][-1] - individual_acc[a],
        }
        for a in AGENT_IDS
    }
    trust_order = sorted(AGENT_IDS, key=lambda a: trust_summary[a]["final_trust"], reverse=True)
    empirical_order = sorted(AGENT_IDS, key=lambda a: individual_acc[a], reverse=True)

    qwen_overridden = sum(
        1 for r in records if r["per_agent_correct"][STRONGEST_AGENT] and not r["b4_correct"]
        and STRONGEST_AGENT not in (r["winning_cluster"] or [])
    )
    qwen_rescued = sum(1 for r in records if not r["per_agent_correct"][STRONGEST_AGENT] and r["b4_correct"])

    summary = {
        "methodology_version": "phase18_v1",
        "n": n, "n_target": 150, "n_deviation_reason": ids_manifest["deviation_reason"],
        "b1_accuracy": b1_acc, "b1_accuracy_wilson_95ci": b1_ci,
        "b4_accuracy": b4_acc, "b4_accuracy_wilson_95ci": b4_ci,
        "b4_minus_b1": b4_acc - b1_acc,
        "individual_accuracy": individual_acc,
        "mean_gold_coverage": mean_coverage, "no_decision_rate": n_no_decision / n,
        "confusion_matrix": {
            "b1_correct_b4_correct": cc, "b1_correct_b4_wrong": cw,
            "b1_wrong_b4_correct": wc, "b1_wrong_b4_wrong": ww,
        },
        "n_b4_rescues": wc, "n_b4_regressions": cw,
        "n_b1_b4_decision_disagreements": n_disagree,
        "exact_mcnemar_two_sided_p_value": mcnemar_p,
        "trust_summary": trust_summary,
        "trust_final_order": trust_order, "empirical_accuracy_order": empirical_order,
        "trust_order_matches_empirical_order": trust_order == empirical_order,
        "n_qwen_correct_overridden": qwen_overridden, "n_qwen_wrong_rescued": qwen_rescued,
        "comparison_to_phase16_holdout": {
            "phase16_n": 150, "phase16_b1_accuracy": 0.7333333333333333, "phase16_b4_accuracy": 0.7733333333333333,
            "phase16_delta": 0.04000000000000036, "phase16_rescues": 6, "phase16_regressions": 0,
            "phase16_mcnemar_p": 0.03125,
        },
        "comparison_to_development_test_set": {
            "dev_n": 250, "dev_b1_accuracy": 0.744, "dev_b4_accuracy": 0.792, "dev_delta": 0.048,
        },
        "note_on_significance": (
            f"n={n}, discordant pairs={wc + cw} -- small-sample exact McNemar test; "
            "do not over-interpret a single holdout run of this size as strong significance."
        ),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    CASES_PATH.write_text(json.dumps({
        "rescue_cases": rescue_cases, "regression_cases": regression_cases,
        "trust_trajectories": trust_traj,
    }, indent=2))

    manifest = {
        "experiment_name": "phase18_independent_holdout",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "trust_algorithm": "Beta(1,1) posterior mean, no decay, cold start at 0.5 -- via consensai.system.PrimarySystem, unmodified",
        "b4_decision_rule": "compute_b4_decision imported unchanged via consensai.system.PrimarySystem",
        "b1_decision_rule": "compute_b1_decision imported unchanged from consensai.baselines.majority_vote",
        "sequence_order": "sorted(example_id), deterministic",
        "holdout_source": "data/ramdocs/splits_seed42.json calibration_ids MINUS the 8 used in the Phase 3/4 smoke test",
        "holdout_ids_manifest": str(IDS_MANIFEST_PATH),
        "n_new_model_calls": f"{len(example_ids) * 3}",
        "n_new_nli_calls": "clustering calls over the holdout, Phase 5-identical",
        "tuning_after_holdout_evaluation": "NONE",
        "input_files_sha256": {f"holdout_{a}": sha256_of(p) for a, p in HOLDOUT_AGENT_PATHS.items()},
        "split_file_sha256": sha256_of(SPLIT_PATH),
        "output_file": str(OUT_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2, default=str))
    print(f"\nPer-example log: {OUT_PATH}\nSummary: {SUMMARY_PATH}\nCases: {CASES_PATH}\nManifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
