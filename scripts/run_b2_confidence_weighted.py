#!/usr/bin/env python3
"""Phase 7 -- B2 confidence-weighted vote. Consumes the frozen Phase 4
test-split logs and the frozen Phase 5 clustering log; makes zero new
model or NLI calls. See consensai/baselines/confidence_weighted.py for the
exact rule and the explicit ambiguity-resolution writeup.

python scripts/run_b2_confidence_weighted.py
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

from consensai.baselines.confidence_weighted import AGENT_PRIORITY_ORDER, compute_b2_decision
from consensai.evaluation import evaluate_single_answer
from consensai.logging_utils import append_jsonl, read_jsonl

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
B1_PATH = LOG_DIR / "b1_majority_vote_test.jsonl"
OUT_PATH = LOG_DIR / "b2_confidence_weighted_test.jsonl"
SUMMARY_PATH = LOG_DIR / "b2_confidence_weighted_test_summary.json"
MANIFEST_PATH = LOG_DIR / "b2_confidence_weighted_test_manifest.json"
CASES_PATH = LOG_DIR / "b2_confidence_weighted_test_notable_cases.json"

STRONGEST_AGENT = "agent_b"
AGENT_LABELS = {"agent_a": "Llama3.2-3B", "agent_b": "Qwen2.5-7B", "agent_c": "Gemma3-4B"}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main() -> None:
    required = [*PHASE4_PATHS.values(), PHASE5_PATH, B1_PATH]
    for path in required:
        if not path.exists():
            sys.exit(f"Required input missing: {path}. Phases 4-6 must be complete before Phase 7 runs.")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run (B2 is fully deterministic).")

    t0 = time.time()

    phase4 = {agent_id: {r["example_id"]: r for r in read_jsonl(p)} for agent_id, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    b1 = {r["example_id"]: r for r in read_jsonl(B1_PATH)}
    example_ids = sorted(phase5.keys())

    records = []
    for ex_id in example_ids:
        claims = {a: phase4[a][ex_id]["claim"] for a in PHASE4_PATHS}
        confidences = {a: phase4[a][ex_id]["confidence_self_reported"] for a in PHASE4_PATHS}
        clusters = phase5[ex_id]["clusters"]
        decision = compute_b2_decision(ex_id, claims, confidences, clusters)

        gold_answers = phase4["agent_a"][ex_id]["gold_answers"]
        wrong_answers = phase4["agent_a"][ex_id]["wrong_answers"]
        scored = evaluate_single_answer(decision.b2_claim, gold_answers, wrong_answers)

        per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in PHASE4_PATHS}
        differs_from = {a: (a not in (decision.winning_cluster or [])) for a in PHASE4_PATHS}

        record = {
            "example_id": ex_id,
            "question": phase4["agent_a"][ex_id]["question"],
            "claims": claims,
            "confidences": confidences,
            **decision.to_dict(),
            "gold_answers": gold_answers,
            "wrong_answers": wrong_answers,
            **scored,
            "per_agent_correct": per_agent_correct,
            "differs_from_agent": differs_from,
            "b1_claim": b1[ex_id]["b1_claim"],
            "b1_correct": b1[ex_id]["correct"],
            "b1_winning_cluster": b1[ex_id]["winning_cluster"],
        }
        append_jsonl(OUT_PATH, record)
        records.append(record)

    wall_time_s = time.time() - t0

    # ---- aggregate summary ----
    n = len(records)
    n_correct = sum(r["correct"] for r in records)
    b2_accuracy = n_correct / n
    coverages = [r["gold_coverage"] for r in records if r["gold_coverage"] is not None]
    n_abstained = sum(1 for r in records if r["decision_type"] == "all_abstained")
    n_tie = sum(1 for r in records if r["decision_type"] == "tie_no_decision")
    n_no_decision = n_abstained + n_tie
    decision_type_counts: dict[str, int] = {}
    for r in records:
        decision_type_counts[r["decision_type"]] = decision_type_counts.get(r["decision_type"], 0) + 1

    individual_accuracy = {a: sum(phase4[a][eid]["correct"] for eid in example_ids) / n for a in PHASE4_PATHS}
    b1_accuracy = sum(r["b1_correct"] for r in records) / n

    def confusion_vs(get_baseline_correct) -> dict:
        cc = sum(1 for r in records if get_baseline_correct(r) and r["correct"])
        cw = sum(1 for r in records if get_baseline_correct(r) and not r["correct"])
        wc = sum(1 for r in records if not get_baseline_correct(r) and r["correct"])
        ww = sum(1 for r in records if not get_baseline_correct(r) and not r["correct"])
        return {"correct_b2_correct": cc, "correct_b2_wrong": cw, "wrong_b2_correct": wc, "wrong_b2_wrong": ww,
                "net_gain": wc - cw, "implied_accuracy_delta": (wc - cw) / n}

    confusion_vs_agent = {a: confusion_vs(lambda r, a=a: r["per_agent_correct"][a]) for a in PHASE4_PATHS}
    confusion_vs_b1 = confusion_vs(lambda r: r["b1_correct"])

    for a in PHASE4_PATHS:
        assert abs(confusion_vs_agent[a]["implied_accuracy_delta"] - (b2_accuracy - individual_accuracy[a])) < 1e-9
    assert abs(confusion_vs_b1["implied_accuracy_delta"] - (b2_accuracy - b1_accuracy)) < 1e-9

    # ---- confidence analysis ----
    all_claims = [(a, phase4[a][eid]) for a in PHASE4_PATHS for eid in example_ids]
    conf_when_correct = {a: [] for a in PHASE4_PATHS}
    conf_when_wrong = {a: [] for a in PHASE4_PATHS}
    for a, rec in all_claims:
        (conf_when_correct if rec["correct"] else conf_when_wrong)[a].append(rec["confidence_self_reported"])

    confidence_vs_correctness = {}
    for a in PHASE4_PATHS:
        cc, cw = conf_when_correct[a], conf_when_wrong[a]
        confidence_vs_correctness[a] = {
            "label": AGENT_LABELS[a],
            "accuracy": individual_accuracy[a],
            "mean_confidence_overall": statistics.mean(
                phase4[a][eid]["confidence_self_reported"] for eid in example_ids
            ),
            "mean_confidence_when_correct": statistics.mean(cc) if cc else None,
            "mean_confidence_when_wrong": statistics.mean(cw) if cw else None,
            "confidence_correct_wrong_gap": (statistics.mean(cc) - statistics.mean(cw)) if cc and cw else None,
        }

    # Pooled point-biserial-style correlation: confidence vs. correctness (0/1), across all 750 claims.
    xs = [phase4[a][eid]["confidence_self_reported"] for a in PHASE4_PATHS for eid in example_ids]
    ys = [1.0 if phase4[a][eid]["correct"] else 0.0 for a in PHASE4_PATHS for eid in example_ids]
    mean_x, mean_y = statistics.mean(xs), statistics.mean(ys)
    cov = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    std_x = statistics.pstdev(xs)
    std_y = statistics.pstdev(ys)
    pooled_correlation = cov / (len(xs) * std_x * std_y) if std_x > 0 and std_y > 0 else None

    # Does B2 disproportionately trust Gemma (agent_c)? Precise test: B2's
    # winning cluster contains Gemma, but B1's winning cluster (pure count,
    # same Phase 5 clusters) did NOT contain Gemma -- i.e. Gemma's raw
    # confidence, not the number of agents agreeing with it, is what put
    # its claim over the top.
    b1_vs_b2_diff = [r for r in records if r["b2_claim"] != r["b1_claim"]]
    gemma_swing_cases = []
    for r in records:
        if not r["winning_cluster"] or "agent_c" not in r["winning_cluster"]:
            continue
        b1_winners = set(r["b1_winning_cluster"] or [])
        if "agent_c" not in b1_winners:
            gemma_swing_cases.append({
                "example_id": r["example_id"], "b2_winning_cluster": r["winning_cluster"],
                "b1_winning_cluster": r["b1_winning_cluster"], "b2_claim": r["b2_claim"],
                "gemma_confidence": r["confidences"]["agent_c"], "gold_answers": r["gold_answers"],
                "b2_correct": r["correct"],
            })

    b1_error_corrected_by_b2 = [r["example_id"] for r in records if not r["b1_correct"] and r["correct"]]
    b1_correct_broken_by_b2 = [r["example_id"] for r in records if r["b1_correct"] and not r["correct"]]

    qwen_correct_overridden_by_higher_confidence_weaker_agent = []
    for r in records:
        if r["decision_type"] in ("all_abstained", "tie_no_decision"):
            continue
        winners = set(r["winning_cluster"] or [])
        if (
            r["per_agent_correct"][STRONGEST_AGENT]
            and STRONGEST_AGENT not in winners
            and not r["correct"]
            and any(r["confidences"][w] > r["confidences"][STRONGEST_AGENT] for w in winners)
        ):
            qwen_correct_overridden_by_higher_confidence_weaker_agent.append({
                "example_id": r["example_id"],
                "qwen_claim": r["claims"][STRONGEST_AGENT], "qwen_confidence": r["confidences"][STRONGEST_AGENT],
                "b2_claim": r["b2_claim"], "winning_cluster": r["winning_cluster"],
                "winner_confidences": {w: r["confidences"][w] for w in winners},
                "gold_answers": r["gold_answers"],
            })

    summary = {
        "n": n,
        "b2_accuracy": b2_accuracy,
        "mean_gold_coverage": sum(coverages) / len(coverages) if coverages else None,
        "n_no_decision": n_no_decision,
        "no_decision_rate": n_no_decision / n,
        "n_ties": n_tie,
        "n_all_abstained": n_abstained,
        "n_clear_decisions": n - n_no_decision,
        "decision_type_counts": decision_type_counts,
        "individual_accuracy": individual_accuracy,
        "b1_accuracy": b1_accuracy,
        "b2_minus_agent_a_llama": b2_accuracy - individual_accuracy["agent_a"],
        "b2_minus_agent_b_qwen": b2_accuracy - individual_accuracy["agent_b"],
        "b2_minus_agent_c_gemma": b2_accuracy - individual_accuracy["agent_c"],
        "b2_minus_b1": b2_accuracy - b1_accuracy,
        "confusion_vs_each_agent": confusion_vs_agent,
        "confusion_vs_b1": confusion_vs_b1,
        "n_b2_differs_from_b1": len(b1_vs_b2_diff),
        "confidence_vs_correctness_by_agent": confidence_vs_correctness,
        "pooled_confidence_correctness_correlation": pooled_correlation,
        "n_b1_error_corrected_by_b2": len(b1_error_corrected_by_b2),
        "n_b1_correct_broken_by_b2": len(b1_correct_broken_by_b2),
        "n_qwen_correct_overridden_by_higher_confidence_weaker_agent": len(qwen_correct_overridden_by_higher_confidence_weaker_agent),
        "n_gemma_swing_cases": len(gemma_swing_cases),
        "gemma_swing_cases_accuracy": (
            sum(c["b2_correct"] for c in gemma_swing_cases) / len(gemma_swing_cases)
            if gemma_swing_cases else None
        ),
        "wall_time_s": wall_time_s,
        "n_new_model_calls": 0,
        "n_new_nli_calls": 0,
        "n_new_cost_usd": 0.0,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    CASES_PATH.write_text(json.dumps({
        "b1_error_corrected_by_b2": b1_error_corrected_by_b2,
        "b1_correct_broken_by_b2": b1_correct_broken_by_b2,
        "gemma_swing_cases": gemma_swing_cases,
        "qwen_correct_overridden_by_higher_confidence_weaker_agent": qwen_correct_overridden_by_higher_confidence_weaker_agent,
    }, indent=2))

    manifest = {
        "experiment_name": "b2_confidence_weighted",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "agent_priority_order_tiebreak_only": AGENT_PRIORITY_ORDER,
        "weighting_rule": "sum of raw self-reported confidence per cluster; argmax; strict ties -> no decision",
        "strongest_agent_for_comparison": STRONGEST_AGENT,
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase5_clustering": sha256_of(PHASE5_PATH),
            "b1_majority_vote": sha256_of(B1_PATH),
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
