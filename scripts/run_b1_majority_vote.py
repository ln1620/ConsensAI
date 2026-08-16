#!/usr/bin/env python3
"""Phase 6 -- B1 majority vote. Consumes the frozen Phase 4 test-split logs
and the frozen Phase 5 clustering log; makes zero new model or NLI calls.
See consensai/baselines/majority_vote.py for the exact decision rule.

python scripts/run_b1_majority_vote.py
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

from consensai.baselines.majority_vote import AGENT_PRIORITY_ORDER, compute_b1_decision
from consensai.evaluation import evaluate_single_answer
from consensai.logging_utils import append_jsonl, read_jsonl

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
OUT_PATH = LOG_DIR / "b1_majority_vote_test.jsonl"
SUMMARY_PATH = LOG_DIR / "b1_majority_vote_test_summary.json"
MANIFEST_PATH = LOG_DIR / "b1_majority_vote_test_manifest.json"

STRONGEST_AGENT = "agent_b"  # Qwen2.5-7B, 83.2% individually -- the bar B1 has to clear


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main() -> None:
    for path in [*PHASE4_PATHS.values(), PHASE5_PATH]:
        if not path.exists():
            sys.exit(f"Required input missing: {path}. Phase 4/5 must be complete before Phase 6 runs.")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run (B1 is fully deterministic, "
                  f"so a fresh run should reproduce it exactly; this guard is just to avoid silent append).")

    t0 = time.time()

    phase4 = {agent_id: {r["example_id"]: r for r in read_jsonl(p)} for agent_id, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    example_ids = sorted(phase5.keys())

    records = []
    for ex_id in example_ids:
        claims = {a: phase4[a][ex_id]["claim"] for a in PHASE4_PATHS}
        clusters = phase5[ex_id]["clusters"]
        decision = compute_b1_decision(ex_id, claims, clusters)

        gold_answers = phase4["agent_a"][ex_id]["gold_answers"]
        wrong_answers = phase4["agent_a"][ex_id]["wrong_answers"]
        scored = evaluate_single_answer(decision.b1_claim, gold_answers, wrong_answers)

        per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in PHASE4_PATHS}
        differs_from = {
            a: (a not in (decision.winning_cluster or [])) for a in PHASE4_PATHS
        }

        record = {
            "example_id": ex_id,
            "question": phase4["agent_a"][ex_id]["question"],
            "claims": claims,
            **decision.to_dict(),
            "gold_answers": gold_answers,
            "wrong_answers": wrong_answers,
            **scored,
            "per_agent_correct": per_agent_correct,
            "differs_from_agent": differs_from,
        }
        append_jsonl(OUT_PATH, record)
        records.append(record)

    wall_time_s = time.time() - t0

    # ---- aggregate summary ----
    n = len(records)
    n_correct = sum(r["correct"] for r in records)
    b1_accuracy = n_correct / n
    coverages = [r["gold_coverage"] for r in records if r["gold_coverage"] is not None]
    n_abstained = sum(1 for r in records if r["majority_type"] == "all_abstained" or r["b1_claim"] == "")
    n_no_majority = sum(1 for r in records if r["majority_type"] == "no_majority")
    n_majority_types = {}
    for r in records:
        n_majority_types[r["majority_type"]] = n_majority_types.get(r["majority_type"], 0) + 1

    individual_accuracy = {
        a: sum(phase4[a][eid]["correct"] for eid in example_ids) / n for a in PHASE4_PATHS
    }

    def confusion_vs(agent_id: str) -> dict:
        cc = sum(1 for r in records if r["per_agent_correct"][agent_id] and r["correct"])
        cw = sum(1 for r in records if r["per_agent_correct"][agent_id] and not r["correct"])
        wc = sum(1 for r in records if not r["per_agent_correct"][agent_id] and r["correct"])
        ww = sum(1 for r in records if not r["per_agent_correct"][agent_id] and not r["correct"])
        return {
            f"{agent_id}_correct_b1_correct": cc,
            f"{agent_id}_correct_b1_wrong": cw,
            f"{agent_id}_wrong_b1_correct": wc,
            f"{agent_id}_wrong_b1_wrong": ww,
            "net_gain_over_agent": wc - cw,
            "implied_accuracy_delta": (wc - cw) / n,
        }

    confusion = {a: confusion_vs(a) for a in PHASE4_PATHS}

    # Sanity check: the confusion-matrix-implied delta must equal the
    # direct accuracy difference, or something above is wrong.
    for a in PHASE4_PATHS:
        implied = confusion[a]["implied_accuracy_delta"]
        direct = b1_accuracy - individual_accuracy[a]
        assert abs(implied - direct) < 1e-9, f"Confusion-matrix arithmetic disagrees with direct delta for {a}"

    differs_counts = {
        a: sum(1 for r in records if r["differs_from_agent"][a]) for a in PHASE4_PATHS
    }

    # Minority-correct-while-majority-wrong: general version (any single
    # active agent outside the winning cluster was right while B1's answer
    # was wrong), and the Qwen-specific version explicitly requested.
    minority_correct_majority_wrong = []
    qwen_overruled_cases = []
    qwen_rescued_cases = []
    for r in records:
        if r["majority_type"] in ("no_majority", "all_abstained"):
            continue
        winners = set(r["winning_cluster"] or [])
        if not r["correct"]:
            for a in r["active_agents"]:
                if a not in winners and r["per_agent_correct"][a]:
                    minority_correct_majority_wrong.append({
                        "example_id": r["example_id"], "minority_agent": a,
                        "minority_claim": r["claims"][a], "b1_claim": r["b1_claim"],
                        "gold_answers": r["gold_answers"],
                    })
        if r["per_agent_correct"][STRONGEST_AGENT] and STRONGEST_AGENT not in winners and not r["correct"]:
            qwen_overruled_cases.append({
                "example_id": r["example_id"], "qwen_claim": r["claims"][STRONGEST_AGENT],
                "b1_claim": r["b1_claim"], "winning_cluster": r["winning_cluster"],
                "gold_answers": r["gold_answers"],
            })
        if not r["per_agent_correct"][STRONGEST_AGENT] and r["correct"]:
            qwen_rescued_cases.append({
                "example_id": r["example_id"], "qwen_claim": r["claims"][STRONGEST_AGENT],
                "b1_claim": r["b1_claim"], "winning_cluster": r["winning_cluster"],
                "gold_answers": r["gold_answers"],
            })

    summary = {
        "n": n,
        "b1_accuracy": b1_accuracy,
        "mean_gold_coverage": sum(coverages) / len(coverages) if coverages else None,
        "n_abstained": n_abstained,
        "abstention_rate": n_abstained / n,
        "n_no_majority": n_no_majority,
        "no_majority_rate": n_no_majority / n,
        "n_clear_majority_or_unanimous": n - n_no_majority - (n_majority_types.get("all_abstained", 0)),
        "majority_type_counts": n_majority_types,
        "individual_accuracy": individual_accuracy,
        "b1_minus_agent_a_llama": b1_accuracy - individual_accuracy["agent_a"],
        "b1_minus_agent_b_qwen": b1_accuracy - individual_accuracy["agent_b"],
        "b1_minus_agent_c_gemma": b1_accuracy - individual_accuracy["agent_c"],
        "confusion_vs_each_agent": confusion,
        "n_differs_from_agent": differs_counts,
        "n_minority_correct_majority_wrong": len(minority_correct_majority_wrong),
        "n_qwen_correct_overruled_by_b1": len(qwen_overruled_cases),
        "n_qwen_wrong_rescued_by_b1": len(qwen_rescued_cases),
        "wall_time_s": wall_time_s,
        "n_new_model_calls": 0,
        "n_new_nli_calls": 0,
        "n_new_cost_usd": 0.0,
        "note_on_cost": "B1 makes zero new LLM or NLI calls -- it re-reads Phase 4 claims and Phase 5 "
                         "precomputed clusters only. wall_time_s is pure Python bookkeeping over 250 examples.",
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    cases_path = LOG_DIR / "b1_majority_vote_test_notable_cases.json"
    cases_path.write_text(json.dumps({
        "minority_correct_majority_wrong": minority_correct_majority_wrong,
        "qwen_correct_overruled_by_b1": qwen_overruled_cases,
        "qwen_wrong_rescued_by_b1": qwen_rescued_cases,
    }, indent=2))

    manifest = {
        "experiment_name": "b1_majority_vote",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "agent_priority_order": AGENT_PRIORITY_ORDER,
        "strongest_agent_for_comparison": STRONGEST_AGENT,
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase5_clustering": sha256_of(PHASE5_PATH),
        },
        "output_file": str(OUT_PATH),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"\nPer-example log: {OUT_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Notable cases: {cases_path}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
