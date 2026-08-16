#!/usr/bin/env python3
"""Phase 8 -- B3 evidence-quality-weighted vote. Consumes the frozen Phase 4
test-split logs, the frozen Phase 5 clustering log, and the frozen RAMDocs
document text (to resolve `evidence_cited` indices to actual text). Makes
NEW NLI calls (evidence-vs-claim, a pairing Phase 5 never computed) using
the SAME already-installed NLI model Phase 5 used -- no new model calls of
any other kind, no LLM calls, no new package/model install.

python scripts/run_b3_evidence_quality.py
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

from consensai.baselines.evidence_quality import AGENT_PRIORITY_ORDER, compute_b3_decision
from consensai.data import load_ramdocs
from consensai.evaluation import evaluate_single_answer
from consensai.evidence import score_evidence_quality
from consensai.logging_utils import append_jsonl, read_jsonl
from consensai.nli import NLIClassifier

LOG_DIR = Path("experiments/logs")
PHASE4_PATHS = {
    "agent_a": LOG_DIR / "phase4_independent_test_agent_a.jsonl",
    "agent_b": LOG_DIR / "phase4_independent_test_agent_b.jsonl",
    "agent_c": LOG_DIR / "phase4_independent_test_agent_c.jsonl",
}
PHASE5_PATH = LOG_DIR / "phase5_clustering_test_full.jsonl"
B1_PATH = LOG_DIR / "b1_majority_vote_test.jsonl"
B2_PATH = LOG_DIR / "b2_confidence_weighted_test.jsonl"
RAMDOCS_PATH = Path("data/ramdocs/RAMDocs_test.jsonl")
OUT_PATH = LOG_DIR / "b3_evidence_quality_test.jsonl"
SUMMARY_PATH = LOG_DIR / "b3_evidence_quality_test_summary.json"
MANIFEST_PATH = LOG_DIR / "b3_evidence_quality_test_manifest.json"
CASES_PATH = LOG_DIR / "b3_evidence_quality_test_notable_cases.json"

STRONGEST_AGENT = "agent_b"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def main() -> None:
    required = [*PHASE4_PATHS.values(), PHASE5_PATH, B1_PATH, B2_PATH, RAMDOCS_PATH]
    for path in required:
        if not path.exists():
            sys.exit(f"Required input missing: {path}. Phases 4-7 must be complete before Phase 8 runs.")
    if OUT_PATH.exists():
        sys.exit(f"{OUT_PATH} already exists -- remove it first to re-run.")

    print("Loading NLI model (reusing Phase 5's already-installed classifier)...")
    t_load = time.time()
    nli = NLIClassifier()
    print(f"  loaded in {time.time() - t_load:.1f}s (snapshot: {nli.resolved_snapshot()})")

    examples = {ex.id: ex for ex in load_ramdocs(RAMDOCS_PATH)}
    phase4 = {agent_id: {r["example_id"]: r for r in read_jsonl(p)} for agent_id, p in PHASE4_PATHS.items()}
    phase5 = {r["example_id"]: r for r in read_jsonl(PHASE5_PATH)}
    b1 = {r["example_id"]: r for r in read_jsonl(B1_PATH)}
    b2 = {r["example_id"]: r for r in read_jsonl(B2_PATH)}
    example_ids = sorted(phase5.keys())

    t0 = time.time()
    n_nli_calls = 0
    records = []
    for idx, ex_id in enumerate(example_ids, 1):
        doc_texts = [d.text for d in examples[ex_id].documents]
        claims = {a: phase4[a][ex_id]["claim"] for a in PHASE4_PATHS}
        evidence_cited = {a: phase4[a][ex_id]["evidence_cited"] for a in PHASE4_PATHS}

        evidence_scores = {}
        evidence_details = {}
        for a in PHASE4_PATHS:
            es = score_evidence_quality(claims[a], evidence_cited[a], doc_texts, nli)
            evidence_scores[a] = es.entailment_score
            evidence_details[a] = es.to_dict()
            n_nli_calls += len(es.per_document)

        clusters = phase5[ex_id]["clusters"]
        decision = compute_b3_decision(ex_id, claims, evidence_scores, clusters)

        gold_answers = phase4["agent_a"][ex_id]["gold_answers"]
        wrong_answers = phase4["agent_a"][ex_id]["wrong_answers"]
        scored = evaluate_single_answer(decision.b3_claim, gold_answers, wrong_answers)

        per_agent_correct = {a: phase4[a][ex_id]["correct"] for a in PHASE4_PATHS}

        record = {
            "example_id": ex_id,
            "question": phase4["agent_a"][ex_id]["question"],
            "claims": claims,
            "evidence_cited": evidence_cited,
            "evidence_scores": evidence_scores,
            "evidence_details": evidence_details,
            **decision.to_dict(),
            "gold_answers": gold_answers,
            "wrong_answers": wrong_answers,
            **scored,
            "per_agent_correct": per_agent_correct,
            "b1_claim": b1[ex_id]["b1_claim"], "b1_correct": b1[ex_id]["correct"],
            "b1_winning_cluster": b1[ex_id]["winning_cluster"],
            "b2_claim": b2[ex_id]["b2_claim"], "b2_correct": b2[ex_id]["correct"],
            "b2_winning_cluster": b2[ex_id]["winning_cluster"],
        }
        append_jsonl(OUT_PATH, record)
        records.append(record)
        if idx % 50 == 0 or idx == len(example_ids):
            print(f"  [{idx}/{len(example_ids)}]")

    wall_time_s = time.time() - t0

    # ---- aggregate summary ----
    n = len(records)
    b3_accuracy = sum(r["correct"] for r in records) / n
    coverages = [r["gold_coverage"] for r in records if r["gold_coverage"] is not None]
    n_tie = sum(1 for r in records if r["decision_type"] == "tie_no_decision")
    n_abstained = sum(1 for r in records if r["decision_type"] == "all_abstained")
    n_no_decision = n_tie + n_abstained
    decision_type_counts: dict[str, int] = {}
    for r in records:
        decision_type_counts[r["decision_type"]] = decision_type_counts.get(r["decision_type"], 0) + 1

    individual_accuracy = {a: sum(phase4[a][eid]["correct"] for eid in example_ids) / n for a in PHASE4_PATHS}
    b1_accuracy = sum(r["b1_correct"] for r in records) / n
    b2_accuracy = sum(r["b2_correct"] for r in records) / n

    def confusion_vs(get_baseline_correct) -> dict:
        cc = sum(1 for r in records if get_baseline_correct(r) and r["correct"])
        cw = sum(1 for r in records if get_baseline_correct(r) and not r["correct"])
        wc = sum(1 for r in records if not get_baseline_correct(r) and r["correct"])
        ww = sum(1 for r in records if not get_baseline_correct(r) and not r["correct"])
        return {"correct_b3_correct": cc, "correct_b3_wrong": cw, "wrong_b3_correct": wc, "wrong_b3_wrong": ww,
                "net_gain": wc - cw, "implied_accuracy_delta": (wc - cw) / n}

    confusion_vs_agent = {a: confusion_vs(lambda r, a=a: r["per_agent_correct"][a]) for a in PHASE4_PATHS}
    confusion_vs_b1 = confusion_vs(lambda r: r["b1_correct"])
    confusion_vs_b2 = confusion_vs(lambda r: r["b2_correct"])

    for a in PHASE4_PATHS:
        assert abs(confusion_vs_agent[a]["implied_accuracy_delta"] - (b3_accuracy - individual_accuracy[a])) < 1e-9
    assert abs(confusion_vs_b1["implied_accuracy_delta"] - (b3_accuracy - b1_accuracy)) < 1e-9
    assert abs(confusion_vs_b2["implied_accuracy_delta"] - (b3_accuracy - b2_accuracy)) < 1e-9

    # ---- minority truth + stronger evidence analysis ----
    minority_strong_evidence_cases = []
    for r in records:
        if r["decision_type"] in ("tie_no_decision", "all_abstained", "trivial_single", "unanimous"):
            continue
        winners = set(r["winning_cluster"] or [])
        losers = [a for a in r["active_agents"] if a not in winners]
        if len(winners) < len(losers):  # winning cluster IS the minority by count
            minority_strong_evidence_cases.append({
                "example_id": r["example_id"],
                "minority_cluster": sorted(winners), "minority_claim": r["b3_claim"],
                "minority_evidence_scores": {a: r["evidence_scores"][a] for a in winners},
                "majority_agents": losers,
                "majority_evidence_scores": {a: r["evidence_scores"][a] for a in losers},
                "b3_correct": r["correct"], "gold_answers": r["gold_answers"],
                "b1_would_have_picked": r["b1_claim"],
            })

    b3_beats_b1 = [r["example_id"] for r in records if not r["b1_correct"] and r["correct"]]
    b3_loses_to_b1 = [r["example_id"] for r in records if r["b1_correct"] and not r["correct"]]
    b3_beats_b2 = [r["example_id"] for r in records if not r["b2_correct"] and r["correct"]]
    b3_loses_to_b2 = [r["example_id"] for r in records if r["b2_correct"] and not r["correct"]]

    qwen_differs = [
        {"example_id": r["example_id"], "qwen_claim": r["claims"][STRONGEST_AGENT],
         "qwen_evidence_score": r["evidence_scores"][STRONGEST_AGENT], "b3_claim": r["b3_claim"],
         "gold_answers": r["gold_answers"], "qwen_correct": r["per_agent_correct"][STRONGEST_AGENT],
         "b3_correct": r["correct"]}
        for r in records
        if r["b3_claim"] != r["claims"][STRONGEST_AGENT] and r["per_agent_correct"][STRONGEST_AGENT]
    ]
    qwen_wrong_rescued = [
        r["example_id"] for r in records if not r["per_agent_correct"][STRONGEST_AGENT] and r["correct"]
    ]

    # Cases where evidence quality gave the WRONG signal: B3 picked a
    # cluster with meaningfully higher evidence score than the alternative,
    # yet was wrong -- the evidence-quality mechanism itself misfired, not
    # just "insufficient evidence".
    evidence_misfire_cases = []
    for r in records:
        if r["decision_type"] != "weighted_decision" or r["correct"]:
            continue
        winners = set(r["winning_cluster"] or [])
        w_score = max(r["evidence_scores"][a] for a in winners)
        others = [a for a in r["active_agents"] if a not in winners]
        if others and w_score - max(r["evidence_scores"][a] for a in others) > 0.3:
            evidence_misfire_cases.append({
                "example_id": r["example_id"], "b3_claim": r["b3_claim"],
                "winning_evidence_score": w_score, "gold_answers": r["gold_answers"],
            })

    # Cases where evidence is insufficient/ambiguous: every active agent's
    # evidence score is low (< 0.3), so whatever "won" did so by default,
    # not by genuine support.
    low_evidence_everywhere = [
        r["example_id"] for r in records
        if r["active_agents"] and max(r["evidence_scores"][a] for a in r["active_agents"]) < 0.3
    ]

    mean_evidence_score = statistics.mean(
        r["evidence_scores"][a] for r in records for a in PHASE4_PATHS if a in r["active_agents"]
    )

    summary = {
        "n": n,
        "b3_accuracy": b3_accuracy,
        "mean_gold_coverage": sum(coverages) / len(coverages) if coverages else None,
        "n_no_decision": n_no_decision, "no_decision_rate": n_no_decision / n,
        "n_ties": n_tie, "n_all_abstained": n_abstained,
        "n_clear_decisions": n - n_no_decision,
        "decision_type_counts": decision_type_counts,
        "individual_accuracy": individual_accuracy,
        "b1_accuracy": b1_accuracy, "b2_accuracy": b2_accuracy,
        "b3_minus_agent_a_llama": b3_accuracy - individual_accuracy["agent_a"],
        "b3_minus_agent_b_qwen": b3_accuracy - individual_accuracy["agent_b"],
        "b3_minus_agent_c_gemma": b3_accuracy - individual_accuracy["agent_c"],
        "b3_minus_b1": b3_accuracy - b1_accuracy,
        "b3_minus_b2": b3_accuracy - b2_accuracy,
        "confusion_vs_each_agent": confusion_vs_agent,
        "confusion_vs_b1": confusion_vs_b1,
        "confusion_vs_b2": confusion_vs_b2,
        "n_b3_beats_b1": len(b3_beats_b1), "n_b3_loses_to_b1": len(b3_loses_to_b1),
        "n_b3_beats_b2": len(b3_beats_b2), "n_b3_loses_to_b2": len(b3_loses_to_b2),
        "n_qwen_differs_from_b3": len(qwen_differs),
        "n_qwen_wrong_rescued_by_b3": len(qwen_wrong_rescued),
        "n_minority_wins_by_evidence": len(minority_strong_evidence_cases),
        "minority_wins_by_evidence_accuracy": (
            sum(c["b3_correct"] for c in minority_strong_evidence_cases) / len(minority_strong_evidence_cases)
            if minority_strong_evidence_cases else None
        ),
        "n_evidence_misfire_cases": len(evidence_misfire_cases),
        "n_low_evidence_everywhere": len(low_evidence_everywhere),
        "mean_evidence_score_active_agents": mean_evidence_score,
        "wall_time_s": wall_time_s,
        "n_new_model_calls": 0,
        "n_new_nli_calls": n_nli_calls,
        "n_new_cost_usd": 0.0,
        "note_on_cost": "Zero LLM calls. NLI calls are new (evidence-vs-claim, not computed by Phase 5) "
                         "but reuse the already-installed Phase 5 model -- no new download.",
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2))

    CASES_PATH.write_text(json.dumps({
        "minority_wins_by_evidence": minority_strong_evidence_cases,
        "b3_beats_b1": b3_beats_b1, "b3_loses_to_b1": b3_loses_to_b1,
        "b3_beats_b2": b3_beats_b2, "b3_loses_to_b2": b3_loses_to_b2,
        "qwen_differs_from_b3": qwen_differs,
        "qwen_wrong_rescued_by_b3": qwen_wrong_rescued,
        "evidence_misfire_cases": evidence_misfire_cases,
        "low_evidence_everywhere_sample": low_evidence_everywhere[:20],
    }, indent=2))

    manifest = {
        "experiment_name": "b3_evidence_quality",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "methodology_version": "w_i = Entailment(E_i, c_i) only "
                                "(SourceCredibility/Freshness not computable from RAMDocs; "
                                "R_i(t) out of Phase 8 scope by design) -- see Phase 8 report",
        "nli_model": nli.model_name,
        "nli_snapshot": nli.resolved_snapshot(),
        "agent_priority_order_tiebreak_only": AGENT_PRIORITY_ORDER,
        "strongest_agent_for_comparison": STRONGEST_AGENT,
        "input_files_sha256": {
            **{f"phase4_{a}": sha256_of(p) for a, p in PHASE4_PATHS.items()},
            "phase5_clustering": sha256_of(PHASE5_PATH),
            "b1_majority_vote": sha256_of(B1_PATH),
            "b2_confidence_weighted": sha256_of(B2_PATH),
            "ramdocs_test": sha256_of(RAMDOCS_PATH),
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
