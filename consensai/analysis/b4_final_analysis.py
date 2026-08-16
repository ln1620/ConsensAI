"""Phase 16 -- descriptive, post-hoc analysis of the FROZEN B4/B1 runs.
Nothing here computes a decision, updates trust, or feeds back into any
mechanism -- every function takes already-decided records (B1's b1_claim,
B4's winning_cluster/cluster_weights/trust_before/trust_after, Phase 4's
per-agent claims/correctness) and only describes them. No gold-derived
value is ever passed into a decision function here because no decision
function is called here at all.

`STRONGEST_AGENT` / minority-truth / Qwen-overridden definitions are
copied VERBATIM from Phase 9's run_b4_persistent_trust.py -- reused, not
redefined, so results here are directly comparable to the frozen Phase 9
summary numbers.
"""
from __future__ import annotations

import statistics

STRONGEST_AGENT = "agent_b"
AGENT_IDS = ["agent_a", "agent_b", "agent_c"]

MARGIN_BUCKETS = [
    ("very_small", 0.0, 0.1),
    ("small", 0.1, 0.3),
    ("medium", 0.3, 0.6),
    ("large", 0.6, float("inf")),
]


def cluster_margin(cluster_weights: dict[str, float], winning_cluster: list[str] | None) -> tuple[float | None, str | None, float | None]:
    """Returns (winner_weight, runner_up_key, margin). None values when
    there's no winning cluster or fewer than 2 clusters to compare."""
    if not winning_cluster or len(cluster_weights) < 2:
        return (None, None, None)
    winner_key = ",".join(sorted(winning_cluster))
    winner_w = cluster_weights.get(winner_key)
    runner_up_key, runner_up_w = None, None
    for k, w in cluster_weights.items():
        if k == winner_key:
            continue
        if runner_up_w is None or w > runner_up_w:
            runner_up_key, runner_up_w = k, w
    if winner_w is None or runner_up_w is None:
        return (winner_w, runner_up_key, None)
    return (winner_w, runner_up_key, winner_w - runner_up_w)


def margin_bucket(margin: float | None) -> str | None:
    if margin is None:
        return None
    for name, lo, hi in MARGIN_BUCKETS:
        if lo <= margin < hi:
            return name
    return "large"


def build_full_diagnostic(
    example_ids: list[str],
    b1_by_id: dict[str, dict],
    b4_by_id: dict[str, dict],
    phase4_by_agent: dict[str, dict[str, dict]],
    agent_ids: list[str] = AGENT_IDS,
    strongest_agent: str = STRONGEST_AGENT,
) -> list[dict]:
    records = []
    for pos, ex_id in enumerate(example_ids):
        b1 = b1_by_id[ex_id]
        b4 = b4_by_id[ex_id]
        per_agent_claim = {a: phase4_by_agent[a][ex_id]["claim"] for a in agent_ids}
        per_agent_correct = {a: phase4_by_agent[a][ex_id]["correct"] for a in agent_ids}

        winning_cluster = b4["winning_cluster"]
        cluster_weights = b4["cluster_weights"]
        winner_w, runner_up_key, margin = cluster_margin(cluster_weights, winning_cluster)
        runner_up_w = cluster_weights.get(runner_up_key) if runner_up_key else None

        b4_differed_from_b1 = winning_cluster != b1["winning_cluster"]
        n_active = len(b4["active_agents"])
        n_winners = len(winning_cluster or [])
        is_minority_truth = (
            b4["decision_type"] == "weighted_decision" and n_winners < (n_active - n_winners)
        )
        is_tie_no_decision = b4["decision_type"] in ("tie_no_decision", "all_abstained")
        qwen_correct = per_agent_correct[strongest_agent]
        qwen_overridden = bool(
            qwen_correct and not b4["correct"] and strongest_agent not in (winning_cluster or [])
        )
        qwen_rescued = bool((not qwen_correct) and b4["correct"])

        records.append({
            "sequence_position": pos, "example_id": ex_id,
            "b1_decision": b1["b1_claim"], "b4_decision": b4["b4_claim"],
            "gold_answers": b4["gold_answers"],
            "b1_correct": b1["correct"], "b4_correct": b4["correct"],
            "agent_claims": per_agent_claim, "per_agent_correct": per_agent_correct,
            "trust_before": b4["trust_before"], "trust_after": b4["trust_after"],
            "winning_cluster": winning_cluster, "runner_up_cluster": runner_up_key,
            "winner_weight": winner_w, "runner_up_weight": runner_up_w,
            "decision_margin": margin, "margin_bucket": margin_bucket(margin),
            "decision_type": b4["decision_type"],
            "b4_differed_from_b1": b4_differed_from_b1,
            "b4_corrected_b1": bool((not b1["correct"]) and b4["correct"]),
            "b4_made_b1_worse": bool(b1["correct"] and not b4["correct"]),
            "qwen_correct": qwen_correct, "qwen_overridden": qwen_overridden, "qwen_rescued": qwen_rescued,
            "is_minority_truth": is_minority_truth, "is_tie_no_decision": is_tie_no_decision,
        })
    return records


def gain_loss_decomposition(records: list[dict]) -> dict:
    n = len(records)
    a_rescues = sum(1 for r in records if r["b4_correct"] and not r["b1_correct"])
    b_regressions = sum(1 for r in records if not r["b4_correct"] and r["b1_correct"])
    c_both_correct = sum(1 for r in records if r["b4_correct"] and r["b1_correct"])
    d_both_wrong = sum(1 for r in records if not r["b4_correct"] and not r["b1_correct"])
    assert a_rescues + b_regressions + c_both_correct + d_both_wrong == n

    b1_accuracy = sum(r["b1_correct"] for r in records) / n
    b4_accuracy = sum(r["b4_correct"] for r in records) / n
    identity_check = b1_accuracy + (a_rescues - b_regressions) / n
    assert abs(identity_check - b4_accuracy) < 1e-9

    return {
        "n": n, "b1_accuracy": b1_accuracy, "b4_accuracy": b4_accuracy,
        "a_rescues_b4_correct_b1_wrong": a_rescues,
        "b_regressions_b4_wrong_b1_correct": b_regressions,
        "c_both_correct": c_both_correct, "d_both_wrong": d_both_wrong,
        "net_gain": a_rescues - b_regressions,
        "net_gain_as_accuracy_points": (a_rescues - b_regressions) / n,
        "identity_holds": abs(identity_check - b4_accuracy) < 1e-9,
        "points_from_rescues": a_rescues / n, "points_lost_to_regressions": b_regressions / n,
        "rescue_examples": [r["example_id"] for r in records if r["b4_correct"] and not r["b1_correct"]],
        "regression_examples": [r["example_id"] for r in records if not r["b4_correct"] and r["b1_correct"]],
    }


def agent_correctness_distribution(records: list[dict], agent_ids: list[str] = AGENT_IDS) -> dict:
    n = len(records)
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for r in records:
        n_correct = sum(r["per_agent_correct"][a] for a in agent_ids)
        counts[n_correct] += 1
    return {
        "n": n,
        "n_exactly_0_correct": counts[0], "n_exactly_1_correct": counts[1],
        "n_exactly_2_correct": counts[2], "n_exactly_3_correct": counts[3],
        "fraction_exactly_0_correct": counts[0] / n, "fraction_exactly_1_correct": counts[1] / n,
        "fraction_exactly_2_correct": counts[2] / n, "fraction_exactly_3_correct": counts[3] / n,
    }


def trust_trajectory_analysis(records: list[dict], agent_ids: list[str] = AGENT_IDS) -> dict:
    result = {}
    for a in agent_ids:
        trust_traj = [r["trust_after"][a] for r in records]
        correct_traj = [r["per_agent_correct"][a] for r in records]
        n = len(records)
        cumulative_acc_traj = []
        running_correct = 0
        for i, c in enumerate(correct_traj, 1):
            running_correct += c
            cumulative_acc_traj.append(running_correct / i)
        trust_error_traj = [abs(t - c) for t, c in zip(trust_traj, cumulative_acc_traj)]

        final_trust = trust_traj[-1]
        empirical_accuracy = sum(correct_traj) / n
        checkpoints = {}
        for k in [10, 25, 50, 100, 150, 200, n]:
            if k <= n:
                checkpoints[f"trust_at_{k}"] = trust_traj[k - 1]
                checkpoints[f"trust_error_at_{k}"] = trust_error_traj[k - 1]

        result[a] = {
            "initial_trust": 0.5, "final_trust": final_trust,
            "empirical_accuracy": empirical_accuracy,
            "final_trust_minus_empirical_accuracy": final_trust - empirical_accuracy,
            "mean_trust_error": statistics.mean(trust_error_traj),
            "max_trust_error": max(trust_error_traj),
            "checkpoints": checkpoints,
            "trust_trajectory": trust_traj, "cumulative_accuracy_trajectory": cumulative_acc_traj,
        }

    final_trust_order = sorted(agent_ids, key=lambda a: result[a]["final_trust"], reverse=True)
    empirical_order = sorted(agent_ids, key=lambda a: result[a]["empirical_accuracy"], reverse=True)
    result["_final_trust_order"] = final_trust_order
    result["_empirical_accuracy_order"] = empirical_order
    result["_orderings_match"] = final_trust_order == empirical_order

    # Trust-lock diagnostic on the real sequence -- trailing-window
    # empirical accuracy vs. cumulative trust, same window=50 methodology
    # already used in Phase 9's frozen summary (recomputed here, not
    # redefined, purely descriptive).
    window = 50
    n = len(records)
    lock = {a: [] for a in agent_ids}
    for a in agent_ids:
        for i in range(window, n, 25):
            recent = [records[j]["per_agent_correct"][a] for j in range(i - window, i)]
            recent_acc = sum(recent) / window
            cumulative_trust = records[i - 1]["trust_after"][a]
            lock[a].append({"position": i, "trailing_50_accuracy": recent_acc,
                             "cumulative_trust": cumulative_trust, "gap": cumulative_trust - recent_acc})
    result["_trust_lock_diagnostic"] = lock
    result["_trust_lock_max_gap"] = {a: max((abs(d["gap"]) for d in lock[a]), default=0.0) for a in agent_ids}
    return result


def decision_margin_analysis(records: list[dict]) -> dict:
    margins = [r["decision_margin"] for r in records if r["decision_margin"] is not None]
    if not margins:
        return {"n_with_margin": 0}

    buckets = {}
    for name, lo, hi in MARGIN_BUCKETS:
        in_bucket = [r for r in records if r["margin_bucket"] == name]
        n_b = len(in_bucket)
        n_correct = sum(r["b4_correct"] for r in in_bucket)
        buckets[name] = {
            "range": f"[{lo}, {hi})", "n": n_b,
            "accuracy": (n_correct / n_b) if n_b else None,
            "error_rate": (1 - n_correct / n_b) if n_b else None,
        }

    overall_accuracy = sum(r["b4_correct"] for r in records) / len(records)
    return {
        "n_with_margin": len(margins),
        "min_margin": min(margins), "median_margin": statistics.median(margins),
        "mean_margin": statistics.mean(margins), "max_margin": max(margins),
        "buckets": buckets,
        "overall_accuracy_for_comparison": overall_accuracy,
        "errors_concentrated_at_low_margin": (
            buckets["very_small"]["error_rate"] is not None
            and buckets["large"]["error_rate"] is not None
            and buckets["very_small"]["error_rate"] > buckets["large"]["error_rate"]
        ),
    }


def qwen_analysis(records: list[dict], strongest_agent: str = STRONGEST_AGENT) -> dict:
    n = len(records)
    qc_bc = sum(1 for r in records if r["qwen_correct"] and r["b4_correct"])
    qc_bw = sum(1 for r in records if r["qwen_correct"] and not r["b4_correct"])
    qw_bc = sum(1 for r in records if not r["qwen_correct"] and r["b4_correct"])
    qw_bw = sum(1 for r in records if not r["qwen_correct"] and not r["b4_correct"])
    assert qc_bc + qc_bw + qw_bc + qw_bw == n

    n_overridden = sum(r["qwen_overridden"] for r in records)
    n_rescued = sum(r["qwen_rescued"] for r in records)
    return {
        "n": n, "strongest_agent": strongest_agent,
        "qwen_correct_b4_correct": qc_bc, "qwen_correct_b4_wrong": qc_bw,
        "qwen_wrong_b4_correct": qw_bc, "qwen_wrong_b4_wrong": qw_bw,
        "n_qwen_correct_overridden": n_overridden, "n_qwen_wrong_rescued": n_rescued,
        "qwen_accuracy": (qc_bc + qc_bw) / n,
        "net_qwen_effect": n_rescued - n_overridden,
    }


def minority_truth_analysis(records: list[dict], agent_ids: list[str] = AGENT_IDS) -> dict:
    minority = [r for r in records if r["is_minority_truth"]]
    n_minority = len(minority)
    b1_correct_on_minority = sum(r["b1_correct"] for r in minority)
    b4_correct_on_minority = sum(r["b4_correct"] for r in minority)
    per_agent_acc_on_minority = {
        a: (sum(r["per_agent_correct"][a] for r in minority) / n_minority) if n_minority else None
        for a in agent_ids
    }
    return {
        "n_minority_truth_cases": n_minority,
        "b1_accuracy_on_minority": (b1_correct_on_minority / n_minority) if n_minority else None,
        "b4_accuracy_on_minority": (b4_correct_on_minority / n_minority) if n_minority else None,
        "individual_accuracy_on_minority": per_agent_acc_on_minority,
        "example_ids": [r["example_id"] for r in minority],
    }
