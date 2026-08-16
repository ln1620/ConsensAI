"""Phase 16 -- consensai.analysis.b4_final_analysis is pure/descriptive:
tests use small hand-built B1/B4/Phase4-style fixtures rather than the
real 250-example logs, so failures pinpoint the analysis logic itself."""
from __future__ import annotations

from consensai.analysis.b4_final_analysis import (
    agent_correctness_distribution,
    build_full_diagnostic,
    cluster_margin,
    decision_margin_analysis,
    gain_loss_decomposition,
    margin_bucket,
    minority_truth_analysis,
    qwen_analysis,
    trust_trajectory_analysis,
)

AGENTS = ["agent_a", "agent_b", "agent_c"]


def make_b1(ex_id, claim, correct, winning_cluster):
    return {"example_id": ex_id, "b1_claim": claim, "correct": correct, "winning_cluster": winning_cluster}


def make_b4(ex_id, claim, correct, winning_cluster, cluster_weights, decision_type,
            trust_before, trust_after, active_agents, gold_answers=None):
    return {
        "example_id": ex_id, "b4_claim": claim, "correct": correct,
        "winning_cluster": winning_cluster, "cluster_weights": cluster_weights,
        "decision_type": decision_type, "trust_before": trust_before, "trust_after": trust_after,
        "active_agents": active_agents, "gold_answers": gold_answers or ["gold"],
    }


def make_phase4(ex_id, claim, correct):
    return {"example_id": ex_id, "claim": claim, "correct": correct}


# --- cluster_margin / margin_bucket ---

def test_cluster_margin_basic():
    weights = {"agent_a": 0.7, "agent_b,agent_c": 0.4}
    w, runner_up, margin = cluster_margin(weights, ["agent_a"])
    assert w == 0.7 and runner_up == "agent_b,agent_c" and abs(margin - 0.3) < 1e-9


def test_cluster_margin_none_when_single_cluster():
    weights = {"agent_a,agent_b,agent_c": 1.5}
    w, runner_up, margin = cluster_margin(weights, ["agent_a", "agent_b", "agent_c"])
    assert margin is None


def test_cluster_margin_none_when_no_winner():
    w, runner_up, margin = cluster_margin({}, None)
    assert (w, runner_up, margin) == (None, None, None)


def test_margin_bucket_boundaries():
    assert margin_bucket(0.0) == "very_small"
    assert margin_bucket(0.09) == "very_small"
    assert margin_bucket(0.1) == "small"
    assert margin_bucket(0.29) == "small"
    assert margin_bucket(0.3) == "medium"
    assert margin_bucket(0.59) == "medium"
    assert margin_bucket(0.6) == "large"
    assert margin_bucket(5.0) == "large"
    assert margin_bucket(None) is None


# --- build_full_diagnostic + downstream analyses on a small synthetic fixture ---

def _fixture():
    ids = ["ex1", "ex2", "ex3", "ex4"]
    b1_by_id = {
        "ex1": make_b1("ex1", "X", True, ["agent_a", "agent_b", "agent_c"]),
        "ex2": make_b1("ex2", "Y", False, ["agent_a"]),
        "ex3": make_b1("ex3", "Z", True, ["agent_b"]),
        "ex4": make_b1("ex4", "W", False, ["agent_c"]),
    }
    b4_by_id = {
        # unanimous, correct both
        "ex1": make_b4("ex1", "X", True, ["agent_a", "agent_b", "agent_c"],
                        {"agent_a,agent_b,agent_c": 1.5}, "unanimous",
                        {"agent_a": 0.5, "agent_b": 0.5, "agent_c": 0.5},
                        {"agent_a": 0.6, "agent_b": 0.6, "agent_c": 0.4},
                        ["agent_a", "agent_b", "agent_c"]),
        # B4 rescues: B1 wrong, B4 correct, minority cluster (1 vs 2) wins on trust
        "ex2": make_b4("ex2", "Y2", True, ["agent_b"],
                        {"agent_b": 0.9, "agent_a,agent_c": 0.6}, "weighted_decision",
                        {"agent_a": 0.3, "agent_b": 0.9, "agent_c": 0.3},
                        {"agent_a": 0.3, "agent_b": 0.9, "agent_c": 0.3},
                        ["agent_a", "agent_b", "agent_c"]),
        # B4 regresses: B1 correct, B4 wrong (small margin) -- Qwen was correct and overridden
        "ex3": make_b4("ex3", "Z2", False, ["agent_a", "agent_c"],
                        {"agent_a,agent_c": 0.51, "agent_b": 0.5}, "weighted_decision",
                        {"agent_a": 0.26, "agent_b": 0.5, "agent_c": 0.25},
                        {"agent_a": 0.26, "agent_b": 0.5, "agent_c": 0.25},
                        ["agent_a", "agent_b", "agent_c"]),
        # both wrong, tie
        "ex4": make_b4("ex4", "", False, None, {"agent_a": 0.4, "agent_b": 0.4}, "tie_no_decision",
                        {"agent_a": 0.4, "agent_b": 0.4, "agent_c": 0.4},
                        {"agent_a": 0.4, "agent_b": 0.4, "agent_c": 0.4},
                        ["agent_a", "agent_b"]),
    }
    phase4_by_agent = {
        "agent_a": {"ex1": make_phase4("ex1", "X", True), "ex2": make_phase4("ex2", "Y2a", False),
                    "ex3": make_phase4("ex3", "Z2", True), "ex4": make_phase4("ex4", "W", False)},
        "agent_b": {"ex1": make_phase4("ex1", "X", True), "ex2": make_phase4("ex2", "Y2", True),
                    "ex3": make_phase4("ex3", "Z", True), "ex4": make_phase4("ex4", "W2", False)},
        "agent_c": {"ex1": make_phase4("ex1", "X", True), "ex2": make_phase4("ex2", "Y2c", False),
                    "ex3": make_phase4("ex3", "Z2", True), "ex4": make_phase4("ex4", "W3", False)},
    }
    return ids, b1_by_id, b4_by_id, phase4_by_agent


def test_build_full_diagnostic_flags():
    ids, b1_by_id, b4_by_id, phase4 = _fixture()
    records = build_full_diagnostic(ids, b1_by_id, b4_by_id, phase4)
    by_id = {r["example_id"]: r for r in records}

    assert by_id["ex2"]["b4_corrected_b1"] is True
    assert by_id["ex2"]["b4_made_b1_worse"] is False
    assert by_id["ex3"]["b4_made_b1_worse"] is True
    assert by_id["ex3"]["b4_corrected_b1"] is False
    assert by_id["ex1"]["b4_differed_from_b1"] is False
    assert by_id["ex2"]["b4_differed_from_b1"] is True
    assert by_id["ex4"]["is_tie_no_decision"] is True

    # ex3: agent_b (Qwen) correct, B4 wrong, agent_b not in winning cluster -> overridden
    assert by_id["ex3"]["qwen_correct"] is True
    assert by_id["ex3"]["qwen_overridden"] is True
    # ex2: agent_b correct AND in winning cluster AND b4 correct -> not overridden, not "rescued" (qwen was right)
    assert by_id["ex2"]["qwen_overridden"] is False
    assert by_id["ex2"]["qwen_rescued"] is False

    # ex2: minority truth -- winning cluster (1 agent) smaller than the rest (2 agents), weighted_decision
    assert by_id["ex2"]["is_minority_truth"] is True
    assert by_id["ex1"]["is_minority_truth"] is False  # unanimous, not weighted_decision


def test_gain_loss_decomposition_identity_and_counts():
    ids, b1_by_id, b4_by_id, phase4 = _fixture()
    records = build_full_diagnostic(ids, b1_by_id, b4_by_id, phase4)
    d = gain_loss_decomposition(records)
    assert d["a_rescues_b4_correct_b1_wrong"] == 1  # ex2
    assert d["b_regressions_b4_wrong_b1_correct"] == 1  # ex3
    assert d["c_both_correct"] == 1  # ex1
    assert d["d_both_wrong"] == 1  # ex4
    assert d["identity_holds"] is True
    assert d["rescue_examples"] == ["ex2"]
    assert d["regression_examples"] == ["ex3"]


def test_agent_correctness_distribution_counts():
    ids, b1_by_id, b4_by_id, phase4 = _fixture()
    records = build_full_diagnostic(ids, b1_by_id, b4_by_id, phase4)
    d = agent_correctness_distribution(records)
    # ex1: 3 correct, ex2: 1 correct (agent_b only), ex3: 3 correct, ex4: 0 correct
    assert d["n_exactly_3_correct"] == 2
    assert d["n_exactly_1_correct"] == 1
    assert d["n_exactly_0_correct"] == 1
    assert d["n_exactly_2_correct"] == 0
    assert d["n_exactly_0_correct"] + d["n_exactly_1_correct"] + d["n_exactly_2_correct"] + d["n_exactly_3_correct"] == 4


def test_trust_trajectory_analysis_basic_shape():
    ids, b1_by_id, b4_by_id, phase4 = _fixture()
    records = build_full_diagnostic(ids, b1_by_id, b4_by_id, phase4)
    result = trust_trajectory_analysis(records)
    for a in AGENTS:
        assert result[a]["initial_trust"] == 0.5
        assert len(result[a]["trust_trajectory"]) == 4
        assert len(result[a]["cumulative_accuracy_trajectory"]) == 4
        assert result[a]["final_trust"] == result[a]["trust_trajectory"][-1]
    assert "_final_trust_order" in result and "_empirical_accuracy_order" in result
    assert isinstance(result["_orderings_match"], bool)
    assert "_trust_lock_max_gap" in result


def test_decision_margin_analysis_buckets_and_accuracy():
    ids, b1_by_id, b4_by_id, phase4 = _fixture()
    records = build_full_diagnostic(ids, b1_by_id, b4_by_id, phase4)
    d = decision_margin_analysis(records)
    # ex2 margin = 0.9-0.6=0.3 (medium), ex3 margin = 0.51-0.5=0.01 (very_small); ex1/ex4 have no margin
    assert d["n_with_margin"] == 2
    assert d["buckets"]["very_small"]["n"] == 1
    assert d["buckets"]["medium"]["n"] == 1
    assert d["buckets"]["very_small"]["accuracy"] == 0.0  # ex3 is wrong
    assert d["buckets"]["medium"]["accuracy"] == 1.0  # ex2 is correct


def test_qwen_analysis_confusion_and_counts():
    ids, b1_by_id, b4_by_id, phase4 = _fixture()
    records = build_full_diagnostic(ids, b1_by_id, b4_by_id, phase4)
    d = qwen_analysis(records)
    assert d["qwen_correct_b4_correct"] + d["qwen_correct_b4_wrong"] + \
        d["qwen_wrong_b4_correct"] + d["qwen_wrong_b4_wrong"] == 4
    assert d["n_qwen_correct_overridden"] == 1  # ex3
    assert d["n_qwen_wrong_rescued"] == 0  # agent_b wrong only on ex4, and b4 is wrong there too


def test_minority_truth_analysis_matches_definition():
    ids, b1_by_id, b4_by_id, phase4 = _fixture()
    records = build_full_diagnostic(ids, b1_by_id, b4_by_id, phase4)
    d = minority_truth_analysis(records)
    assert d["n_minority_truth_cases"] == 1
    assert d["example_ids"] == ["ex2"]
    assert d["b4_accuracy_on_minority"] == 1.0
    assert d["b1_accuracy_on_minority"] == 0.0
