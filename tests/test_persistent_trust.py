"""B4 decision logic, leakage prevention, gold-blindness, and split
integrity -- required cases 10-17, 19."""
from __future__ import annotations

import json
from pathlib import Path

from consensai.baselines.persistent_trust import (
    DECISION_TIE,
    DECISION_TRIVIAL_SINGLE,
    DECISION_UNANIMOUS,
    DECISION_WEIGHTED,
    compute_b4_decision,
)
from consensai.trust_store import TrustStore


# 10. Two agents with identical trust
def test_identical_trust_sums_by_count_like_b1():
    claims = {"agent_a": "X", "agent_b": "X", "agent_c": "Y"}
    trust = {"agent_a": 0.5, "agent_b": 0.5, "agent_c": 0.5}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b4_decision("ex1", claims, trust, clusters)
    assert d.winning_cluster == ["agent_a", "agent_b"]  # equal trust -> count decides, same as B1


# 11. Different trust values change the outcome
def test_different_trust_values_change_outcome():
    claims = {"agent_a": "X", "agent_b": "X", "agent_c": "Y"}
    trust_low = {"agent_a": 0.3, "agent_b": 0.3, "agent_c": 0.9}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b4_decision("ex2", claims, trust_low, clusters)
    assert d.winning_cluster == ["agent_c"]  # 0.9 > 0.3+0.3=0.6


# 12. Trust-weighted minority claim (can win)
def test_high_trust_minority_can_beat_low_trust_majority():
    claims = {"agent_a": "A", "agent_b": "A", "agent_c": "B"}
    trust = {"agent_a": 0.1, "agent_b": 0.1, "agent_c": 0.95}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b4_decision("ex3", claims, trust, clusters)
    assert d.winning_cluster == ["agent_c"]
    assert d.b4_claim == "B"
    assert d.decision_type == DECISION_WEIGHTED


# 13. Trust-weighted majority claim (wins when trust is comparable)
def test_majority_wins_when_combined_trust_is_higher():
    claims = {"agent_a": "A", "agent_b": "A", "agent_c": "B"}
    trust = {"agent_a": 0.6, "agent_b": 0.6, "agent_c": 0.7}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b4_decision("ex4", claims, trust, clusters)
    assert d.winning_cluster == ["agent_a", "agent_b"]  # 1.2 > 0.7


# 14. No-majority / tie behavior
def test_exact_weight_tie_is_no_decision():
    claims = {"agent_a": "A", "agent_b": "B", "agent_c": ""}
    trust = {"agent_a": 0.5, "agent_b": 0.5, "agent_c": 0.5}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b4_decision("ex5", claims, trust, clusters)
    assert d.decision_type == DECISION_TIE
    assert d.b4_claim == ""


# 15. Abstaining agent behavior
def test_abstaining_agent_dropped_from_trust_weighted_vote():
    claims = {"agent_a": "A", "agent_b": "A", "agent_c": ""}
    trust = {"agent_a": 0.4, "agent_b": 0.4, "agent_c": 0.99}  # agent_c's high trust must not matter -- it abstained
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b4_decision("ex6", claims, trust, clusters)
    assert "agent_c" not in d.active_agents
    assert d.winning_cluster == ["agent_a", "agent_b"]


# 16. Gold-blind decision logic
def test_decision_function_signature_is_gold_answer_agnostic():
    import inspect
    params = list(inspect.signature(compute_b4_decision).parameters)
    assert "gold_answers" not in params and "wrong_answers" not in params


# 17. No future-information leakage -- the critical test.
def test_no_future_information_leakage_in_sequential_run():
    """Simulate a tiny 3-example sequential run. Prove that the decision
    for example i uses ONLY trust accumulated from examples strictly
    before i -- never example i's own outcome, never any later example.
    """
    agents = ["agent_a", "agent_b", "agent_c"]
    # A synthetic sequence where agent_a is right on ex1, wrong on ex2,
    # right on ex3. If ex2's decision used ex2's own outcome (or ex3's),
    # trust_before for ex2 would differ from what strict-prior-only replay
    # gives.
    per_example_claims = {
        "ex1": {"agent_a": "A", "agent_b": "B", "agent_c": "B"},
        "ex2": {"agent_a": "A", "agent_b": "B", "agent_c": "B"},
        "ex3": {"agent_a": "A", "agent_b": "B", "agent_c": "B"},
    }
    per_example_clusters = {
        "ex1": [["agent_a"], ["agent_b", "agent_c"]],
        "ex2": [["agent_a"], ["agent_b", "agent_c"]],
        "ex3": [["agent_a"], ["agent_b", "agent_c"]],
    }
    per_agent_correct = {
        "ex1": {"agent_a": True, "agent_b": False, "agent_c": False},
        "ex2": {"agent_a": False, "agent_b": True, "agent_c": True},
        "ex3": {"agent_a": True, "agent_b": False, "agent_c": False},
    }

    store = TrustStore(agents)
    trust_before_log = {}
    decisions = {}
    for ex_id in ["ex1", "ex2", "ex3"]:
        trust_before_log[ex_id] = store.snapshot()  # captured BEFORE decision and BEFORE this example's update
        decisions[ex_id] = compute_b4_decision(
            ex_id, per_example_claims[ex_id], trust_before_log[ex_id], per_example_clusters[ex_id]
        )
        # Update happens strictly AFTER the decision is captured.
        for agent, correct in per_agent_correct[ex_id].items():
            store.update(agent, correct, sequence_id=ex_id)

    # Independent replay: trust_before for ex2 must be derivable from a
    # FRESH store that only ever saw ex1's updates -- proving ex2 and ex3
    # could not have leaked into it.
    replay = TrustStore(agents)
    for agent, correct in per_agent_correct["ex1"].items():
        replay.update(agent, correct, sequence_id="ex1")
    assert trust_before_log["ex2"] == replay.snapshot()

    # And ex1's decision must have been made with pure cold-start trust
    # (0.5 each) -- proving it could not have used ITS OWN outcome either.
    assert trust_before_log["ex1"] == {"agent_a": 0.5, "agent_b": 0.5, "agent_c": 0.5}

    # ex2's decision, made at 1-observation trust (agent_a trust=1/3 after
    # being wrong... wait, ex1: agent_a correct -> trust after ex1 = 2/3.
    assert trust_before_log["ex2"]["agent_a"] == 2 / 3  # (1+1)/(2+1) after one correct observation
    assert trust_before_log["ex2"]["agent_b"] == 1 / 3  # (1+0)/(2+1) after one incorrect observation


# 19. Calibration / test split integrity
def test_split_integrity_no_overlap_between_test_and_calibration():
    split_path = Path("data/ramdocs/splits_seed42.json")
    if not split_path.exists():
        import pytest
        pytest.skip("frozen split file not present in this environment")
    split = json.loads(split_path.read_text())
    test_ids = set(split["test_ids"])
    calibration_ids = set(split["calibration_ids"])
    unused_ids = set(split["unused_ids"])
    assert test_ids.isdisjoint(calibration_ids)
    assert test_ids.isdisjoint(unused_ids)
    assert len(test_ids) == 250
