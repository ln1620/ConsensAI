"""Covers weighting, ties, abstentions, equivalent claims, contradictions,
and the confidence-can-outweigh-count property that distinguishes B2 from
B1 -- required by Phase 7."""
from __future__ import annotations

from consensai.baselines.confidence_weighted import (
    DECISION_ALL_ABSTAINED,
    DECISION_TIE,
    DECISION_TRIVIAL_SINGLE,
    DECISION_UNANIMOUS,
    DECISION_WEIGHTED,
    compute_b2_decision,
)


# Weighting: a single very confident agent can outweigh two low-confidence
# agents combined -- this is exactly the property that distinguishes B2
# from B1's pure count, and must be demonstrably real, not assumed.
def test_high_confidence_single_agent_can_outweigh_low_confidence_pair():
    claims = {"agent_a": "X", "agent_b": "X", "agent_c": "Y"}
    confidences = {"agent_a": 1, "agent_b": 1, "agent_c": 10}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b2_decision("ex1", claims, confidences, clusters)
    assert d.decision_type == DECISION_WEIGHTED
    assert d.winning_cluster == ["agent_c"]
    assert d.b2_claim == "Y"


# ...but when the majority's combined confidence is still higher, count
# effectively wins anyway -- the mechanism should behave like B1 in the
# "normal" regime, not just in engineered edge cases.
def test_majority_still_wins_when_its_combined_confidence_is_higher():
    claims = {"agent_a": "X", "agent_b": "X", "agent_c": "Y"}
    confidences = {"agent_a": 8, "agent_b": 7, "agent_c": 9}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b2_decision("ex2", claims, confidences, clusters)
    assert d.winning_cluster == ["agent_a", "agent_b"]
    assert d.b2_claim == "X"


# Ties in total weight -> explicit no-decision, not a silent tiebreak.
def test_exact_weight_tie_is_no_decision():
    claims = {"agent_a": "X", "agent_b": "Y", "agent_c": ""}
    confidences = {"agent_a": 5, "agent_b": 5, "agent_c": 0}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b2_decision("ex3", claims, confidences, clusters)
    assert d.decision_type == DECISION_TIE
    assert d.b2_claim == ""
    assert d.winning_cluster is None


# Abstentions: dropped from the vote entirely, same convention as B1.
def test_abstaining_agent_dropped_from_weighting():
    claims = {"agent_a": "X", "agent_b": "Y", "agent_c": ""}
    confidences = {"agent_a": 6, "agent_b": 3, "agent_c": 9}  # agent_c's high confidence must not matter
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b2_decision("ex4", claims, confidences, clusters)
    assert "agent_c" not in d.active_agents
    assert d.winning_cluster == ["agent_a"]
    assert d.b2_claim == "X"


def test_all_abstained():
    claims = {"agent_a": "", "agent_b": " ", "agent_c": ""}
    confidences = {"agent_a": 5, "agent_b": 5, "agent_c": 5}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b2_decision("ex5", claims, confidences, clusters)
    assert d.decision_type == DECISION_ALL_ABSTAINED
    assert d.n_active == 0


def test_single_active_agent_is_trivial():
    claims = {"agent_a": "X", "agent_b": "", "agent_c": ""}
    confidences = {"agent_a": 3, "agent_b": 0, "agent_c": 0}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b2_decision("ex6", claims, confidences, clusters)
    assert d.decision_type == DECISION_TRIVIAL_SINGLE
    assert d.b2_claim == "X"


# Equivalent claims (unanimous cluster from Phase 5): representative picked
# by highest confidence within the cluster, not the fixed agent order.
def test_unanimous_cluster_representative_is_highest_confidence_member():
    claims = {"agent_a": "College Football", "agent_b": "football", "agent_c": "college football"}
    confidences = {"agent_a": 4, "agent_b": 9, "agent_c": 5}
    clusters = [["agent_a", "agent_b", "agent_c"]]
    d = compute_b2_decision("ex7", claims, confidences, clusters)
    assert d.decision_type == DECISION_UNANIMOUS
    assert d.representative_agent == "agent_b"
    assert d.b2_claim == "football"


def test_representative_tie_within_cluster_falls_back_to_fixed_priority_order():
    claims = {"agent_a": "College Football", "agent_c": "college football"}
    confidences = {"agent_a": 7, "agent_c": 7}
    clusters = [["agent_a", "agent_c"]]
    d = compute_b2_decision("ex8", claims, confidences, clusters)
    assert d.representative_agent == "agent_a"  # agent_a outranks agent_c when tied


# Contradictions / unrelated: same structural handling as B1 -- Phase 5
# never merges these, so they're just non-winning singleton clusters here.
def test_contradiction_pair_never_merges_just_competes_on_weight():
    claims = {"agent_a": "4,411", "agent_b": "17,289", "agent_c": "4,411"}
    confidences = {"agent_a": 9, "agent_b": 9, "agent_c": 9}
    clusters = [["agent_a", "agent_c"], ["agent_b"]]  # Phase-5-style precomputed clusters
    d = compute_b2_decision("ex9", claims, confidences, clusters)
    assert d.winning_cluster == ["agent_a", "agent_c"]
    assert d.b2_claim == "4,411"


# Gold-blind by construction, same guarantee as B1.
def test_decision_function_is_gold_answer_agnostic_by_construction():
    import inspect
    params = list(inspect.signature(compute_b2_decision).parameters)
    assert "gold_answers" not in params and "wrong_answers" not in params
