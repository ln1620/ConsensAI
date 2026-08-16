"""Covers every edge case RESEARCH_PLAN.md/Phase 6 required to be explicitly
defined and tested, not silently invented."""
from __future__ import annotations

from consensai.baselines.majority_vote import (
    MAJORITY_ALL_ABSTAINED,
    MAJORITY_CLEAR,
    MAJORITY_NONE,
    MAJORITY_TRIVIAL_SINGLE,
    MAJORITY_UNANIMOUS,
    compute_b1_decision,
)


# 1. All three agents agree
def test_unanimous_agreement():
    claims = {"agent_a": "Film", "agent_b": "Film", "agent_c": "Film"}
    clusters = [["agent_a", "agent_b", "agent_c"]]
    d = compute_b1_decision("ex1", claims, clusters)
    assert d.majority_type == MAJORITY_UNANIMOUS
    assert d.b1_claim == "Film"
    assert set(d.winning_cluster) == {"agent_a", "agent_b", "agent_c"}


# 2. Two agents support one claim, one supports another
def test_two_versus_one_majority():
    claims = {"agent_a": "College Football", "agent_b": "football", "agent_c": "Ronald Powell"}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex2", claims, clusters)
    assert d.majority_type == MAJORITY_CLEAR
    assert set(d.winning_cluster) == {"agent_a", "agent_b"}
    assert d.b1_claim == "College Football"  # agent_a wins the fixed priority tiebreak over agent_b


def test_two_versus_one_majority_representative_uses_priority_order_not_first_seen():
    # agent_c and agent_b form the majority (agent_a is the odd one out) --
    # representative must be agent_b (higher priority than agent_c), not
    # whichever happens to appear first in the cluster list.
    claims = {"agent_a": "Ronald Powell", "agent_b": "football", "agent_c": "College Football"}
    clusters = [["agent_c", "agent_b"], ["agent_a"]]
    d = compute_b1_decision("ex2b", claims, clusters)
    assert d.b1_claim == "football"


# 3. All three agents produce different claims
def test_three_way_disagreement_is_no_majority():
    claims = {"agent_a": "Whig", "agent_b": "Republican", "agent_c": "Democratic Party"}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex3", claims, clusters)
    assert d.majority_type == MAJORITY_NONE
    assert d.b1_claim == ""
    assert d.winning_cluster is None


# 4. Abstentions / empty claims
def test_one_abstention_other_two_agree_still_majority():
    claims = {"agent_a": "Paris", "agent_b": "Paris", "agent_c": ""}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex4a", claims, clusters)
    assert d.n_active == 2
    assert d.majority_type == MAJORITY_UNANIMOUS  # unanimous among the 2 ACTIVE agents
    assert d.b1_claim == "Paris"
    assert "agent_c" not in d.active_agents


def test_one_abstention_other_two_disagree_no_majority():
    claims = {"agent_a": "Paris", "agent_b": "London", "agent_c": "   "}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex4b", claims, clusters)
    assert d.n_active == 2
    assert d.majority_type == MAJORITY_NONE
    assert d.b1_claim == ""


def test_two_abstentions_one_active_is_trivial_single():
    claims = {"agent_a": "Paris", "agent_b": "", "agent_c": ""}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex4c", claims, clusters)
    assert d.n_active == 1
    assert d.majority_type == MAJORITY_TRIVIAL_SINGLE
    assert d.b1_claim == "Paris"


def test_all_three_abstain():
    claims = {"agent_a": "", "agent_b": "  ", "agent_c": ""}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex4d", claims, clusters)
    assert d.n_active == 0
    assert d.majority_type == MAJORITY_ALL_ABSTAINED
    assert d.b1_claim == ""
    assert d.active_agents == []


# 5. partial_entailment claims -- Phase 5 never unions on partial_entailment,
# so from B1's perspective this is indistinguishable from any other
# non-equivalent pair: each stays its own singleton cluster.
def test_partial_entailment_pair_does_not_count_as_agreement():
    # e.g. "Customer demand decreased." / "The company lost customers." --
    # Phase 5 classifies this as partial_entailment, NOT equivalent, so
    # the clusters Phase 5 hands to B1 already reflect that as singletons.
    claims = {
        "agent_a": "Customer demand decreased.",
        "agent_b": "The company lost customers.",
        "agent_c": "Supply-chain problems caused the decline.",
    }
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex5", claims, clusters)
    assert d.majority_type == MAJORITY_NONE


# 6. No clear majority (general case, distinct from the 3-way-disagreement
# example above -- this is the 2-active-agents tie case)
def test_two_active_agents_disagree_is_no_majority():
    claims = {"agent_a": "A", "agent_b": "B", "agent_c": ""}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b1_decision("ex6", claims, clusters)
    assert d.majority_type == MAJORITY_NONE
    assert d.n_active == 2


# 7. Phase 5 marks claims unrelated -- same structural handling as
# contradiction/partial_entailment: no union, singleton clusters.
def test_unrelated_claims_do_not_count_as_agreement():
    claims = {"agent_a": "Documentary", "agent_b": "Short film", "agent_c": "Film"}
    # Phase 5 real output for this triple (ramdocs_0027): a<->c unrelated,
    # b<->c equivalent (lexical), a<->b contradiction -- clusters = [[a],[b,c]]
    clusters = [["agent_a"], ["agent_b", "agent_c"]]
    d = compute_b1_decision("ex7", claims, clusters)
    assert d.majority_type == MAJORITY_CLEAR
    assert set(d.winning_cluster) == {"agent_b", "agent_c"}
    assert d.b1_claim == "Short film"  # agent_b outranks agent_c


# 8. Multiple valid gold answers under RAMDocs' ambiguity structure is an
# EVALUATION concern, not a decision-rule concern -- compute_b1_decision
# never looks at gold_answers/wrong_answers at all (verified by its
# signature), so it's identical regardless of how many gold answers exist.
# The run script reuses evaluate_single_answer (same as B0/Phase4) against
# whatever b1_claim comes out, unchanged. See the Phase 6 report.
def test_decision_function_is_gold_answer_agnostic_by_construction():
    import inspect
    params = list(inspect.signature(compute_b1_decision).parameters)
    assert "gold_answers" not in params and "wrong_answers" not in params
