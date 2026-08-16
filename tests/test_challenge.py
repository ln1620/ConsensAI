"""Phase 10: action-selection (support/challenge/abstain), challenge-outcome
resolution, the trust pseudo-observation update, and leakage/gold-blindness
for the challenge mechanism specifically."""
from __future__ import annotations

import inspect

from consensai.baselines.challenge import (
    ACTION_ABSTAIN,
    ACTION_CHALLENGE,
    ACTION_SUPPORT,
    derive_actions,
    resolve_challenge_outcomes,
)
from consensai.trust_store import TrustStore


def pw(agent_i, agent_j, relation):
    return {"agent_i": agent_i, "agent_j": agent_j, "relation": relation}


# --- action selection ---

def test_leader_members_support():
    actions = derive_actions(
        active_agents=["agent_a", "agent_b", "agent_c"],
        leading_cluster=["agent_a", "agent_b"],
        pairwise=[pw("agent_a", "agent_b", "equivalent"), pw("agent_a", "agent_c", "contradiction"),
                  pw("agent_b", "agent_c", "contradiction")],
    )
    assert actions["agent_a"].action == ACTION_SUPPORT
    assert actions["agent_b"].action == ACTION_SUPPORT


def test_contradiction_with_leader_is_challenge():
    actions = derive_actions(
        active_agents=["agent_a", "agent_b"],
        leading_cluster=["agent_a"],
        pairwise=[pw("agent_a", "agent_b", "contradiction")],
    )
    assert actions["agent_b"].action == ACTION_CHALLENGE
    assert actions["agent_b"].relation_to_leader == "contradiction"


def test_unrelated_to_leader_is_abstain():
    actions = derive_actions(
        active_agents=["agent_a", "agent_b"],
        leading_cluster=["agent_a"],
        pairwise=[pw("agent_a", "agent_b", "unrelated")],
    )
    assert actions["agent_b"].action == ACTION_ABSTAIN


def test_partial_entailment_to_leader_is_abstain_not_challenge():
    actions = derive_actions(
        active_agents=["agent_a", "agent_b"],
        leading_cluster=["agent_a"],
        pairwise=[pw("agent_a", "agent_b", "partial_entailment")],
    )
    assert actions["agent_b"].action == ACTION_ABSTAIN


def test_no_leading_cluster_everyone_abstains():
    actions = derive_actions(
        active_agents=["agent_a", "agent_b", "agent_c"],
        leading_cluster=None,
        pairwise=[pw("agent_a", "agent_b", "contradiction")],
    )
    assert all(a.action == ACTION_ABSTAIN for a in actions.values())


def test_only_the_leader_can_be_challenged_not_other_minority_clusters():
    # Three-way split: agent_a leads, agent_b contradicts the LEADER, but
    # agent_b and agent_c might also disagree with each other -- agent_b's
    # action must be derived from its relation to the LEADER only.
    actions = derive_actions(
        active_agents=["agent_a", "agent_b", "agent_c"],
        leading_cluster=["agent_a"],
        pairwise=[
            pw("agent_a", "agent_b", "contradiction"),
            pw("agent_a", "agent_c", "unrelated"),
            pw("agent_b", "agent_c", "contradiction"),  # b vs c irrelevant to b's action
        ],
    )
    assert actions["agent_b"].action == ACTION_CHALLENGE  # contradicts the leader
    assert actions["agent_c"].action == ACTION_ABSTAIN    # only unrelated to the leader


def test_empty_claim_agents_are_simply_not_in_active_agents():
    # derive_actions trusts its caller to have already filtered abstaining
    # (empty-claim) agents out of active_agents, same convention as B1-B4.
    actions = derive_actions(
        active_agents=["agent_a"],
        leading_cluster=["agent_a"],
        pairwise=[],
    )
    assert set(actions.keys()) == {"agent_a"}


# --- challenge outcome resolution (post-decision layer) ---

def test_verified_challenge_true_when_challenger_was_correct():
    actions = derive_actions(["agent_a", "agent_b"], ["agent_a"], [pw("agent_a", "agent_b", "contradiction")])
    outcomes = resolve_challenge_outcomes(actions, {"agent_a": False, "agent_b": True})
    assert outcomes == {"agent_b": True}


def test_failed_challenge_false_when_challenger_was_wrong():
    actions = derive_actions(["agent_a", "agent_b"], ["agent_a"], [pw("agent_a", "agent_b", "contradiction")])
    outcomes = resolve_challenge_outcomes(actions, {"agent_a": True, "agent_b": False})
    assert outcomes == {"agent_b": False}


def test_non_challenging_agents_excluded_from_outcomes():
    actions = derive_actions(["agent_a", "agent_b"], ["agent_a"], [pw("agent_a", "agent_b", "unrelated")])
    outcomes = resolve_challenge_outcomes(actions, {"agent_a": True, "agent_b": True})
    assert outcomes == {}  # agent_b abstained, not challenged -- no outcome recorded


# --- gold-blindness ---

def test_derive_actions_is_gold_answer_agnostic():
    params = list(inspect.signature(derive_actions).parameters)
    assert "gold_answers" not in params and "wrong_answers" not in params


def test_resolve_challenge_outcomes_takes_only_already_known_correctness_not_gold_directly():
    params = list(inspect.signature(resolve_challenge_outcomes).parameters)
    assert "gold_answers" not in params and "wrong_answers" not in params


# --- TrustStore challenge-outcome pseudo-observation, stacking with base ---

def test_successful_challenge_adds_one_correct_pseudo_observation():
    store = TrustStore(["agent_a"])
    store.update("agent_a", correct=True, sequence_id="ex1")  # base update: was agent_a's own claim right?
    trust_after_base = store.trust("agent_a")
    store.update("agent_a", correct=True, sequence_id="ex1", update_type="challenge")  # verified challenge bonus
    assert store.trust("agent_a") > trust_after_base
    obs = store.observations_snapshot()["agent_a"]
    assert obs["n_correct"] == 2 and obs["n_incorrect"] == 0  # both the base AND the challenge bonus counted


def test_failed_challenge_adds_one_incorrect_pseudo_observation():
    store = TrustStore(["agent_a"])
    store.update("agent_a", correct=True, sequence_id="ex1")  # base: agent_a's own claim WAS correct
    store.update("agent_a", correct=False, sequence_id="ex1", update_type="challenge")  # but the challenge failed
    obs = store.observations_snapshot()["agent_a"]
    assert obs["n_correct"] == 1 and obs["n_incorrect"] == 1  # base and challenge penalty both stack


def test_challenge_update_is_labeled_distinctly_in_history_for_audit():
    store = TrustStore(["agent_a"])
    store.update("agent_a", correct=True, sequence_id="ex1")
    store.update("agent_a", correct=True, sequence_id="ex1", update_type="challenge")
    types = [h["update_type"] for h in store.to_dict()["history"]]
    assert types == ["base", "challenge"]


# --- leakage: challenge-outcome update must not affect THIS decision ---

def test_challenge_outcome_never_influences_the_decision_that_produced_it():
    """The whole point of the Phase 10 scoping: an agent's action this
    round is derived from Phase 5 relations + the ALREADY-COMPUTED leading
    cluster (from trust BEFORE this example) -- never from whether that
    agent's eventual challenge succeeds, which isn't known until after."""
    # Deriving actions requires nothing about outcomes at all -- proven
    # structurally: outcomes are only computed by a SEPARATE function
    # (resolve_challenge_outcomes) called after the fact, and
    # derive_actions's signature has no correctness/outcome parameter.
    params = list(inspect.signature(derive_actions).parameters)
    assert "per_agent_correct" not in params and "correct" not in params
