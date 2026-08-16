"""Phase 18 -- gold-blindness, leakage-control, and determinism tests for
the additional independent holdout. Reuses Phase 17's PrimarySystem
(consensai.system) and Phase 9's compute_b1_decision/compute_b4_decision
UNCHANGED -- these tests only add new assertions, never modify existing
ones."""
from __future__ import annotations

import inspect

from consensai.baselines.majority_vote import compute_b1_decision
from consensai.baselines.persistent_trust import compute_b4_decision
from consensai.clustering import cluster_claims
from consensai.system import AGENT_IDS, PrimarySystem, run_sequential_simulation

FORBIDDEN_PARAM_NAMES = {
    "gold_answers", "wrong_answers", "correct_answer", "type", "gold", "label", "is_correct",
}


# 1 & 2 & 3 -- B1/B4/clustering decision functions have no forbidden gold parameters
def test_b1_decision_function_has_no_gold_parameters():
    params = set(inspect.signature(compute_b1_decision).parameters)
    assert FORBIDDEN_PARAM_NAMES.isdisjoint(params)


def test_b4_decision_function_has_no_gold_parameters():
    params = set(inspect.signature(compute_b4_decision).parameters)
    assert FORBIDDEN_PARAM_NAMES.isdisjoint(params)


def test_clustering_function_has_no_gold_parameters():
    params = set(inspect.signature(cluster_claims).parameters)
    assert FORBIDDEN_PARAM_NAMES.isdisjoint(params)


# 4 -- holdout id selection does not inspect correctness (structural: the
# selector only ever reads example_id from logs, never a `correct` field)
def test_holdout_id_selection_logic_does_not_reference_correctness():
    import inspect as _inspect
    from scripts.run_phase18_holdout_agents import compute_untouched_calibration_ids
    src = _inspect.getsource(compute_untouched_calibration_ids)
    assert "correct" not in src and "gold" not in src


# 5 & 7 -- decisions are frozen before evaluation / evaluating before or
# after decide() cannot alter the decision
def test_decide_output_is_unaffected_by_when_gold_is_consulted():
    claims = {"agent_a": "Paris", "agent_b": "Paris", "agent_c": "London"}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]

    # caller A: never looks at gold before calling decide()
    system_a = PrimarySystem(AGENT_IDS)
    decision_a = system_a.decide("ex1", claims, clusters)

    # caller B: computes a gold-based judgement in its own local scope
    # BEFORE calling decide() -- decide()'s signature structurally cannot
    # receive it (see test_b4_decision_function_has_no_gold_parameters),
    # so the two decisions must be identical regardless.
    gold_answers = ["Paris"]
    _ = decision_a.b4_claim in gold_answers  # a gold comparison decide() never sees
    system_b = PrimarySystem(AGENT_IDS)
    decision_b = system_b.decide("ex1", claims, clusters)

    assert decision_a.to_dict() == decision_b.to_dict()


# 6 -- trust updates occur only after evaluation (structural: observe()
# is the only trust-advancing call and decide() never calls it)
def test_decide_never_advances_trust():
    system = PrimarySystem(AGENT_IDS)
    before = system.snapshot()
    system.decide("ex1", {"agent_a": "X", "agent_b": "X", "agent_c": "Y"}, [["agent_a", "agent_b"], ["agent_c"]])
    after = system.snapshot()
    assert before == after  # decide() alone must never move trust


# 8 -- B4 initial trust is 0.5 for every agent
def test_b4_initial_trust_is_one_half_for_every_agent():
    system = PrimarySystem(AGENT_IDS)
    for a in AGENT_IDS:
        assert system.snapshot()[a] == 0.5


# 9 -- sequential trust trajectory is deterministic given frozen claims/outcomes
def test_sequential_simulation_is_deterministic_given_frozen_inputs():
    example_ids = ["ex1", "ex2", "ex3"]
    claims_by_id = {
        "ex1": {"agent_a": "A", "agent_b": "A", "agent_c": "B"},
        "ex2": {"agent_a": "C", "agent_b": "D", "agent_c": "D"},
        "ex3": {"agent_a": "E", "agent_b": "E", "agent_c": "E"},
    }
    clusters_by_id = {
        "ex1": [["agent_a", "agent_b"], ["agent_c"]],
        "ex2": [["agent_a"], ["agent_b", "agent_c"]],
        "ex3": [["agent_a", "agent_b", "agent_c"]],
    }
    correct_by_id = {
        "ex1": {"agent_a": True, "agent_b": True, "agent_c": False},
        "ex2": {"agent_a": False, "agent_b": True, "agent_c": True},
        "ex3": {"agent_a": True, "agent_b": True, "agent_c": True},
    }

    def run():
        records, system = run_sequential_simulation(example_ids, claims_by_id, clusters_by_id, correct_by_id)
        return [r.to_dict() for r in records], system.store.to_dict()

    r1, s1 = run()
    r2, s2 = run()
    assert r1 == r2
    assert s1 == s2
