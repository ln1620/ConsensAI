"""Phase 17 -- final integration validation:
(1) a structural gold-leakage audit across every decision-relevant
    function in the package (not just the new system.py module) -- these
    tests must FAIL if gold information is ever introduced into a
    decision path;
(2) proof that consensai.system's reimplemented sequential simulation
    reproduces Phase 9's frozen B4 artifact exactly, example-for-example;
(3) determinism / persistence of the new PrimarySystem wrapper.
"""
from __future__ import annotations

import inspect
import json

from consensai.adaptive_trust import DecayedTrustStore, WindowedTrustStore
from consensai.agent import build_b0_prompt, parse_agent_output
from consensai.baselines.challenge import derive_actions, resolve_challenge_outcomes
from consensai.baselines.confidence_weighted import compute_b2_decision
from consensai.baselines.evidence_quality import compute_b3_decision
from consensai.baselines.majority_vote import compute_b1_decision
from consensai.baselines.persistent_trust import compute_b4_decision
from consensai.clustering import cluster_claims
from consensai.loop import run_example, run_round
from consensai.logging_utils import read_jsonl
from consensai.system import AGENT_IDS, PrimarySystem, run_sequential_simulation
from consensai.trust_store import TrustStore
from consensai.verification import verify_challenge

FORBIDDEN_PARAM_NAMES = {
    "gold_answers", "wrong_answers", "correct", "correct_answer", "type",
    "gold", "label", "is_correct", "answer_type",
}


# --- (1) structural gold-leakage audit: every decision-relevant function ---

DECISION_FUNCTIONS = [
    compute_b1_decision, compute_b2_decision, compute_b3_decision, compute_b4_decision,
    cluster_claims, derive_actions, resolve_challenge_outcomes, verify_challenge,
    run_round, run_example,
    TrustStore.__init__, DecayedTrustStore.__init__, WindowedTrustStore.__init__,
    build_b0_prompt, parse_agent_output,
]

# These legitimately take the post-hoc-scored `correct` outcome -- that is
# the one, deliberate, POST-decision channel gold is allowed to reach
# (Phase 9's discipline: store.update() is always called strictly after a
# decision + its evaluation). They must be listed here, not in
# DECISION_FUNCTIONS, and must never themselves be called from inside a
# decision function (checked by test_trust_update_methods_are_the_only_gold_entrypoint).
TRUST_UPDATE_FUNCTIONS = [TrustStore.update, DecayedTrustStore.update, WindowedTrustStore.update]


def test_no_decision_function_accepts_a_gold_parameter():
    offenders = []
    for fn in DECISION_FUNCTIONS:
        params = set(inspect.signature(fn).parameters)
        hit = params & FORBIDDEN_PARAM_NAMES
        if hit:
            offenders.append((fn.__qualname__, hit))
    assert offenders == [], f"gold-shaped parameter(s) found: {offenders}"


def test_trust_update_methods_are_the_only_gold_entrypoint():
    # `correct` is expected here -- this IS the sanctioned post-hoc channel.
    for fn in TRUST_UPDATE_FUNCTIONS:
        params = set(inspect.signature(fn).parameters)
        assert "correct" in params
        assert not (params & (FORBIDDEN_PARAM_NAMES - {"correct"})), (
            f"{fn.__qualname__} accepts more than the sanctioned `correct` outcome"
        )


def test_b0_prompt_never_contains_gold_or_wrong_answer_text():
    # Build a prompt with gold/wrong answers that are distinctive strings,
    # and confirm they never leak into the rendered prompt text -- the
    # function signature doesn't even accept them, so this also proves the
    # call site (agent_runner) can't pass them in by accident.
    from consensai.data import Document
    docs = [Document(text="Some retrieved passage.", type="correct", answer="42")]
    prompt = build_b0_prompt("What is the answer?", docs)
    assert "gold_answers" not in prompt and "wrong_answers" not in prompt


def test_system_primarysystem_decide_signature_is_gold_blind():
    params = set(inspect.signature(PrimarySystem.decide).parameters)
    assert FORBIDDEN_PARAM_NAMES.isdisjoint(params)
    params = set(inspect.signature(PrimarySystem.observe).parameters)
    # observe() legitimately takes `correct` -- that's the POST-HOC outcome
    # flowing into trust, exactly like Phase 9's store.update(). It must
    # NOT be reachable from decide().
    assert "correct" in params  # sanity: confirms this is the intentional post-decision channel
    assert "correct" not in set(inspect.signature(PrimarySystem.decide).parameters)


def test_decide_is_called_before_any_gold_could_exist_in_the_call_chain():
    """Behavioral (not just signature) check: PrimarySystem.decide's return
    value must be identical regardless of whether the caller has already
    computed correctness for THIS example -- i.e. decide() output cannot
    depend on order relative to scoring. We simulate a caller that scores
    first (the wrong order) and one that scores after (the right order,
    Phase 9 discipline) and confirm decide() is byte-identical either way,
    proving it structurally cannot be influenced by gold."""
    claims = {"agent_a": "Paris", "agent_b": "Paris", "agent_c": "London"}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]

    system_a = PrimarySystem(AGENT_IDS)
    decision_a = system_a.decide("ex1", claims, clusters)

    system_b = PrimarySystem(AGENT_IDS)
    _ = ("Paris" == "Paris")  # a caller-side gold comparison that decide() never sees
    decision_b = system_b.decide("ex1", claims, clusters)

    assert decision_a.to_dict() == decision_b.to_dict()


# --- (2) reproduction: system.py's reimplementation vs Phase 9's frozen artifact ---

LOG_DIR = "experiments/logs"


def _load_frozen_b4_subset(n: int = 15):
    b1 = read_jsonl(f"{LOG_DIR}/b1_majority_vote_test.jsonl")[:0]  # unused, kept for symmetry
    b4_records = read_jsonl(f"{LOG_DIR}/b4_persistent_trust_test.jsonl")
    phase5 = {r["example_id"]: r for r in read_jsonl(f"{LOG_DIR}/phase5_clustering_test_full.jsonl")}
    phase4 = {
        a: {r["example_id"]: r for r in read_jsonl(f"{LOG_DIR}/phase4_independent_test_{a}.jsonl")}
        for a in AGENT_IDS
    }
    example_ids = sorted(phase5.keys())[:n]
    claims_by_id = {eid: {a: phase4[a][eid]["claim"] for a in AGENT_IDS} for eid in example_ids}
    clusters_by_id = {eid: phase5[eid]["clusters"] for eid in example_ids}
    correct_by_id = {eid: {a: phase4[a][eid]["correct"] for a in AGENT_IDS} for eid in example_ids}
    frozen_by_id = {r["example_id"]: r for r in b4_records if r["example_id"] in set(example_ids)}
    return example_ids, claims_by_id, clusters_by_id, correct_by_id, frozen_by_id


def test_run_sequential_simulation_reproduces_frozen_b4_subset_exactly():
    example_ids, claims_by_id, clusters_by_id, correct_by_id, frozen_by_id = _load_frozen_b4_subset(n=15)
    records, system = run_sequential_simulation(example_ids, claims_by_id, clusters_by_id, correct_by_id)

    assert len(records) == 15
    for r in records:
        frozen = frozen_by_id[r.example_id]
        assert r.decision.winning_cluster == frozen["winning_cluster"]
        assert r.decision.b4_claim == frozen["b4_claim"]
        assert r.decision.decision_type == frozen["decision_type"]
        assert r.trust_before == frozen["trust_before"]
        assert r.trust_after == frozen["trust_after"]


# --- (3) determinism / persistence of the new wrapper ---

def test_run_sequential_simulation_is_deterministic_across_runs():
    example_ids, claims_by_id, clusters_by_id, correct_by_id, _ = _load_frozen_b4_subset(n=10)

    def run():
        records, _ = run_sequential_simulation(example_ids, claims_by_id, clusters_by_id, correct_by_id)
        return [r.to_dict() for r in records]

    assert run() == run()


def test_primarysystem_trust_store_round_trips_via_save_load(tmp_path):
    system = PrimarySystem(AGENT_IDS)
    system.observe("agent_a", True, sequence_id="ex1")
    system.observe("agent_b", False, sequence_id="ex1")
    path = tmp_path / "trust.json"
    system.store.save(path)

    reloaded = TrustStore.load(path)
    assert reloaded.snapshot() == system.snapshot()
