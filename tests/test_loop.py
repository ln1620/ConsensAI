"""Phase 13 integrated-loop tests: termination conditions, same-round
effect rule, gold-blindness, determinism, the hard round cap, B4
-equivalence when verification is disabled, and faithful (uncorrected)
propagation of Phase 12's known false positive."""
from __future__ import annotations

import inspect
import json

from consensai.loop import EvidenceProvider, run_example, run_round

AGENTS3 = {"agent_a": "X", "agent_b": "X", "agent_c": "Y"}
TRUST3 = {"agent_a": 0.6, "agent_b": 0.6, "agent_c": 0.6}


def phase11_record(example_id, challenger, leader, scored_documents):
    return {"example_id": example_id, "challenger": challenger, "leader": leader,
            "scored_documents": scored_documents}


def doc(idx, ent_c, contra_c, ent_l, contra_l):
    return {"doc_index": idx, "entailment_vs_challenger": ent_c, "contradiction_vs_challenger": contra_c,
            "entailment_vs_leader": ent_l, "contradiction_vs_leader": contra_l}


# --- 1. Unanimous decision terminates immediately ---

def test_unanimous_terminates_at_round_1_no_actionable_challenge():
    claims = {"agent_a": "X", "agent_b": "X", "agent_c": "X"}
    clusters = [["agent_a", "agent_b", "agent_c"]]
    provider = EvidenceProvider([], [], nli=None)
    result = run_example("ex1", claims, TRUST3, clusters, pairwise=[], evidence_cited={}, evidence_provider=provider)
    assert result.n_rounds_used == 1
    assert result.stopping_reason == "no_actionable_challenge"
    assert result.final_claim == "X"


# --- 2. Disagreement produces challenge actions ---

def test_disagreement_produces_challenge_action():
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    pairwise = [{"agent_i": "agent_a", "agent_j": "agent_c", "relation": "contradiction"},
                {"agent_i": "agent_b", "agent_j": "agent_c", "relation": "contradiction"}]
    provider = EvidenceProvider([], [], nli=None)
    result = run_example("ex2", AGENTS3, TRUST3, clusters, pairwise, evidence_cited={}, evidence_provider=provider)
    assert result.rounds[0].actions["agent_c"] == "challenge"
    assert len(result.rounds[0].challenge_events) == 1


# --- 3. Verified evidence changes the decision only per the documented rule ---

def test_verified_challenger_eliminates_leader_and_flips_decision():
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    pairwise = [{"agent_i": "agent_a", "agent_j": "agent_c", "relation": "contradiction"},
                {"agent_i": "agent_b", "agent_j": "agent_c", "relation": "contradiction"}]
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05)]  # strongly supports agent_c (the challenger)
    frozen = [phase11_record("ex3", "agent_c", "agent_a", docs)]
    provider = EvidenceProvider(frozen, documents=[], nli=None)
    result = run_example("ex3", AGENTS3, TRUST3, clusters, pairwise, evidence_cited={}, evidence_provider=provider)
    assert result.rounds[0].same_round_effect_applied is True
    assert result.rounds[0].post_challenge_winning_cluster == ["agent_c"]
    assert result.final_claim == "Y"  # flipped to the challenger's claim


# --- 4. Unresolved verification does not force a decision ---

def test_unresolved_verification_does_not_change_decision():
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    pairwise = [{"agent_i": "agent_a", "agent_j": "agent_c", "relation": "contradiction"},
                {"agent_i": "agent_b", "agent_j": "agent_c", "relation": "contradiction"}]
    docs = [doc(0, 0.1, 0.1, 0.1, 0.1)]  # neutral -- weak evidence
    frozen = [phase11_record("ex4", "agent_c", "agent_a", docs)]
    provider = EvidenceProvider(frozen, documents=[], nli=None)
    result = run_example("ex4", AGENTS3, TRUST3, clusters, pairwise, evidence_cited={}, evidence_provider=provider)
    assert result.rounds[0].same_round_effect_applied is False
    assert result.final_claim == "X"  # leader's claim, unchanged
    assert result.stopping_reason == "round_did_not_change_decision"


# --- 5. Maximum-round termination (hard cap) ---

def test_max_rounds_cap_enforced_even_when_cascading_would_continue():
    # Note: compute_b4_decision's representative tiebreak is hardcoded to
    # agent_a/agent_b/agent_c (correct for the real 3-agent experiment) --
    # using synthetic ids here would hit that unrelated pre-existing edge
    # case, so this test uses the real three ids and forces the cap at
    # max_rounds=1 to prove it stops BEFORE what would otherwise be a
    # natural round-2 continuation (agent_a leads round 1; the evidence
    # would let agent_b eliminate it in round 2, but the cap cuts it off).
    claims = {"agent_a": "A", "agent_b": "B", "agent_c": "C"}
    trust = {"agent_a": 0.8, "agent_b": 0.6, "agent_c": 0.4}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    pairwise = [
        {"agent_i": "agent_a", "agent_j": "agent_b", "relation": "contradiction"},
        {"agent_i": "agent_a", "agent_j": "agent_c", "relation": "contradiction"},
        {"agent_i": "agent_b", "agent_j": "agent_c", "relation": "contradiction"},
    ]
    strong_doc = [doc(0, 0.9, 0.02, 0.05, 0.05)]
    frozen = [
        phase11_record("ex5", "agent_b", "agent_a", strong_doc),  # round 1: b beats a
        phase11_record("ex5", "agent_c", "agent_b", strong_doc),  # round 2 (should NOT be reached with cap=1)
    ]
    provider = EvidenceProvider(frozen, documents=[], nli=None)
    result = run_example("ex5", claims, trust, clusters, pairwise, evidence_cited={},
                          evidence_provider=provider, max_rounds=1)
    assert result.n_rounds_used == 1
    assert result.stopping_reason == "max_rounds"
    assert result.rounds[0].same_round_effect_applied is True  # it WOULD have continued if uncapped
    assert result.final_claim == "B"  # round 1's flip still stands as the final answer


# --- 6. Deterministic replay ---

def test_deterministic_replay():
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    pairwise = [{"agent_i": "agent_a", "agent_j": "agent_c", "relation": "contradiction"},
                {"agent_i": "agent_b", "agent_j": "agent_c", "relation": "contradiction"}]
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05)]
    frozen = [phase11_record("ex6", "agent_c", "agent_a", docs)]
    p1 = EvidenceProvider(frozen, documents=[], nli=None)
    p2 = EvidenceProvider(frozen, documents=[], nli=None)
    r1 = run_example("ex6", AGENTS3, TRUST3, clusters, pairwise, evidence_cited={}, evidence_provider=p1)
    r2 = run_example("ex6", AGENTS3, TRUST3, clusters, pairwise, evidence_cited={}, evidence_provider=p2)
    assert r1.to_dict() == r2.to_dict()


# --- 7. Gold-blindness (structural) ---

def test_run_round_and_run_example_have_no_gold_parameter():
    for fn in (run_round, run_example):
        params = list(inspect.signature(fn).parameters)
        forbidden = {"gold_answers", "wrong_answers", "correct", "type"}
        assert forbidden.isdisjoint(params)


# --- 8. B4-equivalent behavior when verification effect is disabled ---

def test_disabled_verification_effect_always_equals_single_round_b4():
    from consensai.baselines.persistent_trust import compute_b4_decision
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    pairwise = [{"agent_i": "agent_a", "agent_j": "agent_c", "relation": "contradiction"},
                {"agent_i": "agent_b", "agent_j": "agent_c", "relation": "contradiction"}]
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05)]  # would flip it if enabled
    frozen = [phase11_record("ex7", "agent_c", "agent_a", docs)]
    provider = EvidenceProvider(frozen, documents=[], nli=None)
    result = run_example("ex7", AGENTS3, TRUST3, clusters, pairwise, evidence_cited={},
                          evidence_provider=provider, enable_verification_effect=False)
    b4 = compute_b4_decision("ex7", AGENTS3, TRUST3, clusters)
    assert result.final_claim == b4.b4_claim
    assert result.n_rounds_used == 1  # never continues once verification can't change anything


# --- 9. Phase 12's known false positive is faithfully propagated, not corrected ---

def test_real_ramdocs_0294_false_positive_is_not_silently_fixed():
    """Integration check against the real frozen Phase 11 log: ramdocs_0294
    is KNOWN (Phase 12 report) to be a false positive -- the challenger
    (agent_c) was actually wrong despite 0.976 entailment. The loop must
    still flip to the challenger, exactly as the (flawed) verification
    says -- proving Phase 13 does not add a hidden correctness check."""
    records = [json.loads(l) for l in open("experiments/logs/phase11_retrieval_test_full.jsonl")]
    r = next(r for r in records if r["example_id"] == "ramdocs_0294")
    claims = {"agent_a": "irrelevant_a", "agent_b": r["leader_claim"], "agent_c": r["challenger_claim"]}
    clusters = [["agent_b"], ["agent_c"], ["agent_a"]]
    pairwise = [{"agent_i": "agent_c", "agent_j": "agent_b", "relation": "contradiction"}]
    trust = {"agent_a": 0.1, "agent_b": 0.7, "agent_c": 0.6}  # agent_b leads on trust alone
    provider = EvidenceProvider([r], documents=[], nli=None)
    result = run_example("ramdocs_0294", claims, trust, clusters, pairwise, evidence_cited={},
                          evidence_provider=provider)
    assert result.final_claim == r["challenger_claim"]  # flips to the (actually wrong) challenger
    assert result.rounds[0].same_round_effect_applied is True
