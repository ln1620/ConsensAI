"""Phase 12 verification tests: determinism, gold-blindness, the four
verdict paths, the argmax-but-below-floor caution, the contradiction
-doesn't-imply-support design choice, multi-document aggregation, and
real-data checks against Phase 11's three named example challenges."""
from __future__ import annotations

import inspect
import json

from consensai.verification import (
    ENTAILMENT_FLOOR,
    UNRESOLVED,
    UNRESOLVED_CONFLICTING,
    UNRESOLVED_NO_NEW_EVIDENCE,
    UNRESOLVED_WEAK_OR_NEUTRAL,
    VERIFIED_CHALLENGER,
    VERIFIED_LEADER,
    verify_challenge,
)


def doc(idx, ent_c, contra_c, ent_l, contra_l):
    return {"doc_index": idx, "entailment_vs_challenger": ent_c, "contradiction_vs_challenger": contra_c,
            "entailment_vs_leader": ent_l, "contradiction_vs_leader": contra_l}


# --- gold-blindness ---

def test_verify_challenge_signature_has_no_gold_parameter():
    params = list(inspect.signature(verify_challenge).parameters)
    forbidden = {"gold_answers", "wrong_answers", "correct", "type"}
    assert forbidden.isdisjoint(params)


# --- determinism ---

def test_deterministic_same_input_same_output():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.9)]
    r1 = verify_challenge("ex1", "agent_b", "agent_a", docs)
    r2 = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r1.to_dict() == r2.to_dict()


# --- the four verdict paths ---

def test_strong_challenger_support_verifies_challenger():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05)]
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == VERIFIED_CHALLENGER
    assert r.supporting_documents_challenger == [0]


def test_strong_leader_support_verifies_leader():
    docs = [doc(0, 0.05, 0.9, 0.95, 0.02)]
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == VERIFIED_LEADER
    assert r.supporting_documents_leader == [0]


def test_weak_neutral_evidence_is_unresolved():
    docs = [doc(0, 0.1, 0.1, 0.1, 0.1)]  # neutral dominates (0.8) on both sides
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == UNRESOLVED
    assert r.unresolved_reason == UNRESOLVED_WEAK_OR_NEUTRAL


def test_no_new_evidence_is_unresolved():
    r = verify_challenge("ex1", "agent_b", "agent_a", [])
    assert r.verdict == UNRESOLVED
    assert r.unresolved_reason == UNRESOLVED_NO_NEW_EVIDENCE
    assert r.n_documents_scored == 0


def test_conflicting_strong_evidence_from_different_documents_is_unresolved():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.9), doc(1, 0.05, 0.9, 0.9, 0.02)]
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == UNRESOLVED
    assert r.unresolved_reason == UNRESOLVED_CONFLICTING
    assert r.supporting_documents_challenger == [0]
    assert r.supporting_documents_leader == [1]


# --- argmax alone is not sufficient (the near-uniform-split caution) ---

def test_argmax_entailment_below_floor_does_not_verify():
    # entailment=0.42 IS the argmax (contradiction=0.30, neutral=0.28) but
    # sits below ENTAILMENT_FLOOR -- a near-tie is not "strong" evidence.
    docs = [doc(0, 0.42, 0.30, 0.1, 0.1)]
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == UNRESOLVED
    assert 0.42 < ENTAILMENT_FLOOR  # sanity-check the fixture is actually below the floor


def test_entailment_exactly_at_floor_does_verify():
    docs = [doc(0, ENTAILMENT_FLOOR, 0.0, 0.0, 0.0)]
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == VERIFIED_CHALLENGER


# --- contradiction of one side alone does not verify the other (flagged design choice) ---

def test_contradicting_challenger_without_supporting_leader_stays_unresolved():
    # Mirrors ramdocs_0232's real pattern: strong contradiction of the
    # challenger, but no strong direct entailment for the leader either.
    docs = [doc(0, 0.0, 0.96, 0.0, 0.02)]
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == UNRESOLVED
    assert r.unresolved_reason == UNRESOLVED_WEAK_OR_NEUTRAL


# --- multi-document aggregation: one supporting doc among neutral ones is enough ---

def test_one_supporting_document_among_several_neutral_ones_still_verifies():
    docs = [doc(0, 0.1, 0.1, 0.1, 0.1), doc(1, 0.9, 0.03, 0.05, 0.05), doc(2, 0.05, 0.05, 0.1, 0.1)]
    r = verify_challenge("ex1", "agent_b", "agent_a", docs)
    assert r.verdict == VERIFIED_CHALLENGER
    assert r.supporting_documents_challenger == [1]


# --- real-data checks on the three named Phase 11 examples ---

def _load_phase11_record(example_id: str) -> dict:
    for line in open("experiments/logs/phase11_retrieval_test_full.jsonl"):
        r = json.loads(line)
        if r["example_id"] == example_id:
            return r
    raise ValueError(f"{example_id} not found in Phase 11 log")


def test_real_data_ramdocs_0294_strong_challenger_evidence_verifies_challenger():
    r = _load_phase11_record("ramdocs_0294")
    result = verify_challenge(r["example_id"], r["challenger"], r["leader"], r["scored_documents"])
    assert result.verdict == VERIFIED_CHALLENGER


def test_real_data_ramdocs_0476_strong_leader_evidence_verifies_leader():
    r = _load_phase11_record("ramdocs_0476")
    result = verify_challenge(r["example_id"], r["challenger"], r["leader"], r["scored_documents"])
    assert result.verdict == VERIFIED_LEADER


def test_real_data_ramdocs_0232_contradiction_without_support_stays_unresolved():
    r = _load_phase11_record("ramdocs_0232")
    result = verify_challenge(r["example_id"], r["challenger"], r["leader"], r["scored_documents"])
    assert result.verdict == UNRESOLVED
