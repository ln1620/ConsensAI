"""Phase 14 diagnostic-rule tests: gold-blindness, determinism, and that
each candidate rule behaves as its own docstring claims -- including a
real-data check that verify_requiring_no_counter_evidence actually rejects
ramdocs_0294 (the flagship false positive) while accepting ramdocs_0476
(a true positive with symmetric, not asymmetric, counter-evidence)."""
from __future__ import annotations

import inspect
import json

from consensai.verification_analysis import (
    UNRESOLVED,
    VERIFIED_CHALLENGER,
    VERIFIED_LEADER,
    has_asymmetric_counter_evidence,
    verify_at_threshold,
    verify_requiring_margin,
    verify_requiring_min_supporting_docs,
    verify_requiring_no_counter_evidence,
)


def doc(idx, ent_c, contra_c, ent_l, contra_l):
    return {"doc_index": idx, "entailment_vs_challenger": ent_c, "contradiction_vs_challenger": contra_c,
            "entailment_vs_leader": ent_l, "contradiction_vs_leader": contra_l}


ALL_RULES = [
    lambda docs: verify_at_threshold(docs, 0.6476),
    lambda docs: verify_requiring_min_supporting_docs(docs),
    lambda docs: verify_requiring_no_counter_evidence(docs),
    lambda docs: verify_requiring_margin(docs),
]


# --- gold-blindness (all rules) ---

def test_all_diagnostic_functions_have_no_gold_parameter():
    for fn in (verify_at_threshold, verify_requiring_min_supporting_docs,
               verify_requiring_no_counter_evidence, verify_requiring_margin,
               has_asymmetric_counter_evidence):
        params = list(inspect.signature(fn).parameters)
        forbidden = {"gold_answers", "wrong_answers", "correct", "type"}
        assert forbidden.isdisjoint(params)


# --- determinism (all rules) ---

def test_all_rules_deterministic():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05), doc(1, 0.1, 0.85, 0.02, 0.05)]
    for rule in ALL_RULES:
        assert rule(docs).to_dict() == rule(docs).to_dict()


# --- min-supporting-docs rule ---

def test_min_docs_rejects_single_supporting_document():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05)]  # only one document supports the challenger
    r = verify_requiring_min_supporting_docs(docs, min_docs=2)
    assert r.verdict == UNRESOLVED
    assert r.unresolved_reason == "insufficient_corroboration"


def test_min_docs_accepts_two_corroborating_documents():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05), doc(1, 0.85, 0.03, 0.05, 0.05)]
    r = verify_requiring_min_supporting_docs(docs, min_docs=2)
    assert r.verdict == VERIFIED_CHALLENGER


# --- asymmetric counter-evidence detector ---

def test_asymmetric_counter_evidence_detected():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05), doc(1, 0.01, 0.9, 0.01, 0.01)]  # doc1 contradicts challenger only
    assert has_asymmetric_counter_evidence(docs, "challenger", supporting_idx=[0]) is True


def test_symmetric_contradiction_not_flagged_as_asymmetric():
    # doc1 contradicts BOTH sides about equally -- likely noise, not real disagreement
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05), doc(1, 0.01, 0.9, 0.01, 0.88)]
    assert has_asymmetric_counter_evidence(docs, "challenger", supporting_idx=[0]) is False


def test_no_counter_evidence_rule_rejects_when_asymmetric_counter_present():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05), doc(1, 0.01, 0.9, 0.01, 0.01)]
    r = verify_requiring_no_counter_evidence(docs)
    assert r.verdict == UNRESOLVED


# --- margin rule ---

def test_margin_rule_rejects_near_uniform_split():
    # entailment=0.7 is >= floor and argmax, but only barely beats contradiction=0.6
    docs = [doc(0, 0.7, 0.6, 0.05, 0.05)]
    r = verify_requiring_margin(docs, min_margin=0.3)
    assert r.verdict == UNRESOLVED


def test_margin_rule_accepts_wide_margin():
    docs = [doc(0, 0.9, 0.02, 0.05, 0.05)]
    r = verify_requiring_margin(docs, min_margin=0.3)
    assert r.verdict == VERIFIED_CHALLENGER


# --- real-data checks: the flagship false positive vs. a true positive ---

def _load_phase11(example_id, challenger=None):
    for line in open("experiments/logs/phase11_retrieval_test_full.jsonl"):
        r = json.loads(line)
        if r["example_id"] == example_id and (challenger is None or r["challenger"] == challenger):
            return r
    raise ValueError(example_id)


def test_no_counter_evidence_rule_rejects_real_ramdocs_0294_false_positive():
    r = _load_phase11("ramdocs_0294")
    result = verify_requiring_no_counter_evidence(r["scored_documents"])
    assert result.verdict == UNRESOLVED  # correctly backs away from the false positive


def test_no_counter_evidence_rule_still_accepts_real_ramdocs_0476_true_positive():
    r = _load_phase11("ramdocs_0476")
    result = verify_requiring_no_counter_evidence(r["scored_documents"])
    assert result.verdict == VERIFIED_LEADER  # the counter-evidence there is symmetric (noise), not asymmetric
