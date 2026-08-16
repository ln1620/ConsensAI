"""Phase 11 required tests: determinism, exact query construction, gold
-blindness, new-document filtering, duplicate handling, empty retrieval,
challenger/leader separation, reproducibility."""
from __future__ import annotations

import inspect

from consensai.nli import NLIResult
from consensai.retrieval import compute_new_evidence_pool, find_new_evidence


class RecordingNLI:
    """Test double: records every (premise, hypothesis) pair it was asked
    to classify, returns a fixed neutral result. Lets us assert exactly
    what text was sent as the NLI hypothesis without loading the real
    ~700MB model for pure logic tests."""

    def __init__(self):
        self.calls: list[list[tuple[str, str]]] = []

    def classify_batch(self, pairs):
        self.calls.append(list(pairs))
        return [
            NLIResult(label="neutral", probs={"entailment": 0.1, "contradiction": 0.1, "neutral": 0.8})
            for _ in pairs
        ]


DOCS = ["doc0 text", "doc1 text", "doc2 text", "doc3 text"]


# --- 4. New-document filtering ---

def test_new_document_filtering_exact_example_from_spec():
    # cited by challenger = [0,2], cited by leader = [2], pool = [0,1,2,3]
    # -> candidates must be exactly [1,3]
    new_pool, filtered = compute_new_evidence_pool(4, cited_by_challenger=[0, 2], cited_by_leader=[2])
    assert new_pool == [1, 3]
    assert filtered == [0, 2]


# --- 5. Duplicate citation handling ---

def test_duplicate_citation_excluded_only_once():
    new_pool, filtered = compute_new_evidence_pool(4, cited_by_challenger=[2], cited_by_leader=[2])
    assert filtered == [2]  # not [2, 2]
    assert new_pool == [0, 1, 3]


# --- 6. Empty retrieval ---

def test_empty_retrieval_when_every_document_already_cited():
    nli = RecordingNLI()
    result = find_new_evidence(
        "ex1", "agent_b", "agent_a", "claim B", "claim A",
        cited_by_challenger=[0, 1], cited_by_leader=[2, 3],
        documents=DOCS, nli=nli,
    )
    assert result.new_evidence_pool == []
    assert result.scored_documents == []
    assert nli.calls == []  # no NLI call made at all when there's nothing to score


# --- 2. Exact query construction ---

def test_hypothesis_is_exactly_the_challenger_claim_nothing_appended():
    nli = RecordingNLI()
    find_new_evidence(
        "ex1", "agent_b", "agent_a", "Baseball", "American football",
        cited_by_challenger=[0], cited_by_leader=[2],
        documents=DOCS, nli=nli,
    )
    # First classify_batch call is the challenger-side scoring
    challenger_call = nli.calls[0]
    for premise, hypothesis in challenger_call:
        assert hypothesis == "Baseball"  # exact claim text, no question/leader text appended
        assert premise in DOCS


def test_leader_hypothesis_is_exactly_the_leader_claim():
    nli = RecordingNLI()
    find_new_evidence(
        "ex1", "agent_b", "agent_a", "Baseball", "American football",
        cited_by_challenger=[0], cited_by_leader=[2],
        documents=DOCS, nli=nli,
    )
    leader_call = nli.calls[1]
    for premise, hypothesis in leader_call:
        assert hypothesis == "American football"


# --- 7. Challenger/leader separation ---

def test_challenger_and_leader_scores_never_conflated():
    nli = RecordingNLI()
    result = find_new_evidence(
        "ex1", "agent_b", "agent_a", "Baseball", "American football",
        cited_by_challenger=[0], cited_by_leader=[2],
        documents=DOCS, nli=nli,
    )
    # Two separate classify_batch calls -- one per side, never mixed
    assert len(nli.calls) == 2
    for d in result.scored_documents:
        assert hasattr(d, "entailment_vs_challenger") and hasattr(d, "entailment_vs_leader")
        # both scores exist per document but were computed independently
        # (RecordingNLI returns identical fixed values here; the real
        # separation is structural: verified by the two-distinct-calls
        # assertion above)


# --- 1. Determinism (structural, with the recording double) ---

def test_scoring_deterministic_same_inputs_same_pairs_sent():
    nli1, nli2 = RecordingNLI(), RecordingNLI()
    r1 = find_new_evidence("ex1", "agent_b", "agent_a", "Baseball", "American football",
                            [0], [2], DOCS, nli1)
    r2 = find_new_evidence("ex1", "agent_b", "agent_a", "Baseball", "American football",
                            [0], [2], DOCS, nli2)
    assert r1.to_dict() == r2.to_dict()
    assert nli1.calls == nli2.calls


# --- 3. Gold-blindness ---

def test_find_new_evidence_signature_has_no_gold_parameter():
    params = list(inspect.signature(find_new_evidence).parameters)
    forbidden = {"gold_answers", "wrong_answers", "correct", "document_type", "type"}
    assert forbidden.isdisjoint(params)


def test_compute_new_evidence_pool_signature_has_no_gold_parameter():
    params = list(inspect.signature(compute_new_evidence_pool).parameters)
    forbidden = {"gold_answers", "wrong_answers", "correct"}
    assert forbidden.isdisjoint(params)


# --- Real-NLI integration checks (using the session model fixture) ---

def test_real_nli_end_to_end_and_reproducibility(nli):
    docs = [
        "Bobby Carpenter was drafted as a baseball player in the 1981 draft.",
        "The stadium seats forty thousand people.",
    ]
    r1 = find_new_evidence("ex_real", "agent_c", "agent_a", "Baseball", "American football",
                            cited_by_challenger=[], cited_by_leader=[], documents=docs, nli=nli)
    r2 = find_new_evidence("ex_real", "agent_c", "agent_a", "Baseball", "American football",
                            cited_by_challenger=[], cited_by_leader=[], documents=docs, nli=nli)
    assert r1.to_dict() == r2.to_dict()  # 8. reproducibility, real model
    assert r1.new_evidence_pool == [0, 1]
    # doc 0 should favor the challenger's "Baseball" claim over the leader's
    doc0 = next(d for d in r1.scored_documents if d.doc_index == 0)
    assert doc0.entailment_vs_challenger > doc0.entailment_vs_leader
