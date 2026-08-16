"""Covers the 12 required Phase 8 cases: strongly/weakly supported,
contradicted, unrelated, multiple docs, conflicting evidence, equivalent
claims with different evidence, partial entailment, missing/invalid
evidence, multiple agents same claim, minority-strong-vs-majority-weak,
and gold-blindness (mandatory)."""
from __future__ import annotations

from consensai.baselines.evidence_quality import (
    DECISION_TIE,
    DECISION_TRIVIAL_SINGLE,
    DECISION_UNANIMOUS,
    DECISION_WEIGHTED,
    compute_b3_decision,
)
from consensai.evaluation import evaluate_single_answer
from consensai.evidence import score_evidence_quality

# ---------------------------------------------------------------------
# score_evidence_quality -- requires the real NLI model (session fixture)
# ---------------------------------------------------------------------

# 1. Strongly supported claim
def test_strongly_supported_claim(nli):
    docs = ["As of the 2010 census, the population of the town was 4,411 people."]
    s = score_evidence_quality("4,411", [0], docs, nli)
    assert s.entailment_score > 0.7
    assert s.n_valid_cited == 1


# 2. Weakly supported claim
def test_weakly_supported_claim(nli):
    # The document is topically related but doesn't actually state the claim
    docs = ["The town of Broken Bow is located in Custer County, Nebraska."]
    s = score_evidence_quality("4,411", [0], docs, nli)
    assert s.entailment_score < 0.5


# 3. Contradicted claim
def test_contradicted_claim(nli):
    docs = ["As of the 2010 census, the population of the town was 17,289 people."]
    s = score_evidence_quality("The population is 4,411.", [0], docs, nli)
    assert s.contradiction_score > 0.5
    assert s.entailment_score < 0.3


# 4. Evidence unrelated to claim
def test_unrelated_evidence(nli):
    docs = ["The film was released in theaters in 1998 and received mixed reviews."]
    s = score_evidence_quality("4,411", [0], docs, nli)
    assert s.entailment_score < 0.3
    assert s.contradiction_score < 0.3


# 5. Multiple supporting documents -- max across them, not mean, is used
def test_multiple_supporting_documents_takes_max(nli):
    docs = [
        "Population figures are discussed in this document without a specific number.",
        "As of the 2010 census, the population of the town was 4,411 people.",
    ]
    s = score_evidence_quality("4,411", [0, 1], docs, nli)
    assert s.entailment_score > 0.7  # driven by doc 1, not averaged down by doc 0
    assert s.n_valid_cited == 2


# 6. Conflicting evidence -- one cited doc supports, another contradicts;
# both maxima are reported independently (documented design, not a bug).
def test_conflicting_evidence_reports_both_maxima_independently(nli):
    docs = [
        "As of the 2010 census, the population of the town was 4,411 people.",
        "As of the 2010 census, the population of the town was 17,289 people.",
    ]
    s = score_evidence_quality("The population is 4,411.", [0, 1], docs, nli)
    assert s.entailment_score > 0.5   # doc 0 supports
    assert s.contradiction_score > 0.5  # doc 1 contradicts -- both true at once


# 8. Partial / weak entailment (evidence-vs-claim, distinct from Phase 5's
# claim-vs-claim partial_entailment relation)
def test_partial_entailment_between_evidence_and_claim(nli):
    docs = ["Edmund Brockman, a notable engineer, was born in the 1820s in Germany."]
    s = score_evidence_quality("22 October 1828", [0], docs, nli)
    # Not a strong match (no exact date in the evidence) and not a
    # contradiction either -- should land in a genuinely middling zone.
    assert s.entailment_score < 0.6


# 9. Missing / empty evidence
def test_no_cited_evidence(nli):
    s = score_evidence_quality("4,411", [], ["some document"], nli)
    assert s.entailment_score == 0.0 and s.contradiction_score == 0.0
    assert s.n_valid_cited == 0 and s.n_invalid_cited == 0


def test_invalid_cited_indices_logged_not_silently_dropped(nli):
    s = score_evidence_quality("4,411", [5, 6], ["only one document"], nli)
    assert s.n_valid_cited == 0
    assert s.n_invalid_cited == 2
    assert s.entailment_score == 0.0


def test_empty_claim_short_circuits_without_nli_call(nli):
    s = score_evidence_quality("", [0], ["some document"], nli)
    assert s.entailment_score == 0.0
    assert s.n_valid_cited == 0 and s.n_invalid_cited == 1  # not scored, but the citation itself is still logged


# ---------------------------------------------------------------------
# compute_b3_decision -- pure aggregation logic, synthetic scores
# ---------------------------------------------------------------------

# 7. Equivalent claims (same Phase-5 cluster) with different evidence quality
def test_equivalent_claims_different_evidence_weights_sum():
    claims = {"agent_a": "Film", "agent_b": "film", "agent_c": "Documentary"}
    scores = {"agent_a": 0.9, "agent_b": 0.2, "agent_c": 0.95}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b3_decision("ex7", claims, scores, clusters)
    # a+b combined (1.1) beats c alone (0.95)
    assert d.winning_cluster == ["agent_a", "agent_b"]
    assert d.representative_agent == "agent_a"  # higher evidence score than agent_b within the cluster


# 10. Multiple agents supporting the same claim (unanimous)
def test_unanimous_agreement():
    claims = {"agent_a": "Paris", "agent_b": "Paris", "agent_c": "Paris"}
    scores = {"agent_a": 0.6, "agent_b": 0.4, "agent_c": 0.8}
    clusters = [["agent_a", "agent_b", "agent_c"]]
    d = compute_b3_decision("ex10", claims, scores, clusters)
    assert d.decision_type == DECISION_UNANIMOUS
    assert d.representative_agent == "agent_c"  # highest evidence score picks the representative text


# 11. THE key test: one strongly-supported minority claim beats a
# weakly-supported majority -- this is the property B2 (confidence) could
# not reliably deliver (Phase 7 found confidence uncorrelated with
# correctness); evidence quality must be able to do it structurally.
def test_strong_minority_evidence_beats_weak_majority():
    claims = {"agent_a": "A", "agent_b": "A", "agent_c": "B"}
    scores = {"agent_a": 0.15, "agent_b": 0.1, "agent_c": 0.92}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]
    d = compute_b3_decision("ex11", claims, scores, clusters)
    assert d.winning_cluster == ["agent_c"]
    assert d.b3_claim == "B"
    assert d.decision_type == DECISION_WEIGHTED


# Ties -> explicit no-decision, not a silent tiebreak
def test_exact_weight_tie_is_no_decision():
    claims = {"agent_a": "A", "agent_b": "B", "agent_c": ""}
    scores = {"agent_a": 0.5, "agent_b": 0.5, "agent_c": 0.0}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b3_decision("ex_tie", claims, scores, clusters)
    assert d.decision_type == DECISION_TIE
    assert d.b3_claim == ""


# Missing evidence -> zero weight, not an error, and can still lose fairly
def test_agent_with_no_evidence_contributes_zero_weight():
    claims = {"agent_a": "A", "agent_b": "B"}
    scores = {"agent_a": 0.0, "agent_b": 0.3}  # agent_a cited nothing
    clusters = [["agent_a"], ["agent_b"]]
    d = compute_b3_decision("ex_zero", claims, scores, clusters)
    assert d.winning_cluster == ["agent_b"]


def test_trivial_single_active_agent():
    claims = {"agent_a": "A", "agent_b": "", "agent_c": ""}
    scores = {"agent_a": 0.05, "agent_b": 0.0, "agent_c": 0.0}
    clusters = [["agent_a"], ["agent_b"], ["agent_c"]]
    d = compute_b3_decision("ex_single", claims, scores, clusters)
    assert d.decision_type == DECISION_TRIVIAL_SINGLE
    assert d.b3_claim == "A"  # wins by default even with a low score -- it's the only claim at all


# Contradiction/unrelated relations between CLAIMS (Phase 5 level) never
# merge a cluster -- same structural inheritance as B1/B2.
def test_contradicting_claims_never_merge_into_one_cluster():
    claims = {"agent_a": "4,411", "agent_b": "17,289", "agent_c": "4,411"}
    scores = {"agent_a": 0.9, "agent_b": 0.9, "agent_c": 0.9}
    clusters = [["agent_a", "agent_c"], ["agent_b"]]
    d = compute_b3_decision("ex_contra", claims, scores, clusters)
    assert d.winning_cluster == ["agent_a", "agent_c"]


# --- 12. Gold-blindness (mandatory) ---

def test_decision_function_signature_is_gold_answer_agnostic():
    import inspect
    params = list(inspect.signature(compute_b3_decision).parameters)
    assert "gold_answers" not in params and "wrong_answers" not in params
    params2 = list(inspect.signature(score_evidence_quality).parameters)
    assert "gold_answers" not in params2 and "wrong_answers" not in params2


def test_decision_is_unchanged_across_different_gold_answer_worlds():
    """End-to-end proof: compute the SAME B3 decision, then evaluate it
    against two deliberately different, even contradictory, gold-answer
    sets. The decision object (b3_claim, winning_cluster, decision_type,
    cluster_weights) must be byte-identical -- only the downstream
    `correct` label evaluate_single_answer produces may differ."""
    claims = {"agent_a": "Paris", "agent_b": "Paris", "agent_c": "London"}
    scores = {"agent_a": 0.8, "agent_b": 0.3, "agent_c": 0.9}
    clusters = [["agent_a", "agent_b"], ["agent_c"]]

    d1 = compute_b3_decision("ex_gb", claims, scores, clusters)
    d2 = compute_b3_decision("ex_gb", claims, scores, clusters)
    assert d1.to_dict() == d2.to_dict()

    # Same decision object, evaluated against two contradictory gold worlds:
    eval_world_1 = evaluate_single_answer(d1.b3_claim, gold_answers=["Paris"], wrong_answers=["London"])
    eval_world_2 = evaluate_single_answer(d1.b3_claim, gold_answers=["London"], wrong_answers=["Paris"])
    assert eval_world_1["correct"] != eval_world_2["correct"]  # evaluation genuinely differs...
    # ...while the decision itself was computed identically, before either
    # gold world was even constructed.
    assert d1.winning_cluster == ["agent_a", "agent_b"]
    assert d1.b3_claim == "Paris"
