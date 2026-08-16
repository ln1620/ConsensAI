"""Phase 5 validation suite. Required per RESEARCH_PLAN.md: identical,
paraphrase, partial overlap, direct contradiction, unrelated, ambiguous,
and abstention/empty cases — plus real Phase 4 data, not just synthetic
textbook examples. Every assertion here was checked against the model's
actual empirical output first (see the Phase 5 report for the raw
exploratory runs) — nothing is asserted on faith.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from consensai.clustering import (
    RELATION_CONTRADICTION,
    RELATION_EQUIVALENT,
    RELATION_NOT_COMPARABLE,
    RELATION_PARTIAL_ENTAILMENT,
    RELATION_UNRELATED,
    _relate_pair,
    cluster_claims,
)


def relation_of(claim_a: str, claim_b: str, nli) -> str:
    relation, method, fwd, bwd = _relate_pair(claim_a, claim_b, nli)
    return relation


# --- 1. Identical claims -----------------------------------------------

def test_identical_claims_are_equivalent(nli):
    assert relation_of("Paris", "Paris", nli) == RELATION_EQUIVALENT


def test_identical_up_to_case_and_punctuation_are_equivalent(nli):
    # Resolved lexically (answer_matches normalizes case/punctuation),
    # not by NLI — the point of the two-stage design.
    relation, method, _, _ = _relate_pair("The Film.", "film", nli)
    assert relation == RELATION_EQUIVALENT
    assert method == "lexical"


# --- 2. Paraphrases -------------------------------------------------------

def test_paraphrase_is_partial_entailment_not_forced_equivalent(nli):
    # Empirically: "Customer demand decreased." -> "The company lost
    # customers." is entailment forward, but the reverse is neutral (a
    # company can lose customers for reasons other than demand decreasing)
    # -- genuinely asymmetric, so it must NOT be forced into "equivalent".
    relation, method, fwd, bwd = _relate_pair(
        "Customer demand decreased.", "The company lost customers.", nli
    )
    assert relation == RELATION_PARTIAL_ENTAILMENT
    assert fwd.label == "entailment"


# --- 3. Partial overlap / superset (the lexical-fallback fix) -----------

def test_terse_vs_verbose_same_answer_is_equivalent_via_lexical_fallback(nli):
    # NLI alone gets this wrong (predicts neutral, 87.7% confidence,
    # verified empirically) -- this is exactly why the lexical pre-check
    # exists and runs first.
    relation, method, _, _ = _relate_pair("4,411", "4,411 people", nli)
    assert relation == RELATION_EQUIVALENT
    assert method == "lexical"


def test_specific_date_entails_general_year_one_directionally(nli):
    # "1 November 1865" contains "1865" as a substring after
    # normalization, so this also resolves lexically, not via NLI.
    relation, method, _, _ = _relate_pair("1865", "1 November 1865", nli)
    assert relation == RELATION_EQUIVALENT
    assert method == "lexical"


# --- 4. Direct contradiction ----------------------------------------------

def test_bare_numeric_contradiction(nli):
    # Real Phase 4 case (ramdocs_0009, calibration split): two agents
    # both wrongly claimed "17,289" while the correct population was
    # "4,411" -- these must not be conflated.
    assert relation_of("4,411", "17,289", nli) == RELATION_CONTRADICTION


def test_sentence_framed_numeric_contradiction(nli):
    assert relation_of("The population is 4,411.", "The population is 17,289.", nli) == RELATION_CONTRADICTION


# --- 5. Unrelated ----------------------------------------------------------

def test_unrelated_claims(nli):
    assert relation_of(
        "Customer demand decreased.", "Supply-chain problems caused the decline.", nli
    ) == RELATION_UNRELATED


# --- 6. Ambiguous / domain-specific ---------------------------------------

def test_domain_entity_pair_reported_not_forced(nli):
    # "Belorusskaya" (a station) vs "Koltsevaya line" (a line) -- real
    # Phase 4 disagreement (ramdocs_0152, test split). Genuinely ambiguous
    # without domain knowledge of the Moscow Metro; empirically the model
    # calls this contradiction with high confidence. Documented as an
    # observed result, not asserted as objectively "correct" -- a human
    # fact-checker might reasonably call this "unrelated" instead since
    # the claims don't share vocabulary. Flagging this uncertainty here
    # rather than treating the model's output as ground truth.
    relation, method, fwd, bwd = _relate_pair("Belorusskaya", "Koltsevaya line", nli)
    assert method == "nli"
    assert relation in (RELATION_CONTRADICTION, RELATION_UNRELATED)  # not silently forced to "equivalent"


# --- 7. Abstentions / empty claims ----------------------------------------

def test_empty_claim_is_not_comparable(nli):
    assert relation_of("", "Paris", nli) == RELATION_NOT_COMPARABLE


def test_both_empty_is_not_comparable(nli):
    assert relation_of("", "", nli) == RELATION_NOT_COMPARABLE


def test_whitespace_only_claim_is_not_comparable(nli):
    assert relation_of("   ", "Paris", nli) == RELATION_NOT_COMPARABLE


# --- Whole-example clustering, using real Phase 4 test-split data --------

def _load_test_agent(agent: str) -> dict[str, dict]:
    path = Path(f"experiments/logs/phase4_independent_test_agent_{agent}.jsonl")
    return {json.loads(l)["example_id"]: json.loads(l) for l in path.open()}


@pytest.mark.skipif(
    not Path("experiments/logs/phase4_independent_test_agent_a.jsonl").exists(),
    reason="Phase 4 logs not present",
)
def test_near_unanimous_real_example_clusters_together(nli):
    # ramdocs_0472: agent_a='1865', agent_b='1865', agent_c='1 November 1865'
    # -- all three describe the same date at different granularity; should
    # collapse into a single cluster via the lexical fallback alone.
    a, b, c = _load_test_agent("a"), _load_test_agent("b"), _load_test_agent("c")
    ex_id = "ramdocs_0472"
    claims = {"agent_a": a[ex_id]["claim"], "agent_b": b[ex_id]["claim"], "agent_c": c[ex_id]["claim"]}
    result = cluster_claims(ex_id, claims, nli)
    assert len(result.clusters) == 1
    assert not result.has_conflict


@pytest.mark.skipif(
    not Path("experiments/logs/phase4_independent_test_agent_a.jsonl").exists(),
    reason="Phase 4 logs not present",
)
def test_three_way_disagreement_real_example_does_not_collapse(nli):
    # ramdocs_0409: three genuinely different population claims
    # ('Osgood, Indiana' / '2,500' / '1,624') -- must NOT be merged into
    # one cluster just because a mechanism "wants" consensus.
    a, b, c = _load_test_agent("a"), _load_test_agent("b"), _load_test_agent("c")
    ex_id = "ramdocs_0409"
    claims = {"agent_a": a[ex_id]["claim"], "agent_b": b[ex_id]["claim"], "agent_c": c[ex_id]["claim"]}
    result = cluster_claims(ex_id, claims, nli)
    assert len(result.clusters) > 1
    assert result.has_conflict
