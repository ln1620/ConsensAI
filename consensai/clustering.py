"""Claim clustering: given several agents' claims for one question, decide
which pairs are equivalent, contradictory, one-directionally related
(partial entailment — logged, never silently forced into equivalent or
contradiction), unrelated, or not comparable (an empty/abstained claim).

Two-stage relation check per pair, in order:
  1. Lexical (answer_matches, the same normalized-substring function
     already used to score claims against gold answers in evaluation.py).
     Empirically necessary, not just an optimization: cross-encoder/nli
     -deberta-v3-base classifies clearly-superset pairs like "4,411" vs
     "4,411 people" as NEUTRAL (87.7% confidence), not entailment — see
     RESEARCH_PLAN.md Phase 5 report. The lexical check catches these
     before NLI gets a chance to miss them, and is cheap enough (no model
     call) to always run first.
  2. NLI, bidirectional, only for pairs the lexical check doesn't resolve.
     Both directions are checked because entailment is not symmetric (e.g.
     "The company lost customers." does not entail "Customer demand
     decreased." even though the reverse does) — collapsing that asymmetry
     into a single same/different verdict would misrepresent what the
     model actually found.

This module is deliberately the only thing later phases depend on for
"do these claims agree" — majority vote, confidence weighting, evidence
scoring, trust, challenge/support, multi-round debate, and adaptive
stopping all consume ClusterResult, not raw claim strings.
"""
from __future__ import annotations

from dataclasses import dataclass

from consensai.evaluation import answer_matches
from consensai.nli import NLIClassifier, NLIResult

RELATION_EQUIVALENT = "equivalent"
RELATION_CONTRADICTION = "contradiction"
RELATION_PARTIAL_ENTAILMENT = "partial_entailment"
RELATION_UNRELATED = "unrelated"
RELATION_NOT_COMPARABLE = "not_comparable"


@dataclass
class PairwiseRelation:
    agent_i: str
    agent_j: str
    claim_i: str
    claim_j: str
    relation: str
    method: str  # "lexical" | "nli" | "empty"
    fwd: NLIResult | None = None
    bwd: NLIResult | None = None

    def to_dict(self) -> dict:
        return {
            "agent_i": self.agent_i, "agent_j": self.agent_j,
            "claim_i": self.claim_i, "claim_j": self.claim_j,
            "relation": self.relation, "method": self.method,
            "fwd": {"label": self.fwd.label, "probs": self.fwd.probs} if self.fwd else None,
            "bwd": {"label": self.bwd.label, "probs": self.bwd.probs} if self.bwd else None,
        }


@dataclass
class ClusterResult:
    example_id: str
    claims: dict[str, str]
    pairwise: list[PairwiseRelation]
    clusters: list[list[str]]
    has_conflict: bool
    has_contradiction: bool
    has_partial_entailment: bool

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "claims": self.claims,
            "pairwise": [p.to_dict() for p in self.pairwise],
            "clusters": self.clusters,
            "has_conflict": self.has_conflict,
            "has_contradiction": self.has_contradiction,
            "has_partial_entailment": self.has_partial_entailment,
        }


def _relate_pair(
    claim_i: str, claim_j: str, nli: NLIClassifier
) -> tuple[str, str, NLIResult | None, NLIResult | None]:
    if not claim_i.strip() or not claim_j.strip():
        return RELATION_NOT_COMPARABLE, "empty", None, None

    if answer_matches(claim_i, claim_j) or answer_matches(claim_j, claim_i):
        return RELATION_EQUIVALENT, "lexical", None, None

    fwd = nli.classify(claim_i, claim_j)
    bwd = nli.classify(claim_j, claim_i)

    if fwd.label == "contradiction" or bwd.label == "contradiction":
        return RELATION_CONTRADICTION, "nli", fwd, bwd
    if fwd.label == "entailment" and bwd.label == "entailment":
        return RELATION_EQUIVALENT, "nli", fwd, bwd
    if fwd.label == "entailment" or bwd.label == "entailment":
        return RELATION_PARTIAL_ENTAILMENT, "nli", fwd, bwd
    return RELATION_UNRELATED, "nli", fwd, bwd


def cluster_claims(example_id: str, claims: dict[str, str], nli: NLIClassifier) -> ClusterResult:
    """`claims`: agent_id -> claim string. Order-independent."""
    agent_ids = list(claims.keys())
    parent = {a: a for a in agent_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    def union(x: str, y: str) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    pairwise = []
    has_contradiction = False
    has_partial = False
    for i in range(len(agent_ids)):
        for j in range(i + 1, len(agent_ids)):
            a, b = agent_ids[i], agent_ids[j]
            relation, method, fwd, bwd = _relate_pair(claims[a], claims[b], nli)
            pairwise.append(PairwiseRelation(a, b, claims[a], claims[b], relation, method, fwd, bwd))
            if relation == RELATION_EQUIVALENT:
                union(a, b)
            elif relation == RELATION_CONTRADICTION:
                has_contradiction = True
            elif relation == RELATION_PARTIAL_ENTAILMENT:
                has_partial = True

    groups: dict[str, list[str]] = {}
    for a in agent_ids:
        groups.setdefault(find(a), []).append(a)
    clusters = list(groups.values())

    return ClusterResult(
        example_id=example_id,
        claims=claims,
        pairwise=pairwise,
        clusters=clusters,
        has_conflict=len(clusters) > 1,
        has_contradiction=has_contradiction,
        has_partial_entailment=has_partial,
    )
