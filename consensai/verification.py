"""Phase 12 -- turns Phase 11's retrieval scores into a deterministic,
gold-blind, conservative verification verdict per challenge:
VERIFIED_CHALLENGER, VERIFIED_LEADER, or UNRESOLVED.

Threshold methodology (full reasoning in the Phase 12 report):
RESEARCH_PLAN.md specifies no verification formula. Chosen rule, smallest
defensible given Phase 11's own score distribution -- NOT gold, NOT tuned
to correctness (there is no separate calibration set of challenge events,
so this is explicitly an EXPLORATORY, distribution-derived threshold, not
an independently-validated calibrated one):

  ENTAILMENT_FLOOR = 0.6476, the pooled 95th percentile of all 804 Phase 11
  entailment scores (challenger-side and leader-side pooled together, one
  shared threshold for both sides so neither side gets an easier bar).
  This sits exactly at the natural gap in the distribution: ~90% of scores
  sit near zero, and a small, well-separated tail runs from ~0.4 to ~0.99 --
  this floor sits just inside that tail, not at an arbitrary round number.

A document "strongly supports" side X only if BOTH:
  (a) entailment_vs_X is the argmax of {entailment, contradiction, neutral}
      for that side -- the same convention Phase 5 already uses for
      claim-vs-claim relations, applied here to evidence-vs-claim; and
  (b) entailment_vs_X >= ENTAILMENT_FLOOR.
(a) alone is not sufficient: Phase 11's data showed entailment can "win" a
near-uniform three-way split (e.g. 0.42/0.30/0.28), which is not strong
evidence by any reasonable reading -- exactly the "high entailment != truth"
caution this phase was asked to respect.

Flagged design choice: contradiction of one side is NOT, by itself, treated
as support for the other, symmetric between both sides. The literal
"VERIFIED_LEADER ... support ... and/or contradiction of the challenger"
phrasing would make this asymmetric between the two verdicts; resolved
conservatively and symmetrically instead -- refuting one claim doesn't, on
its own, establish an unconsidered alternative is the specific claim in
question (RAMDocs questions often have more than two valid answers).
Contradiction signal is still reported as its own diagnostic category by
the run script, just never decisive on its own here.
"""
from __future__ import annotations

from dataclasses import dataclass

VERIFIED_CHALLENGER = "VERIFIED_CHALLENGER"
VERIFIED_LEADER = "VERIFIED_LEADER"
UNRESOLVED = "UNRESOLVED"

ENTAILMENT_FLOOR = 0.6476  # pooled p95 of Phase 11's 804 entailment scores -- see module docstring

UNRESOLVED_NO_NEW_EVIDENCE = "no_new_evidence"
UNRESOLVED_WEAK_OR_NEUTRAL = "weak_or_neutral"
UNRESOLVED_CONFLICTING = "conflicting_strong_evidence"


@dataclass
class DocumentStance:
    doc_index: int
    strongly_supports_challenger: bool
    strongly_supports_leader: bool

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class VerificationResult:
    example_id: str
    challenger: str
    leader: str
    verdict: str
    unresolved_reason: str | None
    supporting_documents_challenger: list[int]
    supporting_documents_leader: list[int]
    n_documents_scored: int

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def _strongly_supports(entailment: float, contradiction: float, floor: float = ENTAILMENT_FLOOR) -> bool:
    neutral = 1.0 - entailment - contradiction
    is_argmax = entailment > contradiction and entailment > neutral
    return is_argmax and entailment >= floor


def classify_document_stance(doc: dict) -> DocumentStance:
    """`doc` is one of Phase 11's scored_documents entries: doc_index,
    entailment_vs_challenger, contradiction_vs_challenger,
    entailment_vs_leader, contradiction_vs_leader. Gold-blind: touches
    only those numeric fields."""
    return DocumentStance(
        doc_index=doc["doc_index"],
        strongly_supports_challenger=_strongly_supports(
            doc["entailment_vs_challenger"], doc["contradiction_vs_challenger"]
        ),
        strongly_supports_leader=_strongly_supports(
            doc["entailment_vs_leader"], doc["contradiction_vs_leader"]
        ),
    )


def verify_challenge(
    example_id: str, challenger: str, leader: str, scored_documents: list[dict]
) -> VerificationResult:
    """Structurally gold-blind: takes only the challenge identity (agent
    ids -- carry no gold information) and Phase 11's numeric NLI scores.
    No gold_answers / wrong_answers / correct parameter exists."""
    if not scored_documents:
        return VerificationResult(
            example_id, challenger, leader, UNRESOLVED, UNRESOLVED_NO_NEW_EVIDENCE, [], [], 0
        )

    stances = [classify_document_stance(d) for d in scored_documents]
    supporting_challenger = [s.doc_index for s in stances if s.strongly_supports_challenger]
    supporting_leader = [s.doc_index for s in stances if s.strongly_supports_leader]

    if supporting_challenger and supporting_leader:
        verdict, reason = UNRESOLVED, UNRESOLVED_CONFLICTING
    elif supporting_challenger:
        verdict, reason = VERIFIED_CHALLENGER, None
    elif supporting_leader:
        verdict, reason = VERIFIED_LEADER, None
    else:
        verdict, reason = UNRESOLVED, UNRESOLVED_WEAK_OR_NEUTRAL

    return VerificationResult(
        example_id, challenger, leader, verdict, reason,
        supporting_challenger, supporting_leader, len(scored_documents),
    )
