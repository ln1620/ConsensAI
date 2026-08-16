"""Evidence-quality scoring: does the evidence an agent cited actually
support its claim? Reuses the exact same NLI classifier Phase 5 already
loaded (cross-encoder/nli-deberta-v3-base) -- no new model, no new
package. New computation, not new infrastructure: Phase 5 scored
claim-vs-claim; this scores evidence-vs-claim, a pairing Phase 5 never
computed.

Direction matches RESEARCH_PLAN.md's own notation, `Entailment(E_i, c_i)`:
premise = evidence document text, hypothesis = the agent's claim -- i.e.
"does this evidence entail this claim being true," not the reverse.

Evidence text comes from re-reading the frozen data/ramdocs/RAMDocs_test.jsonl
by the document indices Phase 4 already logged in `evidence_cited`. This is
reading static input data, not regenerating any model call.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from consensai.nli import NLIClassifier


@dataclass
class EvidenceScore:
    entailment_score: float  # max entailment probability across validly-cited docs; 0.0 if none
    contradiction_score: float  # max contradiction probability across validly-cited docs; 0.0 if none
    n_valid_cited: int
    n_invalid_cited: int  # cited indices out of range for the document pool -- logged, not silently dropped
    per_document: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def score_evidence_quality(
    claim: str,
    cited_indices: list[int],
    documents: list[str],
    nli: NLIClassifier,
) -> EvidenceScore:
    if not claim.strip():
        # No claim -> nothing to support. Distinct from "claim with no
        # evidence", which does get scored (as 0.0, see below) rather than
        # skipped -- an unsupported claim is a real, meaningful case, not
        # a missing-data case.
        return EvidenceScore(0.0, 0.0, 0, len(cited_indices), [])

    valid = [i for i in cited_indices if 0 <= i < len(documents)]
    invalid = [i for i in cited_indices if not (0 <= i < len(documents))]

    if not valid:
        return EvidenceScore(0.0, 0.0, 0, len(invalid), [])

    pairs = [(documents[i], claim) for i in valid]
    results = nli.classify_batch(pairs)

    per_document = [
        {
            "doc_index": i,
            "entailment": r.probs["entailment"],
            "contradiction": r.probs["contradiction"],
            "neutral": r.probs["neutral"],
        }
        for i, r in zip(valid, results)
    ]
    entailment_score = max(d["entailment"] for d in per_document)
    contradiction_score = max(d["contradiction"] for d in per_document)

    return EvidenceScore(entailment_score, contradiction_score, len(valid), len(invalid), per_document)
