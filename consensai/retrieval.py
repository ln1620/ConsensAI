"""Phase 11 -- targeted retrieval for challenge events identified by
Phase 10. Reuses the already-installed Phase 5/8 NLI classifier
(cross-encoder/nli-deberta-v3-base). No new model, no BM25/TF-IDF/
embeddings, no LLM-generated query, no external search.

Critical fact discovered before implementation (see the Phase 11 plan):
Phase 4 pooled ALL of a question's documents identically for every agent
-- nothing was ever partitioned. So "new evidence" here does not mean
"unseen by the agents"; it means "not cited by either the challenger or
the leader in their structured Phase 4 output":

    new_evidence_pool(example) = all_documents(example)
                                  - evidence_cited(challenger)
                                  - evidence_cited(leader)

The challenger's claim is used AS-IS as the NLI hypothesis when scoring
against the challenger's side -- no question text, no leader claim, no
other text appended. The leader's claim is used the same way, separately,
for the leader-side scores. This mirrors Phase 8's evidence-scoring
pattern exactly, just applied to the uncited subset instead of the cited
one.

Structurally gold-blind: this module's functions take only document text,
claim text, and citation index lists. No parameter here is, or could be,
gold_answers / wrong_answers / a correctness label.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from consensai.nli import NLIClassifier


@dataclass
class DocumentScore:
    doc_index: int
    entailment_vs_challenger: float
    contradiction_vs_challenger: float
    entailment_vs_leader: float
    contradiction_vs_leader: float

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class RetrievalResult:
    example_id: str
    challenger: str
    leader: str
    cited_by_challenger: list[int]
    cited_by_leader: list[int]
    already_cited_filtered: list[int]
    new_evidence_pool: list[int]
    scored_documents: list[DocumentScore] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "challenger": self.challenger,
            "leader": self.leader,
            "cited_by_challenger": self.cited_by_challenger,
            "cited_by_leader": self.cited_by_leader,
            "already_cited_filtered": self.already_cited_filtered,
            "new_evidence_pool": self.new_evidence_pool,
            "scored_documents": [d.to_dict() for d in self.scored_documents],
        }


def compute_new_evidence_pool(
    n_documents: int, cited_by_challenger: list[int], cited_by_leader: list[int]
) -> tuple[list[int], list[int]]:
    """Index-only computation, no document text touched. Returns
    (new_evidence_pool, already_cited_filtered), both sorted for
    determinism. A document cited by BOTH agents is filtered exactly
    once (set union), not double-counted."""
    all_indices = set(range(n_documents))
    cited = (set(cited_by_challenger) | set(cited_by_leader)) & all_indices
    new_pool = sorted(all_indices - cited)
    already_cited_filtered = sorted(cited)
    return new_pool, already_cited_filtered


def find_new_evidence(
    example_id: str,
    challenger: str,
    leader: str,
    challenger_claim: str,
    leader_claim: str,
    cited_by_challenger: list[int],
    cited_by_leader: list[int],
    documents: list[str],
    nli: NLIClassifier,
) -> RetrievalResult:
    new_pool, already_cited_filtered = compute_new_evidence_pool(
        len(documents), cited_by_challenger, cited_by_leader
    )

    scored_documents: list[DocumentScore] = []
    if new_pool:
        # Premise = candidate document text; hypothesis = the claim
        # itself, unmodified -- no query construction of any kind.
        challenger_pairs = [(documents[i], challenger_claim) for i in new_pool]
        leader_pairs = [(documents[i], leader_claim) for i in new_pool]
        challenger_results = nli.classify_batch(challenger_pairs)
        leader_results = nli.classify_batch(leader_pairs)
        for i, cr, lr in zip(new_pool, challenger_results, leader_results):
            scored_documents.append(DocumentScore(
                doc_index=i,
                entailment_vs_challenger=cr.probs["entailment"],
                contradiction_vs_challenger=cr.probs["contradiction"],
                entailment_vs_leader=lr.probs["entailment"],
                contradiction_vs_leader=lr.probs["contradiction"],
            ))

    return RetrievalResult(
        example_id=example_id, challenger=challenger, leader=leader,
        cited_by_challenger=cited_by_challenger, cited_by_leader=cited_by_leader,
        already_cited_filtered=already_cited_filtered, new_evidence_pool=new_pool,
        scored_documents=scored_documents,
    )
