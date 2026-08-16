"""B3 -- evidence-quality-weighted vote over Phase 5's precomputed claim
clusters. No trust, no debate, no retrieval, no rounds. Weight comes from
whether an agent's CITED EVIDENCE actually entails its claim, not from how
many agents agree (B1) or how confident they say they are (B2).

RESEARCH_PLAN.md's formula is w_i = sigma(b1*Entailment + b2*SourceCredibility
+ b3*Freshness + b4*R_i(t)). Per the Phase 8 pre-implementation check (see
the Phase 8 report): SourceCredibility and Freshness have no data to
compute from (RAMDocs documents carry only text/type/answer, no source or
date metadata, and `type` is gold-derived so using it would leak gold
information), and R_i(t) (persistent trust) is explicitly out of scope for
this phase. B3 therefore implements ONLY w_i = Entailment(E_i, c_i) -- a
real, flagged reduction of the plan's formula, not the full mechanism.

No extra sigmoid is applied on top of the NLI softmax output: the plan's
sigma exists to squash an unbounded weighted sum of four terms (including
things with no natural [0,1] range) into a probability-like scale. With
only one term, already a softmax probability in [0,1], an additional
sigmoid would just non-linearly compress an already-bounded value for no
stated benefit -- so the raw entailment probability is used directly.

Aggregation mirrors B1/B2 exactly on purpose, so the experimental
comparison isolates ONLY the weighting signal:
  - weight(cluster) = sum of active members' entailment_score (parallels
    B2's sum of confidence, which parallels B1's count-as-weight-1).
  - Highest-weighted cluster wins; strict ties -> no decision.
  - Abstaining agents (empty claim) dropped from the vote, same as B1/B2.
  - Representative claim text = the highest-evidence-quality agent within
    the winning cluster (parallels B2's highest-confidence-agent rule).
  - partial_entailment / unrelated / contradiction relations between
    CLAIMS never merge a cluster -- inherited unchanged from Phase 5.
"""
from __future__ import annotations

from dataclasses import dataclass, field

AGENT_PRIORITY_ORDER = ["agent_a", "agent_b", "agent_c"]

DECISION_UNANIMOUS = "unanimous"
DECISION_WEIGHTED = "weighted_decision"
DECISION_TRIVIAL_SINGLE = "trivial_single"
DECISION_TIE = "tie_no_decision"
DECISION_ALL_ABSTAINED = "all_abstained"


@dataclass
class B3Decision:
    example_id: str
    active_agents: list[str]
    n_active: int
    cluster_weights: dict[str, float] = field(default_factory=dict)
    winning_cluster: list[str] | None = None
    decision_type: str = DECISION_ALL_ABSTAINED
    b3_claim: str = ""
    representative_agent: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def compute_b3_decision(
    example_id: str,
    claims: dict[str, str],
    evidence_scores: dict[str, float],
    clusters: list[list[str]],
) -> B3Decision:
    active_agents = [a for a, c in claims.items() if c.strip()]
    n_active = len(active_agents)

    if n_active == 0:
        return B3Decision(example_id, [], 0, {}, None, DECISION_ALL_ABSTAINED, "", None)

    if n_active == 1:
        only = active_agents[0]
        return B3Decision(
            example_id, active_agents, 1, {only: evidence_scores[only]},
            [only], DECISION_TRIVIAL_SINGLE, claims[only], only,
        )

    active_set = set(active_agents)
    filtered_clusters = [[a for a in cluster if a in active_set] for cluster in clusters]
    filtered_clusters = [c for c in filtered_clusters if c]

    cluster_weights = [sum(evidence_scores[a] for a in c) for c in filtered_clusters]
    cluster_weight_map = {",".join(sorted(c)): w for c, w in zip(filtered_clusters, cluster_weights)}

    max_w = max(cluster_weights)
    winners = [c for c, w in zip(filtered_clusters, cluster_weights) if w == max_w]

    if len(winners) > 1:
        return B3Decision(example_id, active_agents, n_active, cluster_weight_map, None, DECISION_TIE, "", None)

    winning_cluster = winners[0]
    best_score = max(evidence_scores[a] for a in winning_cluster)
    tied_top = [a for a in winning_cluster if evidence_scores[a] == best_score]
    representative = next(a for a in AGENT_PRIORITY_ORDER if a in tied_top)

    decision_type = DECISION_UNANIMOUS if len(winning_cluster) == n_active else DECISION_WEIGHTED
    return B3Decision(
        example_id, active_agents, n_active, cluster_weight_map,
        winning_cluster, decision_type, claims[representative], representative,
    )
