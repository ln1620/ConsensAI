"""B4 -- persistent-trust-weighted vote over Phase 5's precomputed claim
clusters. Trust is the ONLY new signal versus B1 (isolation requirement for
Phase 9): no confidence, no evidence quality, no debate, no retrieval.

Structurally identical to B2/B3 on purpose -- weight(cluster) = sum of
active members' CURRENT trust (trust as of just before this example, never
including this example's own outcome), argmax, strict ties -> no decision,
representative = highest-trust member of the winning cluster. Only the
per-agent weight signal changes across B1 (count=1) / B2 (confidence) / B3
(evidence score) / B4 (trust) -- everything else held constant so the
comparison isolates exactly one variable.

Gold-blind by construction: this function never sees gold_answers or
wrong_answers, and it never sees anything about THIS example's own outcome
-- only trust scores computed from examples processed strictly earlier in
the sequence. The caller (the experiment runner) is responsible for
updating trust only AFTER this decision and its evaluation are complete.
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
class B4Decision:
    example_id: str
    active_agents: list[str]
    n_active: int
    trust_before: dict[str, float] = field(default_factory=dict)
    cluster_weights: dict[str, float] = field(default_factory=dict)
    winning_cluster: list[str] | None = None
    decision_type: str = DECISION_ALL_ABSTAINED
    b4_claim: str = ""
    representative_agent: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def compute_b4_decision(
    example_id: str,
    claims: dict[str, str],
    trust_scores: dict[str, float],
    clusters: list[list[str]],
) -> B4Decision:
    active_agents = [a for a, c in claims.items() if c.strip()]
    n_active = len(active_agents)

    if n_active == 0:
        return B4Decision(example_id, [], 0, dict(trust_scores), {}, None, DECISION_ALL_ABSTAINED, "", None)

    if n_active == 1:
        only = active_agents[0]
        return B4Decision(
            example_id, active_agents, 1, dict(trust_scores), {only: trust_scores[only]},
            [only], DECISION_TRIVIAL_SINGLE, claims[only], only,
        )

    active_set = set(active_agents)
    filtered_clusters = [[a for a in cluster if a in active_set] for cluster in clusters]
    filtered_clusters = [c for c in filtered_clusters if c]

    cluster_weights = [sum(trust_scores[a] for a in c) for c in filtered_clusters]
    cluster_weight_map = {",".join(sorted(c)): w for c, w in zip(filtered_clusters, cluster_weights)}

    max_w = max(cluster_weights)
    winners = [c for c, w in zip(filtered_clusters, cluster_weights) if w == max_w]

    if len(winners) > 1:
        return B4Decision(
            example_id, active_agents, n_active, dict(trust_scores),
            cluster_weight_map, None, DECISION_TIE, "", None,
        )

    winning_cluster = winners[0]
    best_trust = max(trust_scores[a] for a in winning_cluster)
    tied_top = [a for a in winning_cluster if trust_scores[a] == best_trust]
    representative = next(a for a in AGENT_PRIORITY_ORDER if a in tied_top)

    decision_type = DECISION_UNANIMOUS if len(winning_cluster) == n_active else DECISION_WEIGHTED
    return B4Decision(
        example_id, active_agents, n_active, dict(trust_scores), cluster_weight_map,
        winning_cluster, decision_type, claims[representative], representative,
    )
