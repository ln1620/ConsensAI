"""B2 -- confidence-weighted vote over Phase 5's precomputed claim
clusters. No new model or NLI calls: reuses Phase 4 claims/confidence and
Phase 5 clusters exactly as produced.

RESEARCH_PLAN.md defines B2 only as "confidence-weighted vote (self-reported
`s_i`)" -- no aggregation formula and no calibration procedure. This is a
Phase 7 methodological decision, flagged explicitly (see the Phase 7
report for the full reasoning):

  weight(cluster) = sum of RAW self-reported confidence (1-10, as logged in
  Phase 4, unmodified) over the active agents in that cluster. Highest
  total weight wins. This is the standard "weighted majority vote" reading
  -- each agent casts a vote whose weight is its confidence, not a
  calibrated or adjusted score. Explicitly NOT calibration: "self-reported
  s_i" in the plan is taken literally.

  Alternative considered and NOT used: mean confidence per cluster (removes
  the "more supporters = more weight" property entirely, a materially
  different rule). Sum was chosen as the smaller, more standard deviation
  from B1 -- it isolates "does confidence change the outcome" from "does
  cluster size stop mattering", which mean-weighting would conflate.

Everything else mirrors B1 exactly, for the same reasons B1 documented:
  - Abstaining agents (empty/whitespace claim) are dropped from the vote,
    not counted as a distinct claim.
  - No majority-equivalent invented threshold: the highest-weighted
    cluster wins outright (this "does allow" ties, handled explicitly
    below -- unlike B1, there's no >N/2 floor here because weight, unlike
    a plain count, has no natural halfway point to require).
  - A strict tie in total weight between two or more clusters -> NO
    DECISION (abstain). Ties are not broken by any secondary signal (that
    would silently reintroduce an unweighted tiebreak into a supposedly
    weighted mechanism).
  - partial_entailment / unrelated / contradiction relations never
    contribute to a cluster (inherited from Phase 5, unchanged).

One deliberate departure from B1: the representative claim text for a
winning cluster is the claim of the HIGHEST-CONFIDENCE agent within that
cluster (ties within the cluster broken by the same fixed priority order
used everywhere else in this project), not a fixed agent-priority order
regardless of confidence. B1 had no confidence signal to prefer one member
over another, so an arbitrary fixed order was the least-assumption choice;
B2 has exactly that signal already, so ignoring it here would be
inconsistent with the mechanism's own premise.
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
class B2Decision:
    example_id: str
    active_agents: list[str]
    n_active: int
    cluster_weights: dict[str, float] = field(default_factory=dict)
    winning_cluster: list[str] | None = None
    decision_type: str = DECISION_ALL_ABSTAINED
    b2_claim: str = ""
    representative_agent: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def compute_b2_decision(
    example_id: str,
    claims: dict[str, str],
    confidences: dict[str, float],
    clusters: list[list[str]],
) -> B2Decision:
    active_agents = [a for a, c in claims.items() if c.strip()]
    n_active = len(active_agents)

    if n_active == 0:
        return B2Decision(example_id, [], 0, {}, None, DECISION_ALL_ABSTAINED, "", None)

    if n_active == 1:
        only = active_agents[0]
        return B2Decision(
            example_id, active_agents, 1, {only: confidences[only]},
            [only], DECISION_TRIVIAL_SINGLE, claims[only], only,
        )

    active_set = set(active_agents)
    filtered_clusters = [[a for a in cluster if a in active_set] for cluster in clusters]
    filtered_clusters = [c for c in filtered_clusters if c]

    cluster_weights = [sum(confidences[a] for a in c) for c in filtered_clusters]
    cluster_weight_map = {
        ",".join(sorted(c)): w for c, w in zip(filtered_clusters, cluster_weights)
    }

    max_w = max(cluster_weights)
    winners = [c for c, w in zip(filtered_clusters, cluster_weights) if w == max_w]

    if len(winners) > 1:
        return B2Decision(example_id, active_agents, n_active, cluster_weight_map, None, DECISION_TIE, "", None)

    winning_cluster = winners[0]
    best_conf = max(confidences[a] for a in winning_cluster)
    tied_top = [a for a in winning_cluster if confidences[a] == best_conf]
    representative = next(a for a in AGENT_PRIORITY_ORDER if a in tied_top)

    decision_type = DECISION_UNANIMOUS if len(winning_cluster) == n_active else DECISION_WEIGHTED
    return B2Decision(
        example_id, active_agents, n_active, cluster_weight_map,
        winning_cluster, decision_type, claims[representative], representative,
    )
