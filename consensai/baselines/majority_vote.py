"""B1 -- majority vote over Phase 5's precomputed claim-equivalence
clusters. No new model calls of any kind: consumes Phase 4 claims and
Phase 5 clusters exactly as already produced. Deliberately dumb (no
confidence weighting, no trust, no debate, no retrieval, no rounds) --
this is the baseline every later mechanism has to beat, not a preview of
one.

RESEARCH_PLAN.md defines B1 only as "multi-agent, equal-weight majority
vote" -- it does not specify abstention or tie-break behavior at this level
of detail. Everything below is a Phase 6 methodological decision, stated
precisely so it can be checked rather than assumed:

1. Abstaining agents (empty/whitespace claim) are dropped from the vote
   entirely -- an abstention is "this agent did not vote", not "this
   agent's non-answer counts as a distinct claim to disagree with".
   N_active = number of remaining agents.

2. Among active agents, take Phase 5's precomputed clusters (each cluster
   is a list of agent_ids already deemed mutually equivalent), filtered to
   active agents only, and find the largest one.

3. A majority exists iff that cluster's size > N_active / 2. This single
   condition naturally covers all three real cases: 3-of-3 unanimous,
   2-of-3 majority, and the trivial 1-of-1 case when only one agent is
   active -- no separate case-by-case logic needed.

4. No majority (including N_active == 0, everyone abstained) -> B1
   ABSTAINS. It does not fall back to any tiebreak, confidence signal, or
   default/preferred agent. An arbitrary tiebreak would silently
   reintroduce exactly the kind of unjustified preference this baseline
   exists to be free of.

5. When a majority cluster exists, its answer text is the claim of the
   highest-priority agent within it, using a FIXED, gold-blind priority
   order (agent_a, agent_b, agent_c). This choice is arbitrary but
   transparent, applied identically regardless of which answer it
   produces, and rarely changes correctness in practice: agents in the
   same equivalence cluster almost always score identically against gold
   (verified in Phase 5), because cluster membership and gold-matching use
   the same underlying lexical-containment logic.

   partial_entailment and unrelated relations never contribute to a
   cluster -- Phase 5 only unions agents on strict bidirectional
   equivalence -- so they never affect the majority decision here. This is
   inherited directly from Phase 5's already-conservative design, not new
   B1 logic layered on top of it.
"""
from __future__ import annotations

from dataclasses import dataclass

AGENT_PRIORITY_ORDER = ["agent_a", "agent_b", "agent_c"]

MAJORITY_UNANIMOUS = "unanimous"
MAJORITY_CLEAR = "majority"
MAJORITY_TRIVIAL_SINGLE = "trivial_single"
MAJORITY_NONE = "no_majority"
MAJORITY_ALL_ABSTAINED = "all_abstained"


@dataclass
class B1Decision:
    example_id: str
    active_agents: list[str]
    n_active: int
    winning_cluster: list[str] | None
    majority_type: str
    b1_claim: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def compute_b1_decision(
    example_id: str, claims: dict[str, str], clusters: list[list[str]]
) -> B1Decision:
    active_agents = [a for a, c in claims.items() if c.strip()]
    n_active = len(active_agents)

    if n_active == 0:
        return B1Decision(example_id, [], 0, None, MAJORITY_ALL_ABSTAINED, "")

    if n_active == 1:
        only = active_agents[0]
        return B1Decision(example_id, active_agents, 1, [only], MAJORITY_TRIVIAL_SINGLE, claims[only])

    active_set = set(active_agents)
    filtered_clusters = [[a for a in cluster if a in active_set] for cluster in clusters]
    filtered_clusters = [c for c in filtered_clusters if c]
    best = max(filtered_clusters, key=len)

    if len(best) > n_active / 2:
        majority_type = MAJORITY_UNANIMOUS if len(best) == n_active else MAJORITY_CLEAR
        representative = next(a for a in AGENT_PRIORITY_ORDER if a in best)
        return B1Decision(example_id, active_agents, n_active, best, majority_type, claims[representative])

    return B1Decision(example_id, active_agents, n_active, None, MAJORITY_NONE, "")
