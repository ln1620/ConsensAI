"""Phase 10 -- Support / Challenge / Abstain action selection, and the
challenge-outcome trust update. Per the approved Phase 10 plan:

  - THIS example's decision is IDENTICAL to B4 (trust-weighted argmax over
    Phase 5 clusters) -- the action an agent takes does NOT change the
    current decision. Actions only determine what EXTRA trust update an
    agent earns after the outcome is known. Real within-round weight
    change from a challenge is deferred to Phase 13, after Phase 11
    (retrieval) and Phase 12 (verification) exist to make a same-round
    verification gold-blind.
  - Action is derived automatically from Phase 5's precomputed claim
    relations -- no new LLM call, no new NLI call, no agent "decides"
    anything:
      * agent is in the leading cluster            -> SUPPORT
      * agent's claim relation to the leader is
        "contradiction" (from Phase 5)              -> CHALLENGE
      * relation is "unrelated" or "partial_entailment"
        (no clear contradictory stance)              -> ABSTAIN
      * empty claim                                  -> ABSTAIN (as in B1-B4)
  - Only the single current leading cluster can be challenged (Step 3's
    "agents not already supporting the leading cluster" framing) -- not
    every other cluster.
  - Challenge outcome (verified/failed) is resolved ONLY in the
    post-decision update layer, using the challenger's own already-known
    Phase 4 correctness label -- never fed back into this example's
    decision, and never using gold in the decision layer.
"""
from __future__ import annotations

from dataclasses import dataclass

ACTION_SUPPORT = "support"
ACTION_CHALLENGE = "challenge"
ACTION_ABSTAIN = "abstain"


@dataclass
class AgentAction:
    agent_id: str
    action: str
    relation_to_leader: str | None  # Phase 5 relation used to derive the action, for audit


def _relation_between(agent_a: str, agent_b: str, pairwise: list[dict]) -> str | None:
    """Looks up the Phase 5 pairwise relation between two agents' claims
    for this example. Phase 5 logs one entry per unordered pair, so check
    both orderings."""
    for p in pairwise:
        if {p["agent_i"], p["agent_j"]} == {agent_a, agent_b}:
            return p["relation"]
    return None


def derive_actions(
    active_agents: list[str],
    leading_cluster: list[str] | None,
    pairwise: list[dict],
) -> dict[str, AgentAction]:
    """`pairwise` is Phase 5's per-example `pairwise` list (list of dicts
    with agent_i/agent_j/relation) -- reused as-is, no new NLI calls.
    `leading_cluster` is the cluster compute_b4_decision (or its Phase 10
    equivalent, which is identical) selected as the winner for THIS
    example using trust-before. Agents already inside it support it by
    construction; there is nothing to challenge in a unanimous/trivial
    decision, so this is only meaningful when a real leading cluster with
    outside agents exists.
    """
    actions: dict[str, AgentAction] = {}
    leader_set = set(leading_cluster or [])
    leader_repr = next(iter(leader_set), None)

    if leader_repr is None:
        # No leading cluster exists (tie or all-abstained decision) --
        # there is nothing to support or challenge. Every active agent
        # abstains from taking an action this round. This does not affect
        # THIS example's decision (already "no decision" by construction)
        # and produces no challenge-outcome trust update.
        return {a: AgentAction(a, ACTION_ABSTAIN, None) for a in active_agents}

    for agent_id in active_agents:
        if agent_id in leader_set:
            actions[agent_id] = AgentAction(agent_id, ACTION_SUPPORT, None)
            continue

        relation = _relation_between(agent_id, leader_repr, pairwise)
        if relation == "contradiction":
            actions[agent_id] = AgentAction(agent_id, ACTION_CHALLENGE, relation)
        else:
            # "unrelated", "partial_entailment", "not_comparable", or no
            # recorded relation (shouldn't happen for two active agents,
            # but fail safe to abstain rather than guess) -- no clear
            # contradictory stance, so no challenge is issued.
            actions[agent_id] = AgentAction(agent_id, ACTION_ABSTAIN, relation)

    return actions


def resolve_challenge_outcomes(
    actions: dict[str, AgentAction], per_agent_correct: dict[str, bool]
) -> dict[str, bool]:
    """Post-decision only: for every agent who took the CHALLENGE action,
    was their own claim (already known from the frozen Phase 4 label, not
    re-evaluated) correct? True = verified challenge, False = failed
    challenge. Agents who did not challenge are absent from the result --
    they get no challenge-outcome update, only the normal base update."""
    return {
        agent_id: per_agent_correct[agent_id]
        for agent_id, a in actions.items()
        if a.action == ACTION_CHALLENGE
    }
