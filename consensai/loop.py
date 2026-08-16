"""Phase 13 -- the first integrated, bounded multi-round decision loop,
connecting Phase 9 (trust) + Phase 10 (support/challenge/abstain) +
Phase 11 (targeted retrieval) + Phase 12 (verification) into one
same-round decision mechanism. See the Phase 13 report for the full
ambiguity resolution; summarized here in the code:

SAME-ROUND EFFECT: RESEARCH_PLAN.md specifies no magnitude for "a verified
challenge subtracts weight from the challenged cluster." The smallest
defensible rule requiring no invented number: VERIFIED_CHALLENGER removes
the ENTIRE leading cluster from consideration (not a partial penalty), and
the decision is recomputed via compute_b4_decision -- reused unchanged --
over the remaining clusters. VERIFIED_LEADER and UNRESOLVED never change
the round's decision.

ELIMINATION PERSISTS ACROSS ROUNDS within one example: once a cluster is
verified-challenged out, it stays out for the rest of that example's
rounds -- each round computes its decision over the shrinking
`eligible_clusters` set, not the full original set. This is what makes
round 2+ meaningful at all: since trust does not change within an example
(only between examples), re-running compute_b4_decision over the FULL,
unmodified cluster set would just reproduce round 1's result. Each round
either eliminates exactly one cluster (bounded progress) or stops -- so
termination is guaranteed both by shrinking eligible_clusters and by the
MAX_ROUNDS hard cap.

STOPPING: a round that eliminates nothing is final. Bounded by
MAX_ROUNDS=4 regardless.

TRUST: verification NEVER updates the TrustStore -- only the base
per-example update (Phase 9) and the challenge-outcome pseudo-observation
(Phase 10, keyed to the challenger's own actual correctness) do, exactly
as those phases defined. Verification quality and actual correctness stay
separate signals.

GOLD-BLINDNESS: every decision-making function here takes no gold-derived
parameter. Gold is used only by the caller, strictly after a round's
decision is finalized.
"""
from __future__ import annotations

from dataclasses import dataclass

from consensai.baselines.challenge import ACTION_CHALLENGE, derive_actions
from consensai.baselines.persistent_trust import compute_b4_decision
from consensai.retrieval import find_new_evidence
from consensai.verification import VERIFIED_CHALLENGER, verify_challenge

MAX_ROUNDS = 4


@dataclass
class ChallengeEvent:
    challenger: str
    leader: str
    source: str  # "frozen_phase11" | "phase13_derived"
    scored_documents: list[dict]
    verification_verdict: str
    verification_reason: str | None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class RoundState:
    round_number: int
    active_agents: list[str]
    trust_before: dict[str, float]
    eligible_clusters_at_start: list[list[str]]
    pre_challenge_winning_cluster: list[str] | None
    pre_challenge_decision_type: str
    pre_challenge_claim: str
    cluster_weights: dict[str, float]
    actions: dict[str, str]
    challenge_events: list[ChallengeEvent]
    same_round_effect_applied: bool
    post_challenge_winning_cluster: list[str] | None
    post_challenge_decision_type: str
    round_claim: str
    decision_changed_this_round: bool

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["challenge_events"] = [c.to_dict() for c in self.challenge_events]
        return d


@dataclass
class ExampleResult:
    example_id: str
    rounds: list[RoundState]
    final_claim: str
    final_winning_cluster: list[str] | None
    final_decision_type: str
    n_rounds_used: int
    stopping_reason: str

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "rounds": [r.to_dict() for r in self.rounds],
            "final_claim": self.final_claim,
            "final_winning_cluster": self.final_winning_cluster,
            "final_decision_type": self.final_decision_type,
            "n_rounds_used": self.n_rounds_used,
            "stopping_reason": self.stopping_reason,
        }


class EvidenceProvider:
    """Looks up Phase 11's frozen (challenger, leader) pairs first; only
    computes genuinely new (challenger, new-leader) pairs -- reached only
    after a same-round elimination -- using Phase 11/12's exact frozen
    methodology, unchanged. Tracks how many new NLI calls this required,
    for honest reporting."""

    def __init__(self, phase11_records: list[dict], documents: list[str], nli):
        self._frozen = {
            (r["example_id"], r["challenger"], r["leader"]): r for r in phase11_records
        }
        self._documents = documents
        self._nli = nli
        self.n_new_nli_calls = 0

    def get(
        self, example_id: str, challenger: str, leader: str,
        challenger_claim: str, leader_claim: str,
        cited_by_challenger: list[int], cited_by_leader: list[int],
    ) -> tuple[list[dict], str]:
        key = (example_id, challenger, leader)
        if key in self._frozen:
            return self._frozen[key]["scored_documents"], "frozen_phase11"

        result = find_new_evidence(
            example_id, challenger, leader, challenger_claim, leader_claim,
            cited_by_challenger, cited_by_leader, self._documents, self._nli,
        )
        self.n_new_nli_calls += 2 * len(result.new_evidence_pool)
        return [d.to_dict() for d in result.scored_documents], "phase13_derived"


def run_round(
    round_number: int,
    example_id: str,
    claims: dict[str, str],
    trust_before: dict[str, float],
    eligible_clusters: list[list[str]],
    pairwise: list[dict],
    evidence_cited: dict[str, list[int]],
    evidence_provider: EvidenceProvider,
    enable_verification_effect: bool,
) -> RoundState:
    """One round, over whatever `eligible_clusters` remain after prior
    rounds' eliminations (== the full cluster list on round 1). Gold
    -blind: no gold-derived parameter anywhere in this signature."""
    pre_decision = compute_b4_decision(example_id, claims, trust_before, eligible_clusters)
    active_agents = pre_decision.active_agents

    actions = derive_actions(active_agents, pre_decision.winning_cluster, pairwise)

    challenge_events: list[ChallengeEvent] = []
    for agent_id, action in actions.items():
        if action.action != ACTION_CHALLENGE:
            continue
        # Must match Phase 10/11/12's "leader" identity exactly: the
        # AGENT_PRIORITY_ORDER-based representative_agent, NOT an
        # arbitrary element of the winning_cluster list (its order comes
        # from Phase 5's union-find and is not priority-ordered).
        leader_agent = pre_decision.representative_agent
        scored_documents, source = evidence_provider.get(
            example_id, agent_id, leader_agent,
            claims[agent_id], claims[leader_agent],
            evidence_cited.get(agent_id, []), evidence_cited.get(leader_agent, []),
        )
        verdict = verify_challenge(example_id, agent_id, leader_agent, scored_documents)
        challenge_events.append(ChallengeEvent(
            challenger=agent_id, leader=leader_agent, source=source,
            scored_documents=scored_documents,
            verification_verdict=verdict.verdict, verification_reason=verdict.unresolved_reason,
        ))

    same_round_effect_applied = False
    post_decision = pre_decision
    if enable_verification_effect and pre_decision.winning_cluster:
        verified_against_leader = any(
            e.verification_verdict == VERIFIED_CHALLENGER for e in challenge_events
        )
        if verified_against_leader:
            remaining_clusters = [c for c in eligible_clusters if c != pre_decision.winning_cluster]
            post_decision = compute_b4_decision(example_id, claims, trust_before, remaining_clusters)
            same_round_effect_applied = True

    decision_changed = post_decision.winning_cluster != pre_decision.winning_cluster

    return RoundState(
        round_number=round_number,
        active_agents=active_agents,
        trust_before=trust_before,
        eligible_clusters_at_start=eligible_clusters,
        pre_challenge_winning_cluster=pre_decision.winning_cluster,
        pre_challenge_decision_type=pre_decision.decision_type,
        pre_challenge_claim=pre_decision.b4_claim,
        cluster_weights=pre_decision.cluster_weights,
        actions={a: act.action for a, act in actions.items()},
        challenge_events=challenge_events,
        same_round_effect_applied=same_round_effect_applied,
        post_challenge_winning_cluster=post_decision.winning_cluster,
        post_challenge_decision_type=post_decision.decision_type,
        round_claim=post_decision.b4_claim,
        decision_changed_this_round=decision_changed,
    )


def run_example(
    example_id: str,
    claims: dict[str, str],
    trust_before: dict[str, float],
    clusters: list[list[str]],
    pairwise: list[dict],
    evidence_cited: dict[str, list[int]],
    evidence_provider: EvidenceProvider,
    enable_verification_effect: bool = True,
    max_rounds: int = MAX_ROUNDS,
) -> ExampleResult:
    """Runs up to max_rounds rounds for one example. Trust is held
    constant across all rounds of this example (per the leakage
    discipline -- it only updates BETWEEN examples, handled by the
    caller). Gold-blind throughout."""
    rounds: list[RoundState] = []
    eligible_clusters = clusters
    stopping_reason = "max_rounds"

    for round_number in range(1, max_rounds + 1):
        round_state = run_round(
            round_number, example_id, claims, trust_before, eligible_clusters, pairwise,
            evidence_cited, evidence_provider, enable_verification_effect,
        )
        rounds.append(round_state)

        if not round_state.challenge_events:
            stopping_reason = "no_actionable_challenge"
            break
        if not round_state.same_round_effect_applied:
            stopping_reason = "round_did_not_change_decision"
            break
        # A cluster was eliminated -- persist that for the next round.
        eligible_clusters = [
            c for c in eligible_clusters if c != round_state.pre_challenge_winning_cluster
        ]
        if round_number == max_rounds:
            stopping_reason = "max_rounds"

    final_round = rounds[-1]
    return ExampleResult(
        example_id=example_id,
        rounds=rounds,
        final_claim=final_round.round_claim,
        final_winning_cluster=final_round.post_challenge_winning_cluster,
        final_decision_type=final_round.post_challenge_decision_type,
        n_rounds_used=len(rounds),
        stopping_reason=stopping_reason,
    )
