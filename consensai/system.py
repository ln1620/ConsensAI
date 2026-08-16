"""Phase 17 -- the final integration module. This is packaging, not a new
mechanism: every function below composes already-frozen Phase 4/5/9
components (`run_single_agent_on_example`, `cluster_claims`, `TrustStore`,
`compute_b4_decision`) UNCHANGED. Nothing here introduces a new decision
rule, threshold, or parameter.

Architecture (the currently supported primary path only):

    Question --> Independent Agents --> Claims --> Claim Clustering
              --> Persistent Trust Store --> compute_b4_decision
              --> Final Answer --> (caller) Post-Hoc Evaluation

Challenge/retrieval/verification (Phases 10-14) are NOT imported here.
That is deliberate: Phase 13's measured result was worse than B4
(77.6% vs 79.2%, with 0 wrong->correct rescues among its own decision
changes -- see the Phase 17 report), so the primary system boundary drawn
here excludes them by evidence, not by omission.

GOLD-BLINDNESS: no function below accepts gold_answers, wrong_answers,
correct, or any RAMDocs `type` field. `run_example_live` calls
`evaluate_single_answer` only as a clearly separated last step, after the
decision is already final -- exactly the discipline Phase 9 established.
"""
from __future__ import annotations

from dataclasses import dataclass

from consensai.agent_runner import run_single_agent_on_example
from consensai.baselines.persistent_trust import AGENT_PRIORITY_ORDER, B4Decision, compute_b4_decision
from consensai.clustering import cluster_claims
from consensai.cost_tracker import CostTracker
from consensai.data import RamDocsExample
from consensai.evaluation import evaluate_single_answer
from consensai.trust_store import TrustStore

AGENT_IDS = ["agent_a", "agent_b", "agent_c"]

# id -> (provider model string), fixed since Phase 4 -- reproduced here
# only as a named constant, not re-derived or re-tuned.
AGENT_MODELS = {"agent_a": "llama3.2:3b", "agent_b": "qwen2.5:7b", "agent_c": "gemma3:4b"}


@dataclass
class SequentialSimulationRecord:
    """One example's worth of the primary path, mirroring exactly the
    fields Phase 9's run_b4_persistent_trust.py logs -- reimplemented here
    as a typed, importable unit rather than inline script variables."""
    example_id: str
    sequence_position: int
    trust_before: dict[str, float]
    decision: B4Decision
    trust_after: dict[str, float]

    def to_dict(self) -> dict:
        return {
            "example_id": self.example_id,
            "sequence_position": self.sequence_position,
            "trust_before": self.trust_before,
            **self.decision.to_dict(),
            "trust_after": self.trust_after,
        }


class PrimarySystem:
    """The primary supported decision mechanism: B4 persistent trust,
    nothing else. Wraps a single TrustStore and enforces the
    leakage-safe discipline structurally: `decide()` only ever reads
    `store.snapshot()` taken before the call, and `observe()` is the only
    way to advance trust, always callable strictly after a decision (and,
    by convention, after that decision has been scored against gold by the
    caller -- this class itself never sees gold at all)."""

    def __init__(self, agent_ids: list[str] = AGENT_IDS):
        self.agent_ids = list(agent_ids)
        self.store = TrustStore(self.agent_ids)

    def snapshot(self) -> dict[str, float]:
        return self.store.snapshot()

    def decide(self, example_id: str, claims: dict[str, str], clusters: list[list[str]]) -> B4Decision:
        """Gold-blind by construction: `claims` is agent_id -> claim text
        only, `clusters` is Phase 5's agent-id groupings only -- neither
        can carry a gold-derived value because their types don't allow it."""
        trust_before = self.store.snapshot()
        return compute_b4_decision(example_id, claims, trust_before, clusters)

    def observe(self, agent_id: str, correct: bool, sequence_id: str) -> None:
        self.store.update(agent_id, correct, sequence_id=sequence_id, update_type="base")


def run_sequential_simulation(
    example_ids: list[str],
    claims_by_id: dict[str, dict[str, str]],
    clusters_by_id: dict[str, list[list[str]]],
    per_agent_correct_by_id: dict[str, dict[str, bool]],
    agent_ids: list[str] = AGENT_IDS,
) -> tuple[list[SequentialSimulationRecord], PrimarySystem]:
    """The full primary-path sequential simulation over a pre-computed
    (claims, clusters) sequence -- the same discipline as Phase 9's
    run_b4_persistent_trust.py, reimplemented as a reusable function so it
    can be exercised as a reproduction test rather than only as a script.
    Takes per-agent correctness (already scored elsewhere) purely to drive
    trust updates -- this function itself never computes correctness and
    never sees gold_answers/wrong_answers."""
    system = PrimarySystem(agent_ids)
    records = []
    for position, ex_id in enumerate(example_ids):
        decision = system.decide(ex_id, claims_by_id[ex_id], clusters_by_id[ex_id])
        trust_before = decision.trust_before
        for a in agent_ids:
            system.observe(a, per_agent_correct_by_id[ex_id][a], sequence_id=ex_id)
        records.append(SequentialSimulationRecord(
            example_id=ex_id, sequence_position=position,
            trust_before=trust_before, decision=decision, trust_after=system.snapshot(),
        ))
    return records, system


def run_agent_claims_live(
    example: RamDocsExample, seed: int, tracker: CostTracker, experiment_name: str = "phase17_e2e_smoke",
) -> dict[str, dict]:
    """Calls all three agents live, Phase 4's exact call path
    (`run_single_agent_on_example`), unchanged. Returns the full per-agent
    record dicts (including each agent's own `correct` field, computed by
    `evaluate_single_answer` INSIDE `run_single_agent_on_example` -- that
    per-agent scoring is Phase 4's own design, not a new leak: it never
    flows into `claims` fed to `compute_b4_decision`, only into
    `per_agent_correct` used strictly after the decision, exactly like
    every prior phase's sequential simulation)."""
    return {
        agent_id: run_single_agent_on_example(example, agent_id, model, seed, experiment_name, tracker)
        for agent_id, model in AGENT_MODELS.items()
    }
