"""Persistent, sequentially-updated per-agent reliability estimate.

Update rule (Phase 9 methodological decision, see the Phase 9 report for
the full ambiguity resolution -- RESEARCH_PLAN.md specifies no formula):
Beta-Binomial posterior mean with a uniform Beta(1,1) prior (equivalently,
Laplace/add-one smoothing):

    trust(agent) = (1 + n_correct) / (2 + n_correct + n_incorrect)

Properties this gives, all load-bearing for the test suite:
  - Cold start: 0 observations -> trust = 0.5 for every agent, identically.
    No agent can be privileged before any evidence exists.
  - Bounds: strictly within (0, 1), never exactly 0 or 1, for any finite
    number of observations -- no separate clamping needed.
  - No decay: every historical observation counts equally forever ("updated
    not reset", per the plan). This has a real, quantifiable consequence:
    the mechanism becomes progressively LESS sensitive to new observations
    as n grows (one more observation moves trust by at most ~1/(n+2)) --
    a mathematical form of lock-in risk, analyzed explicitly in the Phase 9
    report rather than hidden.

Persistence is a flat, append-only update history plus per-agent counts --
trivial to serialize/deserialize exactly, which is the whole point of
"persistent" trust.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AgentTrustState:
    agent_id: str
    n_correct: int = 0
    n_incorrect: int = 0

    @property
    def n_observations(self) -> int:
        return self.n_correct + self.n_incorrect

    @property
    def trust(self) -> float:
        return (1 + self.n_correct) / (2 + self.n_correct + self.n_incorrect)

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "n_correct": self.n_correct,
            "n_incorrect": self.n_incorrect,
            "n_observations": self.n_observations,
            "trust": self.trust,
        }


class TrustStore:
    def __init__(self, agent_ids: list[str]):
        self.agent_ids = list(agent_ids)
        self._states = {a: AgentTrustState(a) for a in agent_ids}
        self._history: list[dict] = []

    def trust(self, agent_id: str) -> float:
        return self._states[agent_id].trust

    def snapshot(self) -> dict[str, float]:
        """Current trust for every agent -- call BEFORE a decision to get
        the leakage-safe trust-before-this-example values."""
        return {a: s.trust for a, s in self._states.items()}

    def observations_snapshot(self) -> dict[str, dict]:
        return {a: s.to_dict() for a, s in self._states.items()}

    def update(self, agent_id: str, correct: bool, sequence_id: str, update_type: str = "base") -> None:
        """`update_type` is purely a label for the audit trail (default
        "base" for the Phase 9 per-example correctness update, "challenge"
        for a Phase 10 challenge-outcome pseudo-observation) -- it does not
        change the update math, which is identical either way (+1 to
        n_correct or n_incorrect). This keeps Phase 9's call sites
        (`store.update(a, correct, sequence_id=ex_id)`) working unchanged."""
        state = self._states[agent_id]
        if correct:
            state.n_correct += 1
        else:
            state.n_incorrect += 1
        self._history.append({
            "sequence_position": len(self._history),
            "sequence_id": sequence_id,
            "agent_id": agent_id,
            "correct": correct,
            "update_type": update_type,
            "n_correct": state.n_correct,
            "n_incorrect": state.n_incorrect,
            "trust_after": state.trust,
        })

    def to_dict(self) -> dict:
        return {
            "agent_ids": self.agent_ids,
            "states": {a: s.to_dict() for a, s in self._states.items()},
            "history": self._history,
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict) -> "TrustStore":
        store = cls(data["agent_ids"])
        for agent_id, state_dict in data["states"].items():
            store._states[agent_id] = AgentTrustState(
                agent_id=agent_id,
                n_correct=state_dict["n_correct"],
                n_incorrect=state_dict["n_incorrect"],
            )
        store._history = list(data["history"])
        return store

    @classmethod
    def load(cls, path: str | Path) -> "TrustStore":
        return cls.from_dict(json.loads(Path(path).read_text()))
