"""Phase 15 -- adaptive trust estimators, compared against the frozen B4
TrustStore (Phase 9) as the exact control. Both candidates below are
minimal, single-parameter generalizations of B4's own formula (see the
Phase 15 report for why the other three plan candidates were not built).

Both estimators share B4's core guarantees: bounded strictly in (0,1),
cold start = 0.5 for every agent, fully deterministic, same interface as
consensai.trust_store.TrustStore (trust/snapshot/update/observations_
snapshot/save/load) so they are drop-in replacements in any experiment
harness that already uses TrustStore.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DecayedAgentTrustState:
    """Effective (non-integer) Beta counts, exponentially discounted.
    decay=1.0 (no discounting) reduces EXACTLY to B4's Beta(1,1) formula --
    proven by test, not just asserted."""
    agent_id: str
    decay: float
    effective_correct: float = 0.0
    effective_incorrect: float = 0.0

    @property
    def n_effective(self) -> float:
        return self.effective_correct + self.effective_incorrect

    @property
    def trust(self) -> float:
        return (1.0 + self.effective_correct) / (2.0 + self.effective_correct + self.effective_incorrect)

    def to_dict(self) -> dict:
        return {"agent_id": self.agent_id, "decay": self.decay,
                "effective_correct": self.effective_correct, "effective_incorrect": self.effective_incorrect,
                "n_effective": self.n_effective, "trust": self.trust}


class DecayedTrustStore:
    """decay (lambda) in (0, 1]: fraction of past effective evidence
    retained per new observation. Effective memory horizon ~= 1/(1-decay)
    observations. decay=1.0 -> identical to TrustStore."""

    def __init__(self, agent_ids: list[str], decay: float):
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1]")
        self.agent_ids = list(agent_ids)
        self.decay = decay
        self._states = {a: DecayedAgentTrustState(a, decay) for a in agent_ids}
        self._history: list[dict] = []

    def trust(self, agent_id: str) -> float:
        return self._states[agent_id].trust

    def snapshot(self) -> dict[str, float]:
        return {a: s.trust for a, s in self._states.items()}

    def observations_snapshot(self) -> dict[str, dict]:
        return {a: s.to_dict() for a, s in self._states.items()}

    def update(self, agent_id: str, correct: bool, sequence_id: str, update_type: str = "base") -> None:
        state = self._states[agent_id]
        state.effective_correct = self.decay * state.effective_correct + (1.0 if correct else 0.0)
        state.effective_incorrect = self.decay * state.effective_incorrect + (0.0 if correct else 1.0)
        self._history.append({
            "sequence_position": len(self._history), "sequence_id": sequence_id, "agent_id": agent_id,
            "correct": correct, "update_type": update_type, "trust_after": state.trust,
        })

    def to_dict(self) -> dict:
        return {"agent_ids": self.agent_ids, "decay": self.decay,
                "states": {a: s.to_dict() for a, s in self._states.items()}, "history": self._history}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict) -> "DecayedTrustStore":
        store = cls(data["agent_ids"], data["decay"])
        for agent_id, state_dict in data["states"].items():
            store._states[agent_id] = DecayedAgentTrustState(
                agent_id=agent_id, decay=data["decay"],
                effective_correct=state_dict["effective_correct"],
                effective_incorrect=state_dict["effective_incorrect"],
            )
        store._history = list(data["history"])
        return store

    @classmethod
    def load(cls, path: str | Path) -> "DecayedTrustStore":
        return cls.from_dict(json.loads(Path(path).read_text()))


@dataclass
class WindowedAgentTrustState:
    agent_id: str
    window: int
    history: deque = field(default_factory=lambda: deque())

    def __post_init__(self):
        self.history = deque(self.history, maxlen=self.window)

    @property
    def n_in_window(self) -> int:
        return len(self.history)

    @property
    def trust(self) -> float:
        n_correct = sum(self.history)
        return (1.0 + n_correct) / (2.0 + len(self.history))

    def to_dict(self) -> dict:
        return {"agent_id": self.agent_id, "window": self.window, "n_in_window": self.n_in_window,
                "n_correct_in_window": sum(self.history), "trust": self.trust}


class WindowedTrustStore:
    """window (W): number of most recent observations retained; older
    observations are dropped entirely (not discounted, removed). Same
    Laplace-smoothed ratio as B4, applied to the bounded window instead of
    full history -- naturally handles cold start (n_in_window=0 -> 0.5)."""

    def __init__(self, agent_ids: list[str], window: int):
        if window < 1:
            raise ValueError("window must be >= 1")
        self.agent_ids = list(agent_ids)
        self.window = window
        self._states = {a: WindowedAgentTrustState(a, window) for a in agent_ids}
        self._history: list[dict] = []

    def trust(self, agent_id: str) -> float:
        return self._states[agent_id].trust

    def snapshot(self) -> dict[str, float]:
        return {a: s.trust for a, s in self._states.items()}

    def observations_snapshot(self) -> dict[str, dict]:
        return {a: s.to_dict() for a, s in self._states.items()}

    def update(self, agent_id: str, correct: bool, sequence_id: str, update_type: str = "base") -> None:
        state = self._states[agent_id]
        state.history.append(correct)
        self._history.append({
            "sequence_position": len(self._history), "sequence_id": sequence_id, "agent_id": agent_id,
            "correct": correct, "update_type": update_type, "trust_after": state.trust,
        })

    def to_dict(self) -> dict:
        return {"agent_ids": self.agent_ids, "window": self.window,
                "states": {a: s.to_dict() for a, s in self._states.items()}, "history": self._history}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict) -> "WindowedTrustStore":
        store = cls(data["agent_ids"], data["window"])
        for agent_id, state_dict in data["states"].items():
            # Individual history entries aren't serialized (only the
            # aggregate n_correct_in_window/n_in_window) -- a restored
            # store's window contents are a same-count reconstruction
            # (all True then all False), not the true eviction order.
            # Documented as a known WindowedTrustStore serialization
            # limitation in the Phase 15 report (DecayedTrustStore's state
            # IS a sufficient statistic, so it round-trips exactly).
            n_correct = state_dict["n_correct_in_window"]
            n_in_window = state_dict["n_in_window"]
            reconstructed = [True] * n_correct + [False] * (n_in_window - n_correct)
            store._states[agent_id] = WindowedAgentTrustState(
                agent_id=agent_id, window=data["window"], history=reconstructed,
            )
        store._history = list(data["history"])
        return store

    @classmethod
    def load(cls, path: str | Path) -> "WindowedTrustStore":
        return cls.from_dict(json.loads(Path(path).read_text()))
