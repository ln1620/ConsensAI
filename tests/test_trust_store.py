"""TrustStore mechanics: cold start, updates, bounds, persistence,
reproducibility -- required cases 1-9, 18, 20."""
from __future__ import annotations

import json

from consensai.trust_store import TrustStore

AGENTS = ["agent_a", "agent_b", "agent_c"]


# 1. Empty trust store / cold start
def test_cold_start_empty_store():
    store = TrustStore(AGENTS)
    for a in AGENTS:
        state = store.observations_snapshot()[a]
        assert state["n_observations"] == 0
        assert state["trust"] == 0.5


# 2. Equal initial trust
def test_equal_initial_trust_no_agent_privileged():
    store = TrustStore(AGENTS)
    snap = store.snapshot()
    assert snap["agent_a"] == snap["agent_b"] == snap["agent_c"] == 0.5


# 3. Trust update after correct outcome
def test_update_after_correct_increases_trust():
    store = TrustStore(AGENTS)
    before = store.trust("agent_a")
    store.update("agent_a", correct=True, sequence_id="ex1")
    assert store.trust("agent_a") > before


# 4. Trust update after incorrect outcome
def test_update_after_incorrect_decreases_trust():
    store = TrustStore(AGENTS)
    before = store.trust("agent_a")
    store.update("agent_a", correct=False, sequence_id="ex1")
    assert store.trust("agent_a") < before


# 5. Multiple sequential updates
def test_multiple_sequential_updates_move_trust_progressively():
    store = TrustStore(AGENTS)
    trajectory = []
    for i in range(10):
        store.update("agent_a", correct=True, sequence_id=f"ex{i}")
        trajectory.append(store.trust("agent_a"))
    assert trajectory == sorted(trajectory)  # monotonically increasing with all-correct observations
    assert trajectory[-1] > 0.8


# 6. Trust persistence across runs (save to disk, reload as a fresh object)
def test_persistence_across_runs_via_file(tmp_path):
    store = TrustStore(AGENTS)
    store.update("agent_a", correct=True, sequence_id="ex1")
    store.update("agent_b", correct=False, sequence_id="ex1")
    path = tmp_path / "trust.json"
    store.save(path)

    reloaded = TrustStore.load(path)
    assert reloaded.snapshot() == store.snapshot()
    assert reloaded.observations_snapshot() == store.observations_snapshot()


# 7. Correct agent becomes more trusted over time
def test_consistently_correct_agent_becomes_more_trusted():
    store = TrustStore(AGENTS)
    for i in range(20):
        store.update("agent_a", correct=True, sequence_id=f"ex{i}")
    assert store.trust("agent_a") > 0.9


# 8. Incorrect agent becomes less trusted over time
def test_consistently_incorrect_agent_becomes_less_trusted():
    store = TrustStore(AGENTS)
    for i in range(20):
        store.update("agent_a", correct=False, sequence_id=f"ex{i}")
    assert store.trust("agent_a") < 0.1


# 9. Trust cannot become invalid / out of bounds
def test_trust_never_reaches_exact_zero_or_one_no_matter_how_many_observations():
    store = TrustStore(AGENTS)
    for i in range(500):
        store.update("agent_a", correct=True, sequence_id=f"ex{i}")
    assert 0.0 < store.trust("agent_a") < 1.0
    store2 = TrustStore(AGENTS)
    for i in range(500):
        store2.update("agent_b", correct=False, sequence_id=f"ex{i}")
    assert 0.0 < store2.trust("agent_b") < 1.0


# 18. Reset / reproducibility: replaying the identical update sequence on a
# fresh store produces an identical final state (no hidden randomness).
def test_reproducibility_replaying_same_sequence_gives_identical_result():
    def run():
        store = TrustStore(AGENTS)
        outcomes = [("agent_a", True), ("agent_b", False), ("agent_a", False), ("agent_c", True)]
        for i, (agent, correct) in enumerate(outcomes):
            store.update(agent, correct, sequence_id=f"ex{i}")
        return store.to_dict()

    assert run() == run()


# 20. Persistent store serialization / deserialization
def test_serialization_round_trip_preserves_full_history():
    store = TrustStore(AGENTS)
    store.update("agent_a", correct=True, sequence_id="ex1")
    store.update("agent_c", correct=False, sequence_id="ex2")
    as_dict = store.to_dict()

    restored = TrustStore.from_dict(as_dict)
    assert restored.to_dict() == as_dict
    assert restored.to_dict()["history"] == json.loads(json.dumps(as_dict["history"]))  # JSON-safe round trip
