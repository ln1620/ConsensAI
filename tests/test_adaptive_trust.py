"""Phase 15 -- DecayedTrustStore / WindowedTrustStore mechanics: cold
start, all-correct, all-wrong, alternating, stationary 90%/50%, 90%->10%,
10%->90%, determinism, serialization, gold-blindness, B4 backward
compatibility (decay=1.0 must be EXACTLY TrustStore, not just close)."""
from __future__ import annotations

import inspect
import random

from consensai.adaptive_trust import DecayedTrustStore, WindowedTrustStore
from consensai.trust_store import TrustStore

AGENTS = ["agent_a", "agent_b", "agent_c"]
STORES = [
    lambda: DecayedTrustStore(AGENTS, decay=0.98),
    lambda: WindowedTrustStore(AGENTS, window=50),
]


# --- cold start ---

def test_cold_start_both_estimators():
    for make in STORES:
        store = make()
        for a in AGENTS:
            assert store.trust(a) == 0.5
        assert store.snapshot()["agent_a"] == store.snapshot()["agent_b"] == 0.5


# --- all-correct ---

def test_all_correct_pushes_trust_high():
    for make in STORES:
        store = make()
        for i in range(30):
            store.update("agent_a", correct=True, sequence_id=f"ex{i}")
        assert store.trust("agent_a") > 0.9


# --- all-wrong ---

def test_all_wrong_pushes_trust_low():
    for make in STORES:
        store = make()
        for i in range(30):
            store.update("agent_a", correct=False, sequence_id=f"ex{i}")
        assert store.trust("agent_a") < 0.1


# --- alternating correctness ---

def test_alternating_correctness_settles_near_half():
    for make in STORES:
        store = make()
        for i in range(40):
            store.update("agent_a", correct=(i % 2 == 0), sequence_id=f"ex{i}")
        assert 0.3 < store.trust("agent_a") < 0.7


# --- stationary 90% ---

def test_stationary_90_percent_tracks_true_rate():
    for make in STORES:
        store = make()
        rng = random.Random(42)
        for i in range(200):
            store.update("agent_a", correct=(rng.random() < 0.9), sequence_id=f"ex{i}")
        assert 0.75 < store.trust("agent_a") < 1.0


# --- stationary 50% ---

def test_stationary_50_percent_stays_near_half():
    for make in STORES:
        store = make()
        rng = random.Random(42)
        for i in range(200):
            store.update("agent_a", correct=(rng.random() < 0.5), sequence_id=f"ex{i}")
        assert 0.3 < store.trust("agent_a") < 0.7


# --- 90% -> 10% regime change: adaptive estimators must drop further than
# frozen B4 (which is documented to lock in at ~0.51 and never cross 0.5) ---

def _regime(store, p1, p2, agent="agent_x"):
    rng = random.Random(42)
    for i in range(100):
        store.update(agent, correct=(rng.random() < p1), sequence_id=f"r1_{i}")
    for i in range(100):
        store.update(agent, correct=(rng.random() < p2), sequence_id=f"r2_{i}")
    return store.trust(agent)


def test_90_to_10_regime_change_adaptive_estimators_drop_below_b4_floor():
    b4 = _regime(TrustStore(["agent_x"]), 0.9, 0.1)
    assert b4 > 0.5  # the known Phase 9 lock-in, reproduced here as the control
    for make in [lambda: DecayedTrustStore(["agent_x"], decay=0.95),
                 lambda: WindowedTrustStore(["agent_x"], window=25)]:
        adaptive = _regime(make(), 0.9, 0.1)
        assert adaptive < b4


# --- 10% -> 90% regime change (reverse direction, asymmetry check) ---

def test_10_to_90_regime_change_adaptive_estimators_recover_further_than_b4():
    # Unlike the 90->10 case, B4 does NOT end up locked below 0.5 here --
    # a full-memory ~10 good/90 bad then ~90 good/10 bad sequence nets out
    # near 0.5 either way, no threshold effect. The real, order-independent
    # diagnostic is that B4's full memory dilutes regime 2's good run with
    # regime 1's bad one, while a bounded-memory estimator should recover
    # further toward the regime-2 true rate (0.9).
    b4 = _regime(TrustStore(["agent_x"]), 0.1, 0.9)
    for make in [lambda: DecayedTrustStore(["agent_x"], decay=0.95),
                 lambda: WindowedTrustStore(["agent_x"], window=25)]:
        adaptive = _regime(make(), 0.1, 0.9)
        assert adaptive > b4


# --- deterministic behavior ---

def test_deterministic_replay_both_estimators():
    outcomes = [("agent_a", True), ("agent_b", False), ("agent_a", False), ("agent_c", True)]

    def run(make):
        store = make()
        for i, (agent, correct) in enumerate(outcomes):
            store.update(agent, correct, sequence_id=f"ex{i}")
        return store.to_dict()

    for make in STORES:
        assert run(make) == run(make)


# --- serialization ---

def test_decayed_store_serialization_round_trip_exact(tmp_path):
    store = DecayedTrustStore(AGENTS, decay=0.9)
    store.update("agent_a", correct=True, sequence_id="ex1")
    store.update("agent_c", correct=False, sequence_id="ex2")
    path = tmp_path / "decayed.json"
    store.save(path)
    reloaded = DecayedTrustStore.load(path)
    assert reloaded.to_dict() == store.to_dict()
    assert reloaded.snapshot() == store.snapshot()


def test_windowed_store_serialization_round_trip_preserves_trust(tmp_path):
    store = WindowedTrustStore(AGENTS, window=5)
    for i in range(8):
        store.update("agent_a", correct=(i % 3 != 0), sequence_id=f"ex{i}")
    path = tmp_path / "windowed.json"
    store.save(path)
    reloaded = WindowedTrustStore.load(path)
    # Individual eviction order isn't preserved (documented limitation),
    # but the trust VALUE (a function of aggregate counts only) must be.
    assert reloaded.snapshot() == store.snapshot()
    assert reloaded.observations_snapshot()["agent_a"]["n_in_window"] == \
        store.observations_snapshot()["agent_a"]["n_in_window"]


# --- gold-blindness ---

def test_constructors_and_update_have_no_gold_parameter():
    forbidden = {"gold_answers", "wrong_answers", "correct_answer", "type"}
    for fn in (DecayedTrustStore.__init__, WindowedTrustStore.__init__,
               DecayedTrustStore.update, WindowedTrustStore.update):
        params = set(inspect.signature(fn).parameters)
        assert forbidden.isdisjoint(params)


# --- B4 backward compatibility: decay=1.0 must be EXACTLY TrustStore ---

def test_decay_1_0_is_bitwise_identical_to_trust_store():
    rng = random.Random(7)
    decayed = DecayedTrustStore(AGENTS, decay=1.0)
    frozen = TrustStore(AGENTS)
    for i in range(150):
        agent = rng.choice(AGENTS)
        correct = rng.random() < 0.5
        decayed.update(agent, correct, sequence_id=f"ex{i}")
        frozen.update(agent, correct, sequence_id=f"ex{i}")
        assert decayed.trust(agent) == frozen.trust(agent)
    assert decayed.snapshot() == frozen.snapshot()


def test_decay_1_0_rejects_out_of_range_values():
    import pytest
    with pytest.raises(ValueError):
        DecayedTrustStore(AGENTS, decay=0.0)
    with pytest.raises(ValueError):
        DecayedTrustStore(AGENTS, decay=1.1)


def test_windowed_store_with_window_larger_than_history_matches_trust_store():
    rng = random.Random(11)
    windowed = WindowedTrustStore(AGENTS, window=10_000)
    frozen = TrustStore(AGENTS)
    for i in range(80):
        agent = rng.choice(AGENTS)
        correct = rng.random() < 0.5
        windowed.update(agent, correct, sequence_id=f"ex{i}")
        frozen.update(agent, correct, sequence_id=f"ex{i}")
        assert windowed.trust(agent) == frozen.trust(agent)
