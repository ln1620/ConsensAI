import pytest

from consensai.nli import NLIClassifier


@pytest.fixture(scope="session")
def nli():
    # Session-scoped: loading the model takes ~10-25s, and it's a pure
    # deterministic function of (model weights, input) — safe and correct
    # to share across every test in the run.
    return NLIClassifier()
