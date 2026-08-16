"""Wraps cross-encoder/nli-deberta-v3-base for pairwise entailment /
contradiction / neutral classification (Apache 2.0, ~184M params, ~700MB).
Deterministic at inference — no sampling, no seed to manage, unlike the
Ollama LLM calls in Phases 3-4.

Model choice reasoning (RESEARCH_PLAN.md Phase 5 report has the full
writeup): trained directly for 3-way NLI on SNLI+MultiNLI, which is exactly
the support/contradiction/unrelated distinction this project needs, not a
repurposed similarity model. 92.38% SNLI-test / 90.04% MNLI-mismatched.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
from sentence_transformers import CrossEncoder

DEFAULT_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"


@dataclass
class NLIResult:
    label: str  # "entailment" | "contradiction" | "neutral"
    probs: dict[str, float]


class NLIClassifier:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        self._model = CrossEncoder(model_name)
        self._id2label = {i: lbl.lower() for i, lbl in self._model.config.id2label.items()}

    def resolved_snapshot(self) -> str | None:
        """Local HF cache snapshot hash actually loaded — for the
        reproducibility manifest, same spirit as RAMDocs' sha256 record."""
        pattern = os.path.expanduser(
            f"~/.cache/huggingface/hub/models--{self.model_name.replace('/', '--')}/snapshots/*"
        )
        matches = glob.glob(pattern)
        return os.path.basename(matches[0]) if matches else None

    def classify_batch(self, pairs: list[tuple[str, str]]) -> list[NLIResult]:
        if not pairs:
            return []
        logits = np.atleast_2d(self._model.predict(list(pairs), batch_size=32))
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        results = []
        for row in probs:
            label = self._id2label[int(row.argmax())]
            results.append(
                NLIResult(label=label, probs={self._id2label[i]: float(row[i]) for i in range(len(row))})
            )
        return results

    def classify(self, premise: str, hypothesis: str) -> NLIResult:
        return self.classify_batch([(premise, hypothesis)])[0]
