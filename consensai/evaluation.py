"""Answer scoring against RAMDocs gold/wrong answers.

Uses normalized substring matching (SQuAD-style normalization + containment
either direction), not exact match — RAMDocs gold answers are short phrases
("3,559 people") that models rephrase slightly. This is a documented,
inspectable heuristic, not a guarantee: containment matching can produce
false positives on short numeric answers (e.g. "3,559" inside "13,559").
Revisit in Phase 21 if spot-checks show this matters; every raw claim is
logged, so re-scoring later doesn't require re-running the model.
"""
from __future__ import annotations

import re
import string


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def answer_matches(prediction: str, gold: str) -> bool:
    p, g = normalize_answer(prediction), normalize_answer(gold)
    if not p or not g:
        return False
    return p == g or g in p or p in g


def evaluate_single_answer(
    claim: str, gold_answers: list[str], wrong_answers: list[str]
) -> dict:
    matched_gold = [g for g in gold_answers if answer_matches(claim, g)]
    matched_wrong = [w for w in wrong_answers if answer_matches(claim, w)]
    return {
        "matched_gold_answers": matched_gold,
        "matched_wrong_answers": matched_wrong,
        "correct": bool(matched_gold) and not matched_wrong,
        "gold_coverage": (len(matched_gold) / len(gold_answers)) if gold_answers else None,
    }
