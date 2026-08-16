"""RAMDocs loading, stratification, and the frozen calibration/test split.

RAMDocs has no built-in train/val/test split — it's one 500-example test
file (Wang et al., COLM 2025). We carve out and FREEZE a calibration split
here; nothing that touches the test split may influence trust-model
parameters or thresholds. See RESEARCH_PLAN.md "avoid data leakage".

RAMDocs does not ship explicit noise_level/misinfo_level fields (checked
against the real data, not assumed). The two natural, already-balanced axes
are:
  - ambiguity_level = len(gold_answers)   -> {1, 2, 3}, ties to disambig_entity
  - misinfo_level    = len(wrong_answers)  -> {0, 1, 2}
These are what configs/*.yaml's `stratify_by` actually refers to.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    text: str
    type: str  # "correct" | "misinfo" | "noise"
    answer: str


@dataclass
class RamDocsExample:
    id: str
    question: str
    documents: list[Document]
    disambig_entity: list[str]
    gold_answers: list[str]
    wrong_answers: list[str]

    @property
    def ambiguity_level(self) -> int:
        return len(self.gold_answers)

    @property
    def misinfo_level(self) -> int:
        return len(self.wrong_answers)

    @property
    def n_documents(self) -> int:
        return len(self.documents)

    @property
    def doc_type_counts(self) -> dict[str, int]:
        counts = {"correct": 0, "misinfo": 0, "noise": 0}
        for d in self.documents:
            counts[d.type] += 1
        return counts

    @property
    def stratum(self) -> tuple[int, int]:
        return (self.ambiguity_level, self.misinfo_level)


def load_ramdocs(path: str | Path) -> list[RamDocsExample]:
    examples = []
    with Path(path).open() as f:
        for i, line in enumerate(f):
            raw = json.loads(line)
            docs = [Document(**d) for d in raw["documents"]]
            examples.append(
                RamDocsExample(
                    id=f"ramdocs_{i:04d}",
                    question=raw["question"],
                    documents=docs,
                    disambig_entity=raw.get("disambig_entity", []),
                    gold_answers=raw.get("gold_answers", []),
                    wrong_answers=raw.get("wrong_answers", []),
                )
            )
    return examples


@dataclass
class SplitResult:
    calibration_ids: list[str]
    test_ids: list[str]
    unused_ids: list[str]
    seed: int
    calibration_fraction: float
    test_subset_size: int


def make_stratified_split(
    examples: list[RamDocsExample],
    calibration_fraction: float,
    test_subset_size: int,
    seed: int,
) -> SplitResult:
    """Stratified by (ambiguity_level, misinfo_level). Deterministic given
    the same seed — this IS the frozen split; call once, persist the result,
    and load it back rather than re-deriving it per run."""
    by_stratum: dict[tuple[int, int], list[RamDocsExample]] = {}
    for ex in examples:
        by_stratum.setdefault(ex.stratum, []).append(ex)

    rng = random.Random(seed)
    calibration_ids: list[str] = []
    test_pool: list[RamDocsExample] = []

    for stratum, group in by_stratum.items():
        group = group[:]  # copy before shuffling
        rng.shuffle(group)
        n_cal = round(len(group) * calibration_fraction)
        calibration_ids.extend(ex.id for ex in group[:n_cal])
        test_pool.extend(group[n_cal:])

    rng.shuffle(test_pool)
    test_ids = [ex.id for ex in test_pool[:test_subset_size]]
    unused_ids = [ex.id for ex in test_pool[test_subset_size:]]

    return SplitResult(
        calibration_ids=sorted(calibration_ids),
        test_ids=sorted(test_ids),
        unused_ids=sorted(unused_ids),
        seed=seed,
        calibration_fraction=calibration_fraction,
        test_subset_size=test_subset_size,
    )


def save_split(split: SplitResult, path: str | Path) -> None:
    Path(path).write_text(json.dumps(split.__dict__, indent=2))


def load_split(path: str | Path) -> SplitResult:
    raw = json.loads(Path(path).read_text())
    return SplitResult(**raw)
