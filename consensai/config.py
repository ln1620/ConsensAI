"""Typed config loading for experiments. Every run is defined entirely by a
YAML file under configs/ — see configs/core.yaml for the reference shape.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class AgentConfig:
    id: str
    provider: str  # "ollama" | "azure" | "google"
    model: str


@dataclass
class DatasetConfig:
    name: str
    path: str
    calibration_fraction: float = 0.2
    test_subset_size: int = 250
    split_path: str = "data/ramdocs/splits_seed42.json"
    stratify_by: list[str] = field(default_factory=list)


@dataclass
class RetrievalConfig:
    corpus_partition: str = "per_agent"
    targeted_challenge_retrieval: bool = True


@dataclass
class EvidenceWeightConfig:
    beta_entailment: float = 1.0
    beta_credibility: float = 1.0
    beta_freshness: float = 0.5
    beta_trust: float = 1.0
    nli_model: str = "cross-encoder/nli-roberta-large"


@dataclass
class TrustUpdateConfig:
    verified_challenge_bonus: float = 0.1
    failed_challenge_penalty: float = 0.15


@dataclass
class TrustConfig:
    persistent: bool = True
    store_path: str = "experiments/trust_store.json"
    initial_value: float = 0.5
    update: TrustUpdateConfig = field(default_factory=TrustUpdateConfig)


@dataclass
class StoppingConfig:
    mode: str = "deterministic"  # "deterministic" | "llm_judge"
    tau_high: float = 0.6
    epsilon_new_information: float = 0.1
    plateau_rounds: int = 2


@dataclass
class RoundsConfig:
    max_rounds: int = 4
    stopping: StoppingConfig = field(default_factory=StoppingConfig)


@dataclass
class AbstentionConfig:
    enabled: bool = True


@dataclass
class LoggingConfig:
    log_dir: str = "experiments/logs"
    log_every_round: bool = True


@dataclass
class CloudConfig:
    enabled: bool = False
    budget_limit_usd: float = 40.0
    confirm_above_fraction_of_remaining: float = 0.10


@dataclass
class ExperimentConfig:
    experiment_name: str
    seed: int
    method: str  # "b0" | "b1" | ... | "ours" — which pipeline to run
    agents: list[AgentConfig]
    dataset: DatasetConfig
    retrieval: RetrievalConfig
    evidence_weight: EvidenceWeightConfig
    trust: TrustConfig
    rounds: RoundsConfig
    abstention: AbstentionConfig
    logging: LoggingConfig
    cloud: CloudConfig

    def validate(self) -> None:
        if len(self.agents) < 1:
            raise ValueError("At least one agent is required.")
        if len({a.id for a in self.agents}) != len(self.agents):
            raise ValueError("Agent ids must be unique.")
        if self.rounds.max_rounds > 4:
            warnings.warn(
                f"max_rounds={self.rounds.max_rounds} exceeds the ≤4 bound "
                "documented in RESEARCH_PLAN.md Section 4 — confirm this is "
                "intentional (e.g. an ablation), not a default drift."
            )
        if not (0.0 < self.dataset.calibration_fraction < 1.0):
            raise ValueError("calibration_fraction must be in (0, 1).")
        if self.rounds.stopping.mode not in ("deterministic", "llm_judge"):
            raise ValueError("stopping.mode must be 'deterministic' or 'llm_judge'.")


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text())

    agents = [AgentConfig(**a) for a in raw["agents"]]
    dataset = DatasetConfig(**raw["dataset"])
    retrieval = RetrievalConfig(**raw.get("retrieval", {}))
    evidence_weight = EvidenceWeightConfig(**raw.get("evidence_weight", {}))

    trust_raw = dict(raw.get("trust", {}))
    trust_update = TrustUpdateConfig(**trust_raw.pop("update", {}))
    trust = TrustConfig(**trust_raw, update=trust_update)

    rounds_raw = dict(raw.get("rounds", {}))
    stopping = StoppingConfig(**rounds_raw.pop("stopping", {}))
    rounds = RoundsConfig(**rounds_raw, stopping=stopping)

    abstention = AbstentionConfig(**raw.get("abstention", {}))
    logging_cfg = LoggingConfig(**raw.get("logging", {}))
    cloud = CloudConfig(**raw.get("cloud", {}))

    cfg = ExperimentConfig(
        experiment_name=raw["experiment_name"],
        seed=raw["seed"],
        method=raw["method"],
        agents=agents,
        dataset=dataset,
        retrieval=retrieval,
        evidence_weight=evidence_weight,
        trust=trust,
        rounds=rounds,
        abstention=abstention,
        logging=logging_cfg,
        cloud=cloud,
    )
    cfg.validate()
    return cfg
