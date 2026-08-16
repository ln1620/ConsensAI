# ConsensAI

Evidence-grounded, persistent-trust, bounded multi-round consensus for
conflict-prone multi-agent RAG. See [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for
the research question, prior-art positioning, mechanism spec, and
experimental design — this README only covers running the code.

## Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -e .          # base deps
uv pip install -e ".[ml]"    # only when Phase 5 (NLI clustering) is reached
uv pip install -e ".[cloud]" # only when Phase 19 (cloud spot-checks) is reached
```

## Running an experiment

```bash
python run_experiment.py --config configs/core.yaml
```

Every run is fully defined by its config file (agents, round/stopping
parameters, dataset subset, seed). A reproducibility manifest — config
snapshot, package versions, git commit, seed, platform — is written to
`experiments/<experiment_name>/manifest.json` on every run.

## Layout

```
configs/          experiment configs (core, ablations, model-diversity, agent-count)
consensai/        library code (config loading, cost tracking, the mechanism itself)
data/             RAMDocs and other datasets (gitignored, fetched not committed)
experiments/      per-run manifests, logs, results, and the persistent trust store
run_experiment.py CLI entry point
```

## Cloud budget

Cloud calls (Azure, Google) are tracked against a hard `budget_limit_usd` in
the config (`consensai/cost_tracker.py`), well under the available credit,
and gated by a confirmation check before any call that would consume a large
fraction of what's left. Local Ollama models are always $0 and are the
default for all development and the core/agent-count experiments.
