# ConsensAI — Research Plan

Target: arXiv preprint + workshop submission · Solo · 10 weeks · $0 budget
· bounded multi-round (≤4 rounds), adaptive stop

**v3 note (2026-08-10):** moved from single-round to a bounded, adaptive
multi-round design per your request. That move landed close enough to
existing 2026 work (closest: PROClaim, a courtroom-style multi-round RAG
debate with almost exactly the three-signal stopping controller you drew)
that five more papers were read in full before finalizing this version. See
Section 2.

## 1. The precise question

- **RQ1** — Does evidence+reliability weighting beat majority vote and
  confidence-weighted vote on minority-correct recovery, at fixed compute?
- **RQ2** — Does the challenge/verify step (vs. static weighting alone)
  further improve recovery, and by how much per extra LLM call spent?
- **RQ3** — Does a calibrated abstention rule reduce false consensus without
  destroying answer coverage?
- **RQ4** — Given that undirected debate provably doesn't improve expected
  correctness (Choi et al., NeurIPS 2025) and a courtroom-scale RAG-debate
  pipeline can lose to its own single-call baseline (PROClaim, 2026): does
  grounding rounds 2+ in genuinely new retrieved evidence, with a persistent
  cross-query trust signal, let bounded multi-round consensus actually beat
  round 1 — and does adaptive stopping save real compute over fixed rounds
  without giving the accuracy back?

RQ4 exists because moving to a multi-round loop only pays off if it's tested
honestly, not assumed. Everything else — full A2A infrastructure,
adversarial collusion, equilibrium proofs — stays phase two (Section 3).

## 2. Why this is still open

Round two of verification, triggered by the multi-round redesign: the
controller diagram (agreement / new-information / confidence → judge → stop
or continue) sits close enough to existing 2026 work that five more papers
were pulled and read in full, not just searched. The closest — **PROClaim**
— already implements almost exactly that three-signal stopping controller
over RAG-grounded debate rounds.

| Prior work | What it does | What it doesn't do |
|---|---|---|
| **PROClaim** (arXiv 2603.28488, 2026) | Courtroom-style: Plaintiff/Defense/Judge/Critic/Expert/Panel roles, up to 10 rounds, Progressive RAG per round, stopping controller on reflection-plateau + novelty-exhaustion + judicial signal — almost exactly the three-signal diagram | Reliability recomputed *per claim* (self-reflection, role-switching), not persistent across queries. Single domain (COVID claim verification, binary SUPPORT/REFUTE), 6 roles, ~211K tokens/claim. **Their own result: a single RAG call (85.8%) beat the full pipeline (81.7%)** — the direct empirical warning behind RQ4 |
| **Sequential Consensus / Wald-SPRT** (arXiv 2605.19193, 2026) | A judge's semantic-alignment score feeds a Wald SPRT with closed-form, error-controlled stop/continue/inconclusive thresholds | No RAG at all. One signal only (alignment) — explicitly not correctness, confidence, or new information. No challenge action, no persistent trust. Good methodological borrow for the stopping statistic itself |
| **MA-RAG** (Wu et al., ICML 2026) | One solver LLM resamples N candidates per round; semantic disagreement triggers targeted re-retrieval; stops on convergence | Not multi-agent in the persistent-identity sense — one model resampled, no agent-level trust. Medical QA only |
| **EMS** (arXiv 2604.02863, 2026) | Sequential agent voting that stops the moment a confident majority is reached | No RAG, no challenge/verification, no persistent cross-query trust. Optimizes voting compute, not conflict-resolution quality |
| **Debate or Vote** (Choi et al., NeurIPS 2025) | Proves debate induces a *martingale* over belief trajectories — talk alone, without new information, does not improve expected correctness. Majority voting captures most of MAD's benefit | Doesn't test whether evidence-*grounded* challenge (genuinely new retrieved information per round) breaks the martingale property — the assumption RQ4 exists to check |
| **MADAM-RAG** (Wang et al., COLM 2025) | Independent agents, equal-weight multi-round free-form debate, aggregator | No reliability weighting, no adaptive stopping — always runs its fixed round count |
| **CONFACT** (IJCAI 2025) | Single-agent RAG fact-checking using source-credibility features | Not multi-agent |
| **CARE-RAG** (arXiv 2507.01281) | Conflict-driven summarization inside one (distilled 3B) model's context | Not a voting/consensus mechanism |
| **SURE-RAG** (arXiv 2605.03534) | Per-response sufficiency/uncertainty check, drives abstention | Single-agent; no cross-agent weighting |
| **Minority Sentinel** (arXiv 2606.29270, SIGIR'26 workshop) | LightGBM meta-classifier reads a debate-log fingerprint to decide when to overturn majority vote | Black-box, not grounded in evidence quality or persistent reliability history |
| **Bayesian Strategic Decoding** (NeurIPS 2025) | Game-theoretic consensus over one model's candidate decodings. Shows a *collusive Nash equilibrium can validate wrong answers* | Not grounded in retrieved evidence or multiple RAG agents — its finding is a warning our design answers (Section 4) |
| **GT-MCP** (arXiv 2606.10322, 2026) | Trust score combining causal-consistency, cross-agent agreement, and drift — for prompt-injection defense | Identical shared context (no independent retrieval); trust resets every turn. Their own limitations name retrieval integration as unaddressed |
| **MARL-GAT** (Shakya et al., AAAI'26 workshop) | Persistent trust matrix, updated via RL from ground-truth correctness | No RAG; needs an RL training loop; clean unambiguous ground truth only |

**The central risk this plan now has to design against:** Debate or Vote
proves talk-without-new-evidence doesn't help. PROClaim, a far more
elaborate RAG-debate system than what's proposed here, lost to its own
single-call baseline. "Add more rounds" is not free value — every round has
to earn its keep with genuinely new evidence, or the experiment will
(correctly) show flat or negative returns past round 1. RQ4 and the
ablations in Section 5 are built to catch that honestly rather than assume
it away.

**Honest novelty statement** — narrower than the single-round version, and
it has to be:

> A lean (3 agents, ≤4 rounds), evidence-margin-grounded consensus mechanism
> whose stop/continue decision and challenge step are driven by genuinely
> new retrieved evidence and a *persistent, cross-query* agent reliability
> score — not per-claim self-reflection (PROClaim), semantic-alignment-only
> judging (Wald-SPRT), or RL-trained outcome trust with no retrieval
> (MARL-GAT). Tested on open-domain, multi-valid-answer conflicting evidence
> (RAMDocs), not single-domain binary claim verification. The empirical
> contribution is honest either way: either evidence-grounded rounds beat
> round 1 and fixed-round debate at a fraction of PROClaim's cost, or they
> don't — RQ4 is designed to show which, not assume it.

## 3. Scope ledger

| Item | Status | Reasoning |
|---|---|---|
| Evidence-quality weighting (entailment, source, freshness) | **core** | Directly answers RQ1; cheap (NLI cross-encoder, not an LLM call) |
| Persistent, cross-query agent reliability (not per-claim self-reflection) | **core** | The one axis none of the 13 papers above combine with multi-round RAG debate — the sharpest remaining differentiator |
| Support / Challenge / Abstain action space, per round | **core** | Answers RQ2–RQ3; a challenge triggers a targeted re-retrieval, not just re-argument |
| Bounded adaptive multi-round loop (≤4 rounds), evidence-margin stopping | **core** | The requested redesign. Kept lean on purpose — PROClaim's 6-role, 10-round courtroom is the cautionary example on cost; RQ4 tests whether it earns its keep at all |
| Calibrated abstention via margin threshold | **core** | Answers RQ3; cheap once weights exist |
| RAMDocs benchmark (COLM 2025, public) | **core** | Already has controlled noise/misinformation axes |
| Fixed-round debate, no adaptive stop (MADAM-RAG-style) | deferred | Implemented only as baseline B5, to isolate what the stopping controller buys |
| CONFACT as a second benchmark | deferred | Real value later; roughly doubles data-plumbing time now |
| Adversarial / colluding agents study | deferred | Its own experiment design; flagged in the risk register |
| Courtroom-scale roles (Plaintiff/Defense/Critic/Panel, PROClaim-style) | **cut** | Their own result (single call beat the full pipeline) argues against copying the scale before proving the mechanism earns it. 3 agents stays the design |
| Genuine distributed A2A protocol | **cut** | In-process orchestration is scientifically equivalent for this question |
| Formal equilibrium analysis | **cut** | Beyond this timeframe; name as future work |

## 4. The mechanism

Query `q` goes to `n=3` agents, each retrieving from a partitioned or
overlapping corpus slice and producing a claim `c_i`, an evidence set `E_i`,
and a self-reported confidence `s_i`.

**Step 1 — Cluster, skip the loop when possible.** Cluster claims into
equivalence classes by NLI/entailment. If everyone agrees (`k=1`), answer
immediately.

**Step 2 — Evidence + reliability weight, per agent per claim.**

```
w_i = σ( β1·Entailment(E_i, c_i) + β2·SourceCredibility(E_i)
       + β3·Freshness(E_i) + β4·R_i(t) )
```

`R_i(t)` is agent `i`'s persistent reliability score, calibrated on a
held-out split of RAMDocs and updated (not reset) across the deployment
lifetime, frozen before test to avoid leakage.

**Deliberately excluded from `w_i`: raw cross-agent semantic agreement.**
Bayesian Strategic Decoding's own result shows a collusive equilibrium can
make agents agree on a wrong answer, and *Lying with Truths* (2026) shows
agents can steer belief using only individually-true evidence — "other
agents agree with me" is gameable, not trustworthy. This is the one place
GT-MCP's design (which leans on cross-agent agreement) points at a real
failure mode worth avoiding.

**Step 3 — Bounded round loop: Support / Challenge / Abstain, then the
Consensus Controller.** Each round `r`, agents not already supporting the
leading cluster may **support** (restate, optionally with confirming
evidence), **challenge** (triggers one *targeted* re-retrieval query aimed
specifically at the disputed claim, then an NLI check — not a full
re-search), or **abstain** from acting further this round. A verified
challenge subtracts weight from the challenged cluster and raises the
challenger's persistent `R_i`; a failed challenge penalizes the challenger —
and every round now has a concrete cost (a real retrieval call), so "more
rounds" isn't free talk.

After each round, the **Consensus Controller** computes three signals —
deliberately *measured*, not LLM-judged, so the stopping decision is
reproducible and auditable:

```
Agreement(r)      = Weight(top) − Weight(second)        [evidence-margin from w_i, not vibes]
NewInformation(r)  = 1 − overlap(E(r), E(r-1))           [fraction of genuinely new evidence this round]
Confidence(r)      = Agreement(r), reused                [self-reported LLM confidence excluded, see Step 2]
```

**Judge** — a deterministic sequential test on the running margin (an
SPRT-style stopping rule, borrowed from the Wald-SPRT debate paper in
Section 2, but applied to evidence-margin instead of semantic alignment),
not another LLM call:

```
STOP  if Agreement(r) ≥ τ_high                        (confident consensus)
STOP  if NewInformation(r) < ε for 2 consecutive rounds (plateau: nothing left to gain)
STOP  if r == R_max (4)                                (hard cap → ABSTAIN if Agreement < τ_high)
CONTINUE otherwise → Round r+1
```

Using a measured statistic instead of an LLM "Judge Agent" is a deliberate
call: Wald-SPRT's own finding was that judge discrimination collapses on
some tasks (zero information gain, forcing the hard cap 99.5% of the time on
MMLU), and PROClaim's three judicial-panel models showed distinct,
uncorrected biases. A margin-based statistic can't have vibes. *(If an
actual LLM Judge Agent is preferred, as in the original sketch, it's a
one-line swap in Step 3 — flag it and we run both as an ablation.)*

**Step 4 — Final answer or abstain.**

```
answer = argmax_j Weight(C_j)   at the stopping round
       = ABSTAIN                if Agreement < τ_high at R_max
```

This produces Minority Recovery Rate, False Consensus Rate, Abstention F1,
and — new — Rounds-to-Stop and Marginal-Accuracy-per-Round, which is what
RQ4 needs to answer "did the extra rounds earn their keep."

## 5. Experiment design

**Data.** [RAMDocs](https://github.com/HanNight/RAMDocs) (Wang et al., COLM
2025) — public, free, already parameterized by noise/misinformation level.
Stratified subset (~200–300 examples).

**Models — $0.** Local agents via Ollama (Llama-3.1-8B + Qwen2.5-7B). A
small cross-encoder NLI model (`roberta-large-mnli`) for entailment and
challenge checks instead of spending LLM calls on verification.

**Baselines**

| id | Baseline | Tests |
|---|---|---|
| B0 | Single-agent RAG, pooled documents | Floor |
| B1 | Multi-agent, equal-weight majority vote | The naive baseline |
| B2 | Confidence-weighted vote (self-reported `s_i`) | Does *any* weighting help, or must it be evidence-grounded? |
| B3 | MADAM-RAG-lite (independent reasoning + 1 round free debate + aggregator) | Closest prior-art reimplementation |
| B4 | LLM-as-judge over all claims + evidence | Common strong baseline |
| B5 | Fixed-4-round debate, no adaptive stop (challenge step present, controller absent) | Isolates what the stopping controller buys — the PROClaim-shaped baseline |
| **Ours** | Evidence + persistent-trust-weighted consensus, bounded adaptive multi-round challenge/abstain | — |

**Ablations**

| Remove | Isolates |
|---|---|
| Dynamic trust (freeze `R_i` uniform) | Value of reliability history vs. evidence quality alone |
| Challenge step (weight, don't verify) | Value of the "game" vs. static weighting |
| Abstention (force an answer) | Value of the margin threshold |
| Entailment/credibility/freshness terms (keep only trust) | Evidence-quality component vs. trust component |
| Persistent cross-query trust (reset `R_i` every query, like PROClaim's per-claim reflection) | RQ4 — does trust that carries across queries beat trust recomputed from scratch? |
| Adaptive stopping (always run to R_max = 4) | RQ4 — does the controller save compute for free, or trade accuracy for it? |

**Metrics.** CRA, Minority Recovery Rate (headline), False Consensus Rate,
Abstention F1, Communication cost, **Rounds-to-stop distribution** (is the
controller stopping early, or degenerating to R_max like Wald-SPRT did on
MMLU?), **Marginal accuracy per round** (the direct RQ4 test).

## 6. Risk register

- **"Isn't this just weighted majority voting?"** — B2 exists to answer
  this directly.
- **"7–8B open models won't show what 70B shows in MADAM-RAG."** — Framed
  as a controlled mechanism study, stated as a limitation.
- **"No equilibrium analysis — is this really game-theoretic?"** — A
  mechanism-design contribution, empirically validated; Bayesian Strategic
  Decoding is the theoretical lens this deliberately doesn't attempt.
- **"Single dataset."** — Acknowledged; CONFACT is the named next step.
- **"The NLI verifier could itself be gamed — what about collusion?"** —
  Treated as a fixed, non-strategic oracle-proxy in this version; collusion
  literature is the explicit follow-up study.
- **"Debate or Vote already proved talk doesn't help, and PROClaim's own
  pipeline lost to its single-call baseline — why would round 2+ do
  anything here?"** — Don't argue around this, measure it.
  Marginal-accuracy-per-round is a first-class metric precisely so the paper
  reports honestly whether evidence-grounded rounds break the martingale
  result. If they don't, the paper becomes "we tested whether
  evidence-grounding rescues multi-round debate, and here's the honest
  boundary" — still a real, citable finding.
- **"PROClaim already built almost this exact controller — why does this
  count as new?"** — Name it directly, first paragraph of related work, not
  discovered by a reviewer. The delta: PROClaim recomputes reliability per
  claim and costs ~211K tokens across 6 roles; this mechanism carries trust
  across queries at roughly a tenth of the agent count and round budget, and
  swaps their LLM judicial panel for a measured, auditable stopping
  statistic.

## 7. Timeline (10 weeks — extended from 8 for the round loop)

The multi-round controller is real engineering (round bookkeeping, targeted
re-retrieval on challenge, a calibrated SPRT threshold), so this adds ~2
weeks versus the single-round version. If the timeline is hard-fixed at
eight weeks, cut B5 and the two RQ4 ablations (Week 7) before cutting the
controller itself.

1. **Week 1** — Deep-read the 8 closest papers (PROClaim, Wald-SPRT,
   MADAM-RAG, Minority Sentinel, Debate-or-Vote, SURE-RAG, MARL-GAT,
   Bayesian Strategic Decoding). Write the mechanism spec (Section 4)
   first. Install Ollama, pull models, download RAMDocs.
2. **Week 2** — Agent pipeline: retrieval partitioning, claim extraction,
   NLI-based clustering. B0/B1 running end-to-end.
3. **Week 3** — Evidence scoring. Implement B2. Wire up the *persistent*
   trust-state store (survives across queries, not just within one).
4. **Week 4** — Per-round Support/Challenge/Abstain loop with targeted
   re-retrieval on challenge. Implement B3 and B4.
5. **Week 5** — Consensus Controller (Agreement/NewInformation/Confidence)
   and the SPRT-style stopping rule; calibrate τ_high and ε on the held-out
   split. Implement B5.
6. **Week 6** — Flagship experiment on the stratified RAMDocs subset across
   all six baselines and the proposed method, logging all seven metrics.
7. **Week 7** — Run the six ablations, including the two RQ4 ablations.
   Hand-check ~30–50 examples for abstention appropriateness.
8. **Week 8** — The week that decides the paper's honest headline: does
   marginal accuracy per round stay positive past round 1, or flatten like
   PROClaim's? Write that up straight either way.
9. **Week 9** — Analysis, figures, first full draft against the workshop
   page limit.
10. **Week 10** — Related-work pass against Section 2's table, self
    red-team using Section 6, polish, post to arXiv.

## 8. Venue reality check

| Venue | Deadline | Read |
|---|---|---|
| arXiv preprint | none | **Primary target.** Ship end of Week 10. |
| REALM @ EMNLP 2026 (Budapest, Oct 29) | Aug 5, 2026 | Already closed |
| "Who Verifies the Agents?" @ NeurIPS 2026 (Sydney, Dec 11–12) | Aug 29, 2026 | Strong topical fit, tight with the extended timeline — treat as a stretch, not the base plan |
| Next-cycle workshops (TrustNLP, LaMAS, ICLR/NeurIPS multi-agent tracks) | ~Nov 2026–Feb 2027 CFPs | Realistic home once the arXiv version exists |

## 9. This week

- Read PROClaim first — it's the closest prior art and the one a reviewer
  will ask about.
- Write the Section 4 mechanism spec as its own document before writing
  code.
- `git init` this repo, pull RAMDocs, install Ollama, pull the two agent
  models.
- Build the claim-clustering + B0/B1 skeleton.

---
RAMDocs: Wang, Prasad, Stengel-Eskin, Bansal — COLM 2025 ·
github.com/HanNight/RAMDocs. PROClaim: arXiv 2603.28488. Sequential
Consensus: arXiv 2605.19193. Debate or Vote: Choi, Zhu, Li — NeurIPS 2025,
arXiv 2508.17536. Venue and paper details confirmed live as of 2026-08-10;
re-verify before submitting.
