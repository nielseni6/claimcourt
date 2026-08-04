# ClaimCourt — a cross-family LLM jury (LangGraph + OpenRouter)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Results](https://img.shields.io/badge/results-live%20report-2ea44f.svg)](https://nielseni6.github.io/claimcourt/)
[![Tests](https://img.shields.io/badge/tests-offline%2C%20no%20key-informational.svg)](tests/)

> AI assistants can present a claim as settled fact when it is not, and
> checking every claim by hand takes substantial effort. ClaimCourt is a
> jury of LLMs from five model families that flags those **overclaims** and
> verifies the claims that can be settled.

A small, runnable multi-model pipeline: several diverse LLMs each draft an
answer, a different-family model critiques each draft, each author revises
in a capped critique→revise loop, and a jury of diverse judges votes to pick
the winner. All calls go through one OpenRouter key.

**Why this exists.** AI assistants used in academic research can present
claims with a confidence that takes substantial human effort to check, and a
dubious claim that survives unexamined can undermine the validity of the
finished work. This instrument screens for those claims: anything whose
conclusive framing is not warranted is flagged and reported to the
researcher, who verifies it with their own judgment. It directs human
verification; it does not replace it.

Cross-model review fails in predictable ways, so the pipeline is built
against each of them:

- the checker is always a **different model family** than the author —
  same-family review drifts together and rubber-stamps;
- critics and judges see **anonymized candidates** (no model names, critic
  identities stripped) — LLM judges measurably favor familiar names;
- each judge sees candidates in its **own shuffled order** (seeded by judge
  name, so runs stay reproducible) — position bias is real;
- every decision records **inter-judge agreement** and intended-vs-actual
  panel size, so downstream analysis knows exactly what voted.

## Results Validation

Scored against ground-truth labels, in two modes reported separately:
parametric (internal knowledge only) and evidence (grounded in retrieved
sources); auto mode lets a router choose between the two per claim. The
design goal is asymmetric: **cautious from memory,
decisive with cited evidence** — the panel should abstain rather than
confidently hallucinate, commit when it can ground the verdict, and say so
when a claim is *not as settled as it sounds*.
Interactive report: [results site](https://nielseni6.github.io/claimcourt/)
· write-up: [`docs/validation_results.md`](docs/validation_results.md).

| Test | Result |
|---|---|
| Overclaim detection — hand-curated contested/unresolvable claims + settled hard negatives, n=44 ×2 reps | flag precision **1.000**, recall 0.854, **F1 0.921**; all 40 settled hard-negative assessments resolved correctly |
| Post-cutoff claims, parametric mode (unknowable from memory) — Tier-3, n=30 | risk **0.000**: the panel abstains on 25/30 and every commit it does make is correct |
| Post-cutoff claims, forced evidence mode (ceiling test) — Tier-3, n=30 | **1.000 strict at 1.00 coverage**, every verdict cited, 0 retrieval fallbacks |
| Expert biomedical, evidence mode, auto-routed (`--evidence auto`) — SciFact, n=30 | **0.87** strict, risk 0.037; jury splits become labeled abstentions, not coin-flip commits |
| Commonsense — CREAK, n=100 | 0.78 strict, risk **0.049** — 4 wrong commits across 82 committed verdicts |
| General knowledge — FEVER, n=100 | 0.90 strict, risk 0.043 |
| Benchmark NEI/DISPUTED as overclaim labels (Climate-FEVER, SciFact) | weak by construction (F1 0.22–0.40) — audits show mined NEI labels don't measure "world-contested"; reported as a **construct-validity finding** |

The overclaim assessment (`--epistemic`) asks the panel whether a claim's
**conclusive framing is warranted** — status `settled / contested /
unresolvable`, with a rotating dispute-map probe (a neutral survey of the
support and dispute that actually exist) as the counter to unanimous shared
bias. Truth verdicts are `true / false / contested / uncertain`: judges
classify each claim's *checkability* before voting, and committed verdicts
must survive a polar-conflict veto and a commit threshold. Two modes are
reported as separate instruments, never pooled: *parametric* (internal
knowledge only) and *evidence* (verdicts grounded in a shared, archived web
dossier). The ablations compare the jury to solo judges and to a single
frontier model. The jury does not win on average accuracy. What it buys is
protection at the worst case: **fewer wrong commitments, and abstention
instead of guessing when the judges split**. Three judges keep those
properties at 60 % of the cost of five. The write-up lists its caveats
(benchmark contamination, small n on the hard sets, LLM non-determinism) and
documents a regression we introduced, measured, and fixed.

## Flow

```
                 ┌─────────────┐
   task ───────► │  propose    │  N diverse proposers → N candidate drafts
                 └──────┬──────┘  (glm, anthropic, google)
                        ▼
                 ┌─────────────┐
        ┌──────► │  critique   │  each draft reviewed by a DIFFERENT-family critic
        │        └──────┬──────┘  → issues + verdict (accept/revise/reject)
        │               ▼
        │      reject/revise left AND passes < max_revisions?
        │          │ yes                        │ no
        │   ┌──────▼──────┐                     │
        └───┤  revise     │  author fixes       │
            └─────────────┘  its draft          ▼
                                        ┌─────────────┐
                                        │  jury       │  different-family judges
                                        └──────┬──────┘  score + vote; majority wins
                                               ▼
                                          final answer
```

The jury replaces a single judge because a **panel of diverse judges shows less
shared bias than one big judge** (LLM-as-a-jury). Each judge scores every
candidate 0–10 and names a winner; `_aggregate()` combines the votes.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell
pip install -r requirements.txt
copy .env.example .env            # then edit .env, paste your sk-or-... key
```

**Reusing a Hermes Agent key:** if you run
[Hermes Agent](https://hermes-agent.nousresearch.com), skip the `.env` step —
the key from its `.env` (`%LOCALAPPDATA%\hermes\.env` on Windows,
`~/.hermes/.env` on Linux/macOS) is reused automatically. Resolution order is
real env var → project `.env` → Hermes `.env` (configurable via
`key_env_fallback` in `config.yaml`).

## Run

```bash
python run.py "Design a rate limiter for a public API and justify the choice"
python run.py --no-revision "Explain CRDTs in two paragraphs"
python run.py --json "..." > result.json
```

## Configure

Everything lives in `config.yaml`: the proposer list, the critic pool, the
jury (`judges:` list), and settings (`enable_revision`, temperatures,
concurrency, timeout, `panel_aggregation`).

**Model slugs drift.** The defaults (`z-ai/glm-5.2`, `anthropic/claude-sonnet-4.5`,
`google/gemini-2.5-pro`, `deepseek/deepseek-v4-pro`) may not all match OpenRouter's
current catalog — verify and update with:

```bash
python list_models.py gemini      # filter by substring
python list_models.py             # list everything
```

Any model call that fails (bad slug, rate limit, timeout) is logged and its
candidate is dropped; the run continues as long as at least one proposer works.
Critics/judges that return non-JSON (thinking models sometimes emit empty
content) are re-asked once with a strict nudge (`json_retries`) before their
voice is dropped. Critics rotate per candidate and per revise pass, so each
round brings a fresh reviewer — never one from the author's own family.

Verify the machinery offline anytime (free, no key): `python selftest.py`.

## Layout

```
run.py            CLI entry point (single task)
verify.py         claim-level verification: decompose a statement, judges
                  assess each claim true/false/contested/uncertain
batch.py          batch runner over a JSONL dataset, with replications
batch_verify.py   instrument validation: score the panel against labeled
                  claims (accuracy, coverage, confusion, calibration)
convert_dataset.py  sample labeled claims (CREAK / FEVER / Climate-FEVER / SciFact / misconceptions)
selftest.py       offline self-test with stubbed model calls (free, no key)
list_models.py    helper to discover valid OpenRouter slugs
config.yaml       model roles + settings
tests/            pytest suite (offline, deterministic)
ablation/         solo-judge / k-judge / vanilla-baseline scripts behind the ablation results
USAGE.md          setup, testing, config, cost, troubleshooting
hermes_skill/     Hermes Agent skill template + installer (agentic use)
claude_skill/     Claude Code skill template + installer (agentic use)
pcj/
  config.py       load config.yaml + .env
  llm.py          ChatOpenAI pointed at OpenRouter
  schemas.py      pydantic: Critique, Decision (tolerant parsing)
  state.py        LangGraph state
  util.py         tolerant JSON extraction
  nodes.py        propose / critique / revise / jury (+ _aggregate)
  verify.py       claim verification engine (behind verify.py / batch_verify.py)
  epistemic.py    overclaim detection: status panel, dispute-map probe, flag gates
  evidence.py     evidence mode: retrieval, dossier build, per-claim routing
  manifest.py     provenance manifest (config snapshot, versions, token usage)
  graph.py        StateGraph wiring
```

## Extending

- **Best-of-N from one model:** duplicate a proposer entry with a higher
  `temperature` to get diverse drafts from the same model.
- **Tune the jury:** add/remove judges in `config.yaml` (odd counts avoid ties),
  or switch `panel_aggregation` between `majority_vote` and `mean_score`.
- **Reject-only loop:** the loop re-runs on `reject` *or* `revise` verdicts; to
  iterate only on hard `reject`s, narrow the check in `route_after_critique()`.

## Research use

Built to be usable as a research instrument, not just a tool:

- **Provenance manifest** — every run's JSON embeds a `manifest`: full config
  snapshot (models, settings), pipeline git commit, package versions, UTC
  timestamp, per-phase timings, and per-model/role token usage.
- **Claim verification mode** — `python verify.py "statement"` decomposes a
  statement into atomic claims and has the full judge pool assess each as
  true/false/contested/uncertain. Judges classify checkability before voting;
  committed verdicts must clear a polar-conflict veto and a commit threshold
  (`commit_threshold`, `polar_veto_min` in `config.yaml`), with the abstain
  reason recorded per claim. Pre-split claims: `--claims-file claims.txt`.
- **Evidence mode** — `--evidence` / `--evidence auto` grounds claim verdicts
  in a shared, archived web-retrieval dossier (evidence-blind control judges,
  citation-required verdicts, per-claim routing, replayable). Design:
  `docs/evidence_mode_spec.md`. Needs `TAVILY_API_KEY` or `BRAVE_API_KEY`.
- **Overclaim detection** — `batch_verify.py --epistemic` audits whether a
  claim's conclusive framing is warranted (status `settled / contested /
  unresolvable`, dispute-map probe, flag gates); with `status_label`-annotated
  rows it reports flag precision/recall/F1 and the status confusion
  (`score_epistemic`). Works parametric or dossier-grounded.
- **Batch runner** — `python batch.py tasks.jsonl --repeat 5` runs a dataset
  with replications and writes per-run JSONs plus an aggregate `summary.csv`
  (winner, votes, inter-judge agreement, tokens, wall time).
- **Agreement metric** — each decision records the fraction of the jury that
  voted for the winner.
- **Instrument validation** — `batch_verify.py` scores the panel against
  labeled claims: strict/selective accuracy, risk (error rate when
  committing), coverage, abstention breakdown (uncertain vs contested), a
  confusion table, confidence-when-right vs -when-wrong, and — with unlabeled
  NEI/DISPUTED rows — the abstention rate on no-consensus claims.
- **Audit trail** — `--trace` embeds every call's exact prompts and raw
  response in the saved JSON. Optional `seed` setting for providers that
  honor it; `exclude_conflicted_judges` drops judges sharing a family with
  any candidate (a self-family-bias experiment knob).
- **Tests** — `pytest` runs an offline suite (stubbed model calls, no key, no
  cost) covering aggregation, loop control, critic rotation, failure handling,
  and provenance. `python selftest.py` is the dependency-light smoke variant.
- **Citation** — see `CITATION.cff`.

Reproducibility caveats to report in a methods section: LLM output is
non-deterministic even at temperature 0 (provider-side batching/hardware), so
use `--repeat` replications; OpenRouter model slugs point at provider
deployments that can change over time — record the manifest, not just the
model name; and `provider_sort`/fallbacks mean the serving backend may differ
across calls.

## Hermes Agent integration

`hermes_skill/` bundles a skill that lets
[Hermes Agent](https://hermes-agent.nousresearch.com) convene the jury on its
own for high-stakes questions — auto-running cheap `--no-revision` passes and
asking before full runs, then reporting verdict, vote tally, and dissent.

```bash
python hermes_skill/install_hermes_skill.py
```

The same integration exists for Claude Code (personal-scope skill,
available in every project):

```bash
python claude_skill/install_claude_skill.py
```

Both share the behavior contract: self-contained briefs, auto-run only for
cheap/verify modes, ask before full runs, verdict + vote + dissent reporting.
See `USAGE.md` for details.

## License

MIT — see `LICENSE`.
