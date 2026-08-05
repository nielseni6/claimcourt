# Usage — ClaimCourt pipeline

How to set up, test, and run the multi-model jury pipeline. For the *design*
(why diverse families, how the loop/jury work), see `README.md`.

Commands are shown for Windows PowerShell; Linux/macOS equivalents in
parentheses where they differ. Run everything from the repo root.

---

## 1. Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # (source .venv/bin/activate)
pip install -r requirements.txt
```

Requires Python 3.10+.

## 2. API key

You need an OpenRouter key (https://openrouter.ai/keys) with some credit.
The pipeline finds it in this order; pick whichever fits:

1. **Environment variable** — `OPENROUTER_API_KEY` already set in your shell.
2. **Project `.env`** — `Copy-Item .env.example .env` (`cp` on Unix), then
   paste your key in.
3. **Hermes Agent fallback** — if you run [Hermes Agent](https://hermes-agent.nousresearch.com),
   the key in its `.env` is reused automatically
   (`%LOCALAPPDATA%\hermes\.env` on Windows, `~/.hermes/.env` on Linux/macOS).
   One key, both tools. Paths configurable via `key_env_fallback` in `config.yaml`.

Priority is env var → project `.env` → Hermes `.env`. If your machine
exports an *unrelated* `OPENROUTER_API_KEY` user-wide (another project's key),
set `key_file_wins: true` under `openrouter:` so the `.env` files outrank it.
Otherwise the env var silently wins and bills the wrong account. Every run's
manifest records `api_key.source` and a key fingerprint (`sha256_10`), so you
can always audit which key actually ran.

## 3. Pre-flight checks (free, no API cost)

**Offline self-test** (stubbed model calls; verifies graph wiring, the revise
loop, critic rotation, JSON-retry, and jury aggregation):
```powershell
python selftest.py
```
Expect `ALL CHECKS PASSED`.

**Full test suite** (same coverage plus failure injection, config back-compat,
and the run manifest; requires `pip install -r requirements-dev.txt`):
```powershell
pytest
```

**Key check:**
```powershell
python -c "from pcj.config import load_config; import os; load_config('config.yaml'); print('key found:', bool(os.environ.get('OPENROUTER_API_KEY')))"
```

**Model slugs** (OpenRouter renames and retires models, so verify before the
first run):
```powershell
python list_models.py glm         # filter by substring; no arg = full catalog
```
If any model in `config.yaml` isn't listed, edit it to a valid slug.

## 4. Smoke test (cheap — one pass, ~11 calls)

```powershell
python run.py --no-revision "Explain the CAP theorem in two short paragraphs"
```

Expect CANDIDATES → CRITIQUES → JURY DECISION → FINAL ANSWER, plus a line
confirming results were saved to `outputs\`.

## 5. Full run

```powershell
python run.py "Design a rate limiter for a public API and justify the choice"
```

**Options:**
| Flag | Effect |
|------|--------|
| `--no-revision` | Skip the critique→revise loop (faster/cheaper, one review pass) |
| `-f, --file PATH` | Read the task from a UTF-8 text file (for long prompts) |
| `--json` | Print the full result object as JSON instead of the formatted view |
| `--config PATH` | Use a different config file (default `config.yaml`) |

## 6. Reading the output

Printed to the console **and** saved to disk every run:

- `outputs\last_run.json` — full structured result (candidates, critiques, jury votes, final).
- `outputs\last_answer.md` — just the winning answer, clean.
- `outputs\run_<timestamp>.json` — archived copy per run, so history is never overwritten.

> Windows consoles can garble non-ASCII characters. If the console looks
> messy, read the files in `outputs\` — always clean UTF-8.

Sections:
- **CANDIDATES** — each proposer's draft (`[revised]` if the loop revised it).
- **CRITIQUES** — reviewer, verdict (`accept`/`revise`/`reject`), severity-tagged issues.
- **JURY DECISION** — winner, aggregation method, vote tally, mean scores, each judge's rationale.
- **FINAL ANSWER** — the winning candidate's text.

## 7. Configuration

Everything lives in `config.yaml`:

- **`proposers`** — models that draft answers. One per family for diversity.
- **`critics`** — review pool. Each draft is critiqued by a **different family**
  than its author, rotated per candidate *and* per revise pass.
- **`judges`** — the jury. All vote; majority wins, ties broken by mean score.
  Odd counts avoid ties.
- Keep each entry's `family:` accurate; the different-family rule depends on it.

| Setting | Default | Meaning |
|---------|---------|---------|
| `enable_revision` | `true` | Run the critique→revise loop |
| `max_revisions` | `1` | Cap on revise passes — shipped value (code default `3`); loop stops early once critics stop flagging |
| `temperature` | `0.7` | Proposer/revise sampling |
| `critic_temperature` | `0.2` | Critics evaluate — near-deterministic |
| `judge_temperature` | `0.0` | Judges are deterministic |
| `json_retries` | `1` | Extra attempts when a checker returns non-JSON |
| `max_concurrency` | `8` | Parallel model calls — keep ≥ jury size |
| `request_timeout` | `120` | Seconds per call |
| `max_tokens` | `4096` | Cap per-call output; `null` = unbounded (slower, pricier) |
| `provider_sort` | `throughput` | OpenRouter backend routing: `throughput`/`latency`/`price`/`null` |
| `panel_aggregation` | `majority_vote` | or `mean_score` |
| `commit_threshold` | `0.6` | Claim verification: winner's share of polar (true+false) votes required to commit |
| `polar_veto_min` | `2` | Claim verification: true AND false each ≥ this → jury is split → abstain as `contested` (0 disables) |
| `seed` | `null` | Sampling seed (honored by some providers; recorded in manifest) |
| `trace` | `false` | Archive exact prompts + raw responses per call (or `--trace` flag) |
| `exclude_conflicted_judges` | `false` | Drop judges sharing a family with any candidate (bias experiment knob) |

## 8. Cost

Roughly output tokens × number of model calls. With 3 proposers + 5 checkers:
- `--no-revision`: ≈ **11 calls**.
- Full (shipped `max_revisions: 1`): ≈ **14–17 calls** when the loop
  triggers; raising `max_revisions` to 3 allows up to ≈ 26.

To economize: `--no-revision` or shrink the pools.

### Speed

A full run at the shipped `max_revisions: 1` is up to 5 *sequential* rounds
(propose → critique → revise → critique → jury), and every round waits for
its slowest model. Each phase prints `[timing] <phase>: N.Ns` so you can see
where time goes. Levers, in order of impact:

1. **`--no-revision`** — collapses 5 rounds to 3. The single biggest win; this
   is also what the Hermes skill auto-runs.
2. **Keep `max_revisions` at 1** — each extra pass adds two rounds, and the
   returns diminish fast (critics often keep saying "revise").
3. **Swap thinking-heavy checkers for fast variants** — reasoning models
   (e.g. `google/gemini-2.5-pro`, `deepseek/deepseek-v4-pro`) are the slowest
   voices in critique and jury rounds; flash/lite variants (e.g.
   `google/gemini-3.5-flash`) are several times faster.
4. **`provider_sort: throughput`** (default) — routes each call to that
   model's fastest OpenRouter backend. Set `price` to optimize cost instead.
5. **`max_tokens`** (default 4096) — bounds generation time; unbounded drafts
   also slow every downstream critic/judge that reads them.
6. **`max_concurrency` ≥ jury size** (default 8) — otherwise the jury votes in
   two waves.

## 9. Research use: batch runs, records, replication

**Batch a dataset.** Write tasks as JSONL (`id` optional; line number used if
absent):
```json
{"id": "q1", "task": "Design a rate limiter for a public API"}
{"id": "q2", "task": "Is P = NP? Summarize the state of the art."}
```
Run it, with replications:
```powershell
python batch.py tasks.jsonl --repeat 5 --no-revision
```
Outputs land in `outputs\batch\<timestamp>\`: one JSON per run plus
`summary.csv` with columns `task_id, rep, winner_id, winner_model, votes,
agreement, winner_mean_score, revise_passes, wall_s, input_tokens,
output_tokens, out_file`. The summary flushes per row, so an interrupted batch
keeps everything completed so far. Runs are sequential by design (each run is
already concurrent internally; serial keeps rate limits and cost predictable).

**Run records.** Every run JSON (single or batch) embeds a `manifest`:
task, UTC timestamp, pipeline git commit, config path, full model roster
(with per-model reasoning effort), all settings, Python/package versions,
revise passes, per-phase timings, and token usage totaled by model and role.
Archive the JSON and your methods section writes itself.

**Replication guidance.** LLM output is non-deterministic even at
temperature 0 (provider-side batching/hardware). Report jury behavior across
`--repeat N` runs (vote distributions and the `agreement` column) rather
than a single sample. Model slugs resolve to provider deployments that drift
over time; the manifest records what actually ran.

**Claim verification.** Fact-check a statement instead of answering a question:
```powershell
python verify.py "The Great Wall is visible from space and predates the Roman Empire."
python verify.py --claims-file claims.txt      # one pre-split claim per line
```
The statement is decomposed into atomic claims (first proposer model), then
every judge assesses each claim independently. Each judge first classifies
**checkability** (well-established / contested / unverifiable /
outside-my-knowledge) and then votes `true`/`false`/`contested`/`uncertain` +
confidence 0–100; in parametric mode a judge whose own classification is not
"well-established" cannot commit true/false. Aggregation is plurality with
two **commit gates**: a polar-conflict veto (≥ `polar_veto_min` votes on each
polar side → the jury is split → `contested`) and a `commit_threshold` on the
winner's share of polar votes. `contested` means "credible sources disagree",
`uncertain` means "cannot verify"; both are abstentions, reported separately,
with the `abstain_reason` recorded per claim. Results print as a table and
save to `outputs\verify_<stamp>.json` with the same run manifest.

**Validate the instrument.** Before relying on panel verdicts in a study,
measure its error rate on claims with known ground truth:
```powershell
python convert_dataset.py creak --n 100        # or: fever | climate-fever | scifact | misconceptions
python batch_verify.py datasets/creak_100.jsonl --repeat 3
```
`convert_dataset.py` samples balanced true/false claims from public
benchmarks via the Hugging Face datasets-server — no extra dependencies:
CREAK and FEVER gold-evidence (general knowledge), Climate-FEVER (real-world
climate claims), SciFact (expert-written biomedical findings, the hardest
set), and BIG-bench misconceptions (common false beliefs). Deterministic with
`--seed`; `--include-unlabeled N` adds NEI/DISPUTED claims (climate-fever) for
probing the panel's `uncertain` behavior. **Contamination caveat:** these benchmarks
predate the pool models' training cutoffs, so accuracy on them is an upper
bound. Complement with hand-written post-cutoff claims for an honest number.
Input lines: `{"id": "c1", "claim": "...", "label": "true"}` (label optional;
unlabeled claims are assessed but excluded from metrics). Produces
`summary.csv` (one row per claim×rep with verdict, correct, agreement,
confidence) and `metrics.json`: **strict accuracy** (abstentions count wrong),
**selective accuracy** (accuracy when the panel commits), **risk**
(1 − selective: the error rate when committing, the number a
hallucination-averse instrument minimizes), **coverage**, an
**abstention breakdown** (`uncertain` vs `contested`), a confusion table,
mean confidence on correct vs incorrect decisions, and, when unlabeled
NEI/DISPUTED rows are present, their **abstention rate** (the panel should
abstain on no-consensus claims; committing there is the failure mode).

**Audit trail.** Add `--trace` to `run.py` / `verify.py` / `batch_verify.py`
(or set `trace: true`) to embed every call's exact system prompt, user prompt,
and raw response in the saved JSON. Large but complete: exactly what a
reviewer asks for.

**Evidence mode** (dossier-based retrieval; design: `docs/evidence_mode_spec.md`):
```powershell
python verify.py --evidence "recent claim"          # force evidence mode
python batch_verify.py claims.jsonl --evidence auto # route per claim (stage 1 regex / stage 2 router / stage 3 escalation)
python batch_verify.py claims.jsonl --evidence --dossier-from outputs\verify_batch\<run>  # replay archived dossiers
```
Requires a search key: `TAVILY_API_KEY` or `BRAVE_API_KEY`, resolved the same
way as the OpenRouter key (including the Hermes `.env` fallback), or a
self-hosted SearXNG. One shared dossier per claim (archived in the run JSON
for replay), evidence-blind control judges (`evidence_shift` measures how
much the evidence moved the panel), uncited verdicts downgrade to
`uncertain`, and retrieval failures fall back to parametric and are marked
as such (`evidence_status`). Parametric and evidence results
are different instruments; report them side by side.

**Overclaim detection** (`--epistemic`; design + validation:
`docs/validation_results.md` §2):
```powershell
python batch_verify.py datasets/overclaims_v1.jsonl --epistemic              # parametric
python batch_verify.py datasets/overclaims_v1.jsonl --epistemic --evidence   # dossier-grounded
```
Instead of judging truth, the panel audits whether a claim's **conclusive
framing is warranted**. Each judge classifies the claim's status as
`settled` (a consensus/verifiable answer exists; debunked myths are settled),
`contested` (credible sources genuinely disagree today), or `unresolvable`
(open question, unfalsifiable framing, or facts unavailable), and the claim is
**flagged as an overclaim when its aggregated status ≠ settled**. Before the
panel votes, a rotating critic-pool model writes a neutral **dispute map**
(what support and dispute actually exist, and where popular belief diverges
from evidence) that every judge must confront, which counters unanimous
shared bias. Aggregation: `contested` on ≥ `epistemic_contested_min`
contested votes or a true-vs-false polar conflict; `unresolvable` on a
non-settled majority; otherwise `settled` with the truth verdict under the
usual commit gates. Dataset rows may carry `status_label`
(settled/contested/unresolvable) and `label` (truth, for settled rows);
`metrics.json` then reports **flag precision/recall/F1**, the 3×3 status
confusion, and truth accuracy on the settled subset (`score_epistemic`).
Config knobs: `epistemic_contested_min`, `epistemic_probe`.

**Validity design notes** (worth citing in methods): candidates are
anonymized for critics and judges (no model names; critic identities
stripped); each judge sees candidates in its own shuffled order (seeded by
judge name, deterministic across runs); decisions record `agreement` and
`panel_size` (intended vs actual) so dropped voices are visible in analysis.

**Citing.** `CITATION.cff` at the repo root.

## 10. Claude Code integration (agentic use)

A personal-scope Claude Code skill lets Claude convene the jury from any
project on this machine:

```powershell
python claude_skill/install_claude_skill.py
```

Installs to `~/.claude/skills/claimcourt/SKILL.md` (project scope instead:
`--skills-dir <repo>/.claude/skills`). Same behavior contract as the Hermes
skill: self-contained briefs, auto-run for cheap/verify modes, ask before full
runs, verdict + vote + dissent reporting. Invoke explicitly with
`/claimcourt` or by asking Claude to "convene the jury"; Claude also
auto-invokes it for high-stakes questions. Re-run the installer if the repo
moves.

## 11. Hermes Agent integration (agentic use)

A bundled skill lets [Hermes Agent](https://hermes-agent.nousresearch.com)
convene the jury on its own for high-stakes questions. Install it:

```powershell
python hermes_skill/install_hermes_skill.py
```

The installer fills in your machine's absolute paths and copies the skill to
Hermes' skills directory (auto-detected per OS; override with `--skills-dir`).
Re-run it if you move this repo. Verify with `hermes skills list`: look for
`claimcourt`, source `local`.

What the skill teaches Hermes:
- **Triggers:** high-stakes/contested/correctness-critical questions, genuine
  uncertainty about its own answer, or explicit phrases like "convene the
  jury" / "verify this across models".
- **Spend policy:** may auto-run cheap `--no-revision` runs; must ask you
  before a full revise-loop run.
- **Reporting:** verdict, vote tally, dissent, and surviving critical/major
  critique issues — always attributed to the jury.

## 12. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `OPENROUTER_API_KEY is not set` | Provide the key via one of the three options in §2. |
| `[propose/critique/jury] <model> failed: ... 400/404` | Bad slug — run `list_models.py`, fix `config.yaml`. |
| `no valid JSON after N attempt(s)` | That model returned empty/non-JSON even after the automatic retry (common with "thinking" models on JSON-only tasks). The fallback drops that one voice; if persistent, raise `json_retries` or swap that slug for a non-reasoning variant. |
| `All proposers failed` | Key missing/invalid, or every proposer slug is wrong. |
| Timeouts / rate limits | Raise `request_timeout`, lower `max_concurrency`. |
| Console text looks garbled | Cosmetic — read the files in `outputs\`. |
| Hermes doesn't see the skill | Re-run the installer; check `hermes skills list` for `claimcourt`; confirm the skills dir with `--skills-dir`. |
| Wrong account being billed | Check `manifest.api_key` (source + fingerprint) in any run JSON. A user-wide env var from another project wins by default; set `key_file_wins: true` under `openrouter:`. |
| `evidence backend 'tavily' needs TAVILY_API_KEY` | Evidence mode needs a search key: get one (tavily.com / brave.com/search/api), put it in the Hermes `.env` or project `.env`, or switch `evidence.backend`. Parametric mode is unaffected. |

## 13. Quick reference

```powershell
.\.venv\Scripts\Activate.ps1                 # activate  (source .venv/bin/activate)
python selftest.py                           # offline self-test (free)
python list_models.py <substring>            # find valid slugs
python run.py --no-revision "quick task"     # cheap smoke test
python run.py "your real task"               # full run
python run.py --file mytask.txt              # long task from a file
python batch.py tasks.jsonl --repeat 5       # dataset with replications
python verify.py "statement to fact-check"   # claim-level verification
python batch_verify.py claims.jsonl          # score panel vs ground-truth labels
pytest                                       # full offline test suite
python hermes_skill/install_hermes_skill.py  # (re)install the Hermes skill
python claude_skill/install_claude_skill.py  # (re)install the Claude Code skill
# results: outputs\last_run.json, last_answer.md, run_<timestamp>.json
```
