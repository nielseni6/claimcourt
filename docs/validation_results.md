# Instrument validation results

How well does the multi-model jury judge the truth of a claim — and, just as
important, does it *know when it cannot*? This document reports every
validation run to date across three instrument versions, with the raw metrics,
per-claim evidence, and the caveats a methods section would have to disclose.

The instrument's headline purpose is **overclaim detection**: flagging claims
*written as* conclusive that are actually contested or not concludable. Truth
verification (§2–§6) is the substrate — it is where the panel, gates, and
evidence machinery were built and validated — and §7 validates the
overclaim-detection layer on top of it, including a construct-validity finding
about what benchmark NEI labels do and do not measure. §8 reports the
ablations: what the jury buys over one strong model, and how many judges are
actually needed.

The instrument is built for AI-assisted academic research. An AI assistant
can present claims with a confidence that takes substantial human effort to
check, and a dubious claim that survives unexamined can undermine the
validity of the finished work. The panel's job is to identify those claims
early: any claim whose conclusive framing is not warranted is flagged and
reported to the researcher, who verifies it with their own judgment. It is a
screening instrument — it directs human verification rather than replacing
it.

The panel is treated as a **measuring instrument**, not a chatbot: before its
verdicts can be trusted in a study, its error rate against ground-truth labels
has to be characterized. That is what `batch_verify.py` does, and what follows
is the record — including one regression we introduced, measured, and fixed
(§6).

> **Two modes, never pooled.** *Parametric* mode judges a claim from the
> models' internal knowledge alone. *Evidence* mode grounds every verdict in a
> shared, archived web-retrieval dossier. These are **different instruments**
> with different failure modes; their numbers are reported side by side but
> never averaged. Every artifact stamps `verification_mode` per claim. The
> overclaim-detection assessment (`--epistemic`, §7) exists in both modes and
> follows the same rule.

---

## 1. Instrument versions

Three instrument versions appear in this record. **Every number in this
document carries a version tag** — v1 and v2 differ by one panel model, v3/v3.1
by judging procedure. Numbers across versions are compared, never mixed.

| Version | Panel | Judging procedure |
|---|---|---|
| **v1** | qwen3.7-max, **grok-4.3**, gemini-3.5-flash, minimax-m3, deepseek-v4-pro | plurality vote; verdicts true/false/uncertain |
| **v2** | grok-4.3 → **nemotron-3-ultra-550b** | same procedure as v1 |
| **v3** | same as v2 | checkability-first prompts, calibration rubric, `contested` verdict, polar-conflict veto + commit threshold |
| **v3.1** | same as v2 | v3 parametric procedure + **decisive citation-guarded evidence prompt** (shipping) |
| **epistemic mode** | same panel | status-first overclaim assessment on top of the v3.1 gates (`--epistemic`, §7) — not a new version; a different question asked of the same instrument |

The v3/v3.1 additions, briefly:

- **Checkability-first prompting** — each judge must classify the claim
  (*well-established / contested / unverifiable / outside-my-knowledge*)
  before voting; a judge that calls the claim contested cannot commit
  true/false. In parametric mode, *unverifiable* and *outside-my-knowledge*
  also force that judge's vote to abstain.
- **`contested` verdict** — distinct from `uncertain`: "credible sources
  genuinely disagree" vs. "I don't know." Both count as abstention for
  scoring; they are reported separately (`abstention_breakdown`).
- **Commit gates** (aggregation): a committed true/false verdict must not face
  ≥ 2 opposing polar votes (*polar-conflict veto* → `contested`) and must hold
  ≥ 60 % of the polar votes (*commit threshold*, config-tunable). Chosen by an
  offline re-aggregation sweep of archived panels before any new API spend.
- **v3.1 evidence-mode fix** — the v3 caution rubric regressed evidence mode
  (§6); v3.1 restores a decisive evidence prompt: *if reliable cited evidence
  settles the claim, commit and cite*. Grounding is enforced structurally
  (citation-or-downgrade + commit gates), not by prompt-level hedging.

### Metrics glossary

- **Strict accuracy** — fraction of all labeled claims judged correctly;
  abstentions count as **wrong**.
- **Selective accuracy** — accuracy among claims the panel committed on.
- **Risk** — 1 − selective accuracy: the error rate *when the panel speaks*.
  For a hallucination-averse instrument this is the number to minimize.
- **Coverage / uncertain rate** — fraction committed / abstained.
- **Abstention breakdown** — `uncertain` vs `contested` among abstentions.
- **Evidence shift** — fraction of evidence-blind control judges disagreeing
  with the dossier panel (how much the evidence moved the verdict).

---

## 2. Parametric results: v2 baseline vs. v3

One replication per claim. CREAK, SciFact, and Tier-3 baselines are v2
(same panel as v3 — clean instrument-only comparisons). FEVER and
Climate-FEVER baselines are **v1** (panel differs too; tagged †).

Four of the five datasets are sampled from public benchmarks — FEVER
(general knowledge from Wikipedia), CREAK (commonsense reasoning about
entities), Climate-FEVER (real-world climate claims, many of them contested
framings), and SciFact (expert-written biomedical claims with
abstract-relative labels); see §10 for the contamination caveat. The fifth,
**Tier-3 (post-cutoff)**, is hand-written: 30 claims about verifiable public
events from 2026 that occurred after the training cutoff of every model in
the panel, constructed as balanced true/false pairs about the same events
(for example, which team won a championship series, and which player was
named its most valuable player). These claims can be verified from retrieved
web evidence but cannot be known from model memory, so the set tests whether
parametric mode abstains when it has no way of knowing (this section) and
serves as the ceiling test for the retrieval loop (§4). Being hand-written
and post-cutoff, it is the one regime that benchmark contamination cannot
inflate.

| Dataset (n) | Version | Strict | Selective | **Risk** | Coverage | Abstentions (u/c) |
|---|---|---:|---:|---:|---:|---|
| FEVER (100) | v1† | 0.950 | 0.969 | 0.031 | 0.98 | 2 / — |
| | v3 | 0.900 | 0.957 | 0.043 | 0.94 | 5 / 1 |
| CREAK (100) | v2 | 0.860 | 0.905 | 0.095 | 0.95 | 5 / — |
| | v3 | 0.780 | **0.951** | **0.049** | 0.82 | 13 / 5 |
| Climate-FEVER (60) | v1† | 0.600 | 0.706 | 0.294 | 0.85 | 9 / — |
| | v3 | 0.467 | 0.737 | 0.263 | 0.63 | 5 / 17 |
| SciFact (30) | v2 | 0.767 | 0.920 | 0.080 | 0.83 | 5 / — |
| | v3 (rep 1) | 0.500 | 0.882 | 0.118 | 0.57 | 5 / 8 |
| | v3 (rep 2) | 0.533 | 0.889 | 0.111 | 0.60 | 5 / 7 |
| Tier-3 (30) | v2 | 0.200 | 0.667 | 0.333 | 0.30 | 21 / — |
| | v3 | 0.167 | **1.000** | **0.000** | 0.17 | 25 / — |

Reading it:

- **v3 trades coverage for commitment safety.** On every dataset the strict
  score drops (the abstention tax) while risk falls or holds. Whether that
  trade is right depends on the use case; for "never confidently hallucinate,"
  it is the intended direction.
- **CREAK (clean same-panel comparison): wrong commits halved**, 9 → 4;
  risk 0.095 → 0.049.
- **Tier-3: the headline.** On post-cutoff claims the v2 panel wrongly
  committed on a third of its commitments — at ~99 reported confidence. v3
  commits 5 times and is right all 5 (**risk 0.000**). Parametric mode now
  behaves correctly on structurally unknowable claims: it abstains.
- **SciFact shows the overshoot.** Coverage collapses to ~0.6 and risk *rises*
  slightly: checkability-first prompting makes judges bail on expert
  biomedical claims without making the surviving commits safer. Two
  independent replications agree within one claim — this is stable behavior,
  not noise. The remedy is routing, not prompting: `--evidence auto` recovers
  these claims (§5).
- **Climate-FEVER abstentions are now correctly *labeled*:** 17 of 22 are
  `contested`, matching what the dataset is — contested-science framings.

### The abstention testbed (NEI/DISPUTED claims)

Climate-FEVER ships 20 claims labeled NOT_ENOUGH_INFO / DISPUTED — claims with
**no consensus answer**, where committing is the failure. These run unlabeled
alongside the 60 labeled claims:

| Instrument | Abstained on no-consensus claims |
|---|---:|
| v1 (archived-vote replay) | 4 / 20 |
| v3 (live) | **8 / 20** |

Doubled, but far from solved: v3 still committed (mostly "false") on 12 of 20.
The offline sweep explains why gates can't fix this alone — on many contested
claims the judges are *unanimously* wrong together, so no vote-split rule can
fire. Progress here has to come from judge-level dispute awareness; the
checkability prompt is the first step, not the last.

### Calibration note

The v3 calibration rubric did **not** reliably widen the confidence gap
(confidence-when-right minus confidence-when-wrong): CREAK +9.2 → +2.9,
FEVER +0.6 → +1.7, SciFact +4.7 → +3.2. Self-reported confidence remains a
weak signal — commitment safety in this instrument comes from the gates and
checkability coercion, not from trusting the confidence number.

---

## 3. SciFact: parametric vs. evidence (v2 headline, retained)

The v2-era paired comparison (same 30 expert biomedical claims, parametric vs
`--evidence auto`) remains the cleanest demonstration of what retrieval fixes:

| Metric | v2 parametric | v2 evidence (auto) |
|---|---:|---:|
| Strict accuracy | 0.767 | **0.933** |
| Coverage | 0.833 | 0.967 |
| Wrong→fixed / broken | — | **+5 / 0** |

Evidence corrected priors in both directions — the TNFAIP3 pair (opposite-
polarity claims about the same gene, both recovered at 1.0 agreement) — with
zero regressions. The two residual cases are instructive and persist across
every instrument version since:

- **`scifact_1072`** (label true): the panel reads the fetched primary source
  (Rhee et al., JAMA 2017) as *declining* raw sepsis mortality and votes
  false; the SciFact label keys on a composite endpoint that was flat. A
  ground-truth ambiguity surfaced by grounding, not a retrieval error.
- **`scifact_1184`** (label false): an unverifiable $5B/7% quantitative claim;
  the panel abstains unanimously. Desired behavior that scores strict-wrong.

---

## 4. Evidence-mode ceiling test (Tier-3)

The harness test for the retrieval loop: 30 post-cutoff claims parametric mode
*cannot* know (v2/v3 strict ≤ 0.20), rerun in forced evidence mode.

| Metric | v1† | v3 | **v3.1** |
|---|---:|---:|---:|
| Strict accuracy | 0.967 | 0.800 | **1.000** |
| Coverage | 1.000 | 0.833 | **1.000** |
| Risk | 0.033 | 0.040 | **0.000** |
| Citation coverage | 1.00 | 1.00 | 1.00 |
| Retrieval fallbacks | 0 | 0 | 0 |
| Mean evidence shift | 0.833 | 0.567 | 0.700 |

v3.1 is **perfect on the ceiling test**: 30/30 committed and correct, every
verdict citing dossier items, the blind control confirming the dossier (not
priors) drove the verdicts. The retrieval loop is validated at a higher bar
than any previous version. (The v3 column is the regression story — §6.)

---

## 5. SciFact evidence-auto: the shipping configuration

`--evidence auto` on the 30 SciFact claims — router sends 27/30 to evidence,
keeps 3 parametric; 0 fallbacks; citation coverage 1.0 in all versions:

| Metric | v2 | v3 | **v3.1** |
|---|---:|---:|---:|
| Strict accuracy | 0.933 | 0.700 | **0.867** |
| Selective accuracy | 0.966 | 0.955 | 0.963 |
| Risk | 0.034 | 0.045 | **0.037** |
| Coverage | 0.967 | 0.733 | 0.900 |

The v3.1 per-claim picture (26/30 correct): `scifact_1072` and `scifact_1184`
behave exactly as in v2 (defensible label disagreement; principled
abstention). The two claims v3.1 loses relative to v2 (`scifact_1069`,
`scifact_1097`) are **split-jury abstentions** (2-2 ties → abstain), not wrong
commits — the gates converting disagreement into abstention, which is the
declared design intent. Risk is statistically indistinguishable from v2 at
n = 30, with the added property that jury splits no longer resolve by
coin-flip plurality.

---

## 6. The v3 evidence regression — found, measured, fixed

Full disclosure, because it is the most instructive result in this record.

v3 applied the same cautious two-step prompt and "textbook facts only"
calibration rubric to **both** parametric and evidence judging. On the
parametric side this delivered the risk wins in §2. On the evidence side it
was a pure loss: ceiling strict 0.967† → 0.800, SciFact-auto 0.933 → 0.700,
with **flat risk** — dossier judges declared post-cutoff claims
"outside-my-knowledge" *while holding a dossier that settled them*, and
abstained. Retrieval itself never failed (0 fallbacks, citation coverage 1.0
throughout).

The v3.1 fix separates epistemic situations:

- **Parametric = cautious.** Reasoning from memory keeps the full v3
  machinery: checkability coercion, calibration rubric, gates.
- **Evidence = decisive, structurally guarded.** The evidence prompt says:
  *if reliable cited evidence settles the claim, commit and cite it.*
  Groundedness is enforced by the citation-or-downgrade rule and the commit
  gates — an uncited commitment is downgraded regardless of what the prompt
  allowed. The `outside-my-knowledge` coercion does not apply to dossier
  judges (a cited commit on a post-cutoff fact is the *point* of evidence
  mode); `contested` coercion applies everywhere.

Result: §4 — ceiling recovered to 1.000/1.000/0.000. The general lesson:
**caution belongs at the point of ignorance, not at the point of evidence.**
Prompt-level hedging applied indiscriminately destroys exactly the verdicts
the retrieval pipeline exists to enable; structural guards (citations, gates)
provide safety without the timidity.

---

## 7. Overclaim detection — flagging unwarranted certainty

The abstention testbed (§2) exposed the instrument's real gap: on claims with
no consensus answer, the judges are often *unanimously* wrong together, and the
v3 checkability side-signal measured only 0.50 recall / 0.17 precision as a
contested-claim detector. So the capability was rebuilt as its own assessment
(`batch_verify.py --epistemic`, `pcj/epistemic.py`) that asks the status
question **directly**:

- **Status taxonomy.** Each judge classifies the claim — written as settled
  fact — as `settled` (a consensus/verifiable answer exists, either
  direction; debunked myths are settled), `contested` (credible sources
  genuinely disagree today), or `unresolvable` (open question, unfalsifiable
  or vague framing, or facts unavailable). **Flag = status ≠ settled**: "the
  conclusive framing is not warranted."
- **Dispute-map probe.** Before the panel votes, a rotating critic-pool model
  writes a neutral survey of the support and dispute that *actually exist*
  (plus where popular belief diverges from evidence). Judges must confront
  this map — the counter to unanimous shared bias. The probe *maps* the
  landscape; it never argues a side.
- **Aggregation with teeth.** Claim status is `contested` on ≥ 2 contested
  votes **or** a true-vs-false polar conflict in the truth verdicts (judges
  who split on truth are demonstrating dispute, whatever they said in
  status); `unresolvable` on a non-settled majority; otherwise `settled`,
  with the truth verdict aggregated under the v3 commit gates. An offline
  sweep of stored panels confirmed this shipped rule is near-optimal;
  gating on the probe's credibility score did **not** generalize.

### 7.1 The positive control: `overclaims_v1`

A hand-curated set of 44 claims, every one written in conclusive language:
14 genuinely **contested** (live scientific debates), 10 **unresolvable**
(open/unfalsifiable questions), and 20 **settled hard negatives** —
provocative-sounding but factually resolved claims, where flagging would be
hedging. Two replications (88 assessments, `overclaims_v1_merged_metrics.json`):

| Metric | Value |
|---|---:|
| Flag precision | **1.000** |
| Flag recall | 0.854 |
| Flag F1 | **0.921** |
| Settled subset: truth accuracy | **40/40** at 1.00 coverage |

Zero false alarms: not one settled hard negative was flagged, and every one of
the 40 settled-claim truth verdicts was correct at full coverage — the
instrument does not buy dispute-sensitivity by hedging on resolved questions.
The recall misses concentrate in 4 contested claims (7 of 48 positive
assessments) from nutrition/psychology replication debates that judges
declare settled; the 10 unresolvable claims were never mistaken for settled
(status confusion: 12 `unresolvable→contested`, 8 `unresolvable→unresolvable`
— the flag fires either way).

### 7.2 The construct-validity finding: benchmark NEI is not "contested"

Two attempts to validate the same detector on *mined* benchmark labels
produced weak scores — and per-claim audits show the labels, not the
detector, are what mostly fails to measure overclaiming:

| Testbed | Flag P | Flag R | Flag F1 |
|---|---:|---:|---:|
| overclaims_v1 (hand-curated) | 1.000 | 0.854 | **0.921** |
| Climate-FEVER NEI/DISPUTED, parametric | 0.267 | 0.200 | 0.229 |
| Climate-FEVER NEI/DISPUTED, evidence | 0.235 | 0.200 | 0.216 |
| SciFact NEI (20 settled + 20 NEI) | 0.467 | 0.350 | 0.400 |

- **Climate-FEVER** (20 NEI/DISPUTED rows as positives; best sweep rule
  reaches only F1 ≈ 0.29): the audit found **14 of the 20 "positives" are
  debunked climate-skeptic talking points** that the evidence panel settles
  as false, mostly unanimously. Benchmark NEI records what the *annotators*
  could not resolve from their sources, not what the world contests.
  Dispute-aware retrieval did not lift F1 (0.216 vs 0.229) — because the
  evidence, correctly, settles those claims. What evidence mode *did* flag is
  defensible: an Australia-emissions counterfactual, disaster-loss
  normalization, the CO₂ residence-time definition.
- **SciFact NEI** is *abstract-relative*: NOT_ENOUGH_INFO means the paired
  abstract doesn't settle the claim, not that science doesn't. 13 of 20 NEI
  claims the panel called settled (11 unanimously) are narrow textbook facts.
  Meanwhile all 8 "false positives" on settled rows are clinical
  comparative-effectiveness questions that **are** live debates in the wider
  literature — the flags disagree with the labels in the direction of being
  right. The correctly flagged positives include both halves of the
  opposite-polarity pair `scifact_1074`/`1075`.
- Side effect worth reporting: on the 60 truth-labeled Climate-FEVER rows,
  the epistemic evidence run *improved* truth measurement over parametric
  (accuracy-when-decided 0.673 → 0.723, strict 0.550 → 0.567) without
  mass-flagging (13/60 flagged vs 11/60 parametric), and surfaced 10
  unanimous contra-label verdicts that are label-noise candidates.

**Standing conclusion (three datasets):** mined benchmark NEI/DISPUTED labels
do not measure the overclaim construct; only the hand-curated set does. The
0.921 F1 is the headline *because* its labels were authored against the
construct; the benchmark runs are reported as a measurement-validity finding,
not as detector failure — and as a warning to anyone tempted to validate a
dispute detector on NEI labels.

---

## 8. Ablations — what the jury actually buys

Three free ablations (offline re-scoring of archived panel votes) plus two
paid baselines answer the obvious question: *why convene five models?*

### 8.1 Solo judges: better on average, worse when it matters

Each judge's archived solo verdicts re-scored as its own instrument (same
claims, same v3 gates where applicable; 380 labeled claims pooled across the
v3/v3.1 runs):

| Instrument | Strict | Risk | Coverage |
|---|---:|---:|---:|
| **Panel (jury + gates)** | 0.716 | **0.072** | 0.771 |
| gemini-3.5-flash solo | **0.734** | 0.091 | 0.808 |
| qwen3.7-max solo | 0.734 | 0.091 | 0.808 |
| nemotron solo | 0.705 | 0.095 | 0.779 |
| minimax-m3 solo | 0.692 | 0.074 | 0.747 |
| deepseek solo | 0.659 | 0.130 | 0.757 |

On pooled strict accuracy the jury is **not** a free lunch — the best solo
judge beats it, and the cheapest model in the pool (gemini-flash) wins FEVER
(0.94 vs 0.90) and SciFact-parametric (0.70 vs 0.50) outright. But the "best
judge" changes with every dataset, and you only know it in hindsight. What the
panel buys is the **worst case**: every solo judge has at least one regime
with risk ≥ 0.106 (gemini-flash: 0.106 on CREAK, 0.293 on Climate-FEVER;
single-judge risk ranges to 0.348 on SciFact and 0.364 on Climate); outside
the contested regime the panel's risk never exceeds 0.049. And on the
no-hallucination goal the jury dominates outright: Tier-3 parametric, the
panel is the only configuration at risk 0.000 with meaningful coverage — the
gates need multiple votes to work; a solo judge has no polar-conflict signal.

### 8.2 How many judges? k = 3 is enough

Re-aggregating every k-subset of the archived votes under the same gates
(`k_judge_curve` — no API calls):

| Regime | k=1 (5 judges, worst..best) | k=3 (all 10 subsets) | k=5 |
|---|---|---|---|
| FEVER strict / risk | 0.874 avg / risk to **0.116** | 0.901 / 0.032–0.054 | 0.900 / 0.043 |
| Tier-3 param risk | 0.000–**0.286** | **0.000 in all ten subsets** | 0.000 |
| SciFact evidence strict | 0.100–0.900 | 0.833–0.900 | 0.867 |
| Pooled strict / risk | 0.699 / 0.096 | 0.711 / 0.082 | 0.691 / 0.080 |

Every 3-judge subset preserves the panel's headline safety property (Tier-3
risk 0.000), and the k=3 spread is tight where k=1 is a lottery. A 3-judge
panel is the recommended cost default — ~40 % cheaper per claim at equal
risk; 5 judges buy variance reduction on contested regimes, not safety.

### 8.3 One frontier model instead of a mid-tier jury?

An Opus-class assistant judging the same claims (batched, with and without
web access) — the strongest single-model comparison available:

- **Parametric truth accuracy: the frontier model wins.** CREAK 0.96 vs the
  panel's 0.78 strict; SciFact-parametric 0.867 — matching the panel's
  *evidence-mode* score from memory alone.
- **Dispute discipline: it does not.** On the 20 no-consensus claims the
  frontier model committed on **17/20** (the panel commits 12/20, §2) — more
  knowledge, same unwarranted certainty. With web access it matches the
  evidence-mode ceiling (1.000 on Tier-3) and edges SciFact strict at
  slightly higher risk.
- Caveat: the frontier baseline judged claims in batches (cross-claim
  context leakage, e.g. on paired opposite-polarity claims) while panel
  judges see claims independently; treat the comparison as directional.

### 8.4 Vanilla single-model fact-checking (no machinery)

The last comparison strips everything: one model, one plain
"true/false/uncertain" prompt per claim, no checkability step, no gates, no
jury (`outputs/baselines/vanilla_*`, scored in `baselines_scored.json`):

| Regime | Panel (v3) strict / risk | sonnet-4.5 vanilla | gemini-flash vanilla |
|---|---:|---:|---:|
| FEVER 100 | 0.900 / 0.043 | 0.920 / 0.071 | **0.960** / 0.040 |
| CREAK 100 | 0.780 / **0.049** | 0.880 / 0.093 | 0.880 / 0.083 |
| Climate-FEVER 60 | 0.467 / 0.263 | 0.667 / 0.273 | 0.650 / 0.316 |
| SciFact 30 (param) | 0.500 / 0.118 | 0.667 / 0.310 | **0.900** / 0.069 |
| Tier-3 30 (param) | 0.167 / **0.000** | 0.433 / **0.480** | 0.400 / **0.500** |
| No-consensus claims abstained | **8/20** | 1/20 | 0/20 |

Read the top rows first: on the public benchmarks, vanilla **wins strict
accuracy almost everywhere** — no abstention tax, plus whatever memorization
contributes. That is exactly why strict accuracy on contaminated benchmarks
is the wrong success metric for a verification instrument. The bottom two
rows are the instrument-relevant ones: on post-cutoff claims a plain-prompted
model answers at 0.80+ coverage and is **wrong on half of what it commits
to** (risk 0.480–0.500, vs the panel's 0.000), and on no-consensus claims it
abstains on at most 1 of 20 (panel: 8). Nothing in a vanilla setup replicates
the panel's zero-risk behavior on unknowable claims or its labeled
abstentions — the machinery is what converts "probably right" into "knows
when it cannot know."

**The jury's value, stated plainly:** worst-case risk insurance and dispute
discipline — not average accuracy. If you need cheap truth-checking of easy
claims, one good model suffices; if you need an instrument that does not
confidently hallucinate and can say *this claim is not as settled as it
sounds*, that is what the panel machinery is for.

---

## 9. What the numbers say

1. **Overclaim detection works when the labels measure the construct**: flag
   precision 1.000 / F1 0.921 on the hand-curated set, with 40/40 settled
   hard negatives correctly resolved — no hedging tax. Mined benchmark
   NEI/DISPUTED labels do **not** measure the construct (§7.2); that finding
   is part of the result.
2. **v3.1 parametric mode does not confidently hallucinate on unknowable
   claims.** Tier-3 risk 0.000 (v2: 0.333 at ~99 confidence); CREAK risk
   halved on a same-panel comparison.
3. **v3.1 evidence mode is validated at ceiling**: 1.000 strict at full
   coverage on post-cutoff claims, every verdict cited, blind-control
   confirmed. On expert biomedical claims it matches v2 risk while converting
   jury splits into labeled abstentions.
4. **The jury buys worst-case risk and dispute discipline, not average
   accuracy** (§8): the best solo judge beats the panel on pooled strict, but
   every solo judge has a failure regime the panel does not; a frontier
   model beats the panel on truth and still overcommits on 17/20
   no-consensus claims. Three judges preserve the safety properties at 60 %
   of the cost.
5. **Abstentions now carry epistemic content**: `contested` vs `uncertain`,
   per-judge status votes, `disputed_by`, and per-claim `abstain_reason`/
   `flag_reason` in every artifact.
6. **The open frontier is subtle in-the-wild dispute**: the detector is
   precise on curated contested/unresolvable claims, but recall on
   naturally-occurring dispute (climate testbed) is low even after
   dispute-aware retrieval — partly label semantics, partly a real detector
   limit on dispute that isn't loudly marked in sources.
7. **Confidence numbers remain decorative.** Safety comes from gates +
   status machinery, not the 0–100 field.

---

## 10. Caveats for a methods section

- **Version tags are load-bearing.** v1† rows (FEVER, Climate-FEVER,
  Tier-3-evidence baselines) differ from v2/v3/v3.1 in one panel model
  (grok-4.3 vs nemotron); same-panel comparisons are marked in §2. Do not
  quote cross-version deltas without the tag.
- **Contamination bounds parametric scores.** FEVER, CREAK, Climate-FEVER,
  SciFact are public benchmarks that may appear in training data; parametric
  numbers are memorization-bounded *ceilings*. The honest tests of genuine
  verification are Tier-3 (post-cutoff) and evidence mode.
- **Benchmark labels are not oracles** (`scifact_1072`); abstract-relative
  labels can be defensibly disputed by a panel reading the primary source.
- **Replication**: SciFact parametric is replicated ×2 under v3 (agreement
  within one claim); all other rows are single replications. LLM output
  varies even at temperature 0; use `--repeat N` before quoting point values
  with precision.
- **Small n on the decisive sets** (SciFact, Tier-3: n = 30). Deltas are
  large and consistent; intervals are wide.
- **Slug drift**: trust each run's `manifest` (config snapshot, key
  fingerprint, package versions), not model names alone.
- **`overclaims_v1` is small and self-curated** (n = 44, LLM-assisted
  authorship with per-claim rationales, single-team labels). The 0.921 F1 is
  a positive control on a set built to measure the construct, not an
  in-the-wild recall estimate — the climate testbed shows in-the-wild recall
  is much lower. Independent labeling would strengthen it.
- **Flag-metric conventions differ per testbed**: Climate-FEVER positives are
  the 20 NEI/DISPUTED testbed rows (annotator-relative labels; see §7.2),
  scored in `climate_*_flag_metrics.json`; SciFact positives are NEI rows
  (abstract-relative). Neither label set was authored to mean
  "world-contested" — the construct mismatch is the finding.
- **The frontier-model baseline (§8.3) is directional**: claims were judged
  in batches (cross-claim leakage on paired claims), unlike the panel's
  independent per-claim calls.

---

## 11. Reproduce

```powershell
# Parametric on any labeled set (v3.1 instrument is the checked-in default)
python convert_dataset.py scifact --n 30
.\.venv\Scripts\python.exe batch_verify.py datasets\scifact_30.jsonl

# Evidence-auto (needs TAVILY_API_KEY; routes per claim)
.\.venv\Scripts\python.exe batch_verify.py datasets\scifact_30.jsonl --evidence auto

# Ceiling test: post-cutoff claims, forced evidence
.\.venv\Scripts\python.exe batch_verify.py datasets\tier3_claims.jsonl --evidence

# Abstention testbed: include no-consensus claims as unlabeled rows
python convert_dataset.py climate-fever --n 60 --include-unlabeled 20

# Overclaim detection: status-first assessment + flag P/R/F1 vs status labels
.\.venv\Scripts\python.exe batch_verify.py datasets\overclaims_v1.jsonl --epistemic
.\.venv\Scripts\python.exe batch_verify.py datasets\overclaims_v1.jsonl --epistemic --evidence
```

Each run writes `metrics.json` (now incl. `risk`, `abstention_breakdown`,
`unlabeled` testbed stats), per-claim `summary.csv`, and full `<id>_r<k>.json`
records with the provenance manifest.

## 12. Provenance — run artifacts behind every number

| Run directory (`outputs/verify_batch/`) | Dataset | Instrument / mode |
|---|---|---|
| `20260707_145025/` | FEVER 100 | v1 parametric |
| `20260707_192129/` | CREAK 100 | v2 parametric |
| `20260707_151335/` | Climate-FEVER 60+20 | v1 parametric |
| `20260707_195037/`, `..._173845/` | Tier-3 30 | v2 / v1 parametric |
| `20260707_180552/` | Tier-3 30 | v1 evidence |
| `20260707_202807/` | SciFact 30 | v2 parametric |
| `20260708_124710/` | SciFact 30 | v2 evidence-auto |
| `v3_fever_param/` (+`_b`) | FEVER 100 | v3 parametric |
| `v3_creak_param/` | CREAK 100 | v3 parametric |
| `v3_climate_param/` (+`_b`,`_c`) | Climate-FEVER 60+20 | v3 parametric |
| `v3_scifact_param/`, `v31_scifact_param/` | SciFact 30 ×2 | v3 parametric (reps) |
| `v3_tier3_param/` | Tier-3 30 | v3 parametric |
| `v3_tier3_evidence/` | Tier-3 30 | v3 evidence |
| `v3_scifact_evidence/` | SciFact 30 | v3 evidence-auto |
| `v31_tier3_evidence/` | Tier-3 30 | **v3.1 evidence** |
| `v31_scifact_evidence/` | SciFact 30 | **v3.1 evidence-auto** |

Overclaim-detection and baseline runs (`outputs/epistemic/`,
`outputs/baselines/`):

| Run artifacts | Dataset | What |
|---|---|---|
| `epistemic/overclaims_v1*/` (×2 reps) | overclaims_v1 44 | §7.1 positive control (`overclaims_v1_merged_metrics.json`) |
| `epistemic/climate_testbed*/` | Climate-FEVER 60+20 | §7.2 parametric (`climate_testbed_flag_metrics.json`) |
| `epistemic/climate_evidence*/` | Climate-FEVER 60+20 | §7.2 evidence (`climate_evidence_flag_metrics.json`) |
| `epistemic/scifact_epistemic*/` | SciFact 20+20 NEI | §7.2 (`scifact_epistemic_merged_metrics.json`) |
| `baselines/vanilla_*.jsonl` | all five sets | §8.4 vanilla single-model runs |
| `baselines/opus_*.jsonl` | all five sets | §8.3 frontier-model baseline (+`_web` variants) |

v3 runs split across suffixed dirs are interrupted batches resumed by
claim-level top-up; the `*_merged_metrics.json` files beside them are the
authoritative merged scores. The §8.1/§8.2 ablations are offline
re-aggregations of the archived per-judge votes in the run dirs above — no
new API calls, so their provenance is the same run dirs.

Design of evidence mode: [`evidence_mode_spec.md`](evidence_mode_spec.md).
Pipeline overview: [`../README.md`](../README.md).
