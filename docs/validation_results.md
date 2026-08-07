# ClaimCourt — instrument validation

How well does a multi-model jury judge whether a claim deserves its
conclusive framing? Just as important, does it know when it cannot? This
document reports the validation of the instrument against ground-truth
labels, with the raw metrics, per-claim evidence, and the caveats a methods
section would have to disclose.

The instrument is built for AI-assisted academic research. An AI assistant
can present claims with a confidence that takes substantial human effort to
check, and a dubious claim that survives unexamined can undermine the
validity of the finished work. The panel's job is to identify those claims
early: any claim whose conclusive framing is not warranted is flagged and
reported to the researcher, who verifies it with their own judgment. It is a
screening instrument that directs human verification rather than replacing
it.

The panel is treated as a **measuring instrument**, not a chatbot: before its
verdicts can be trusted in a study, its error rate against ground-truth
labels has to be characterized. That is what `batch_verify.py` does, and this
document is the record.

> **Two modes.** *Parametric* mode judges a claim from the models' internal
> knowledge alone. *Evidence* mode grounds every verdict in a shared,
> archived web-retrieval dossier. The two have different failure modes, so
> their results are presented side by side, and every artifact stamps
> `verification_mode` per claim. The overclaim assessment (`--epistemic`,
> §2) exists in both modes.

---

## 1. The instrument

Five judges drawn from five different model families (qwen3.7-max,
nemotron-3-ultra, gemini-3.5-flash, minimax-m3, and deepseek-v4-pro) assess
each claim independently, and their verdicts are aggregated by plurality vote
under two commit gates. The reviewer is always from a different model family
than the author, candidates are anonymized before review, and each decision
records the level of inter-judge agreement.

**Overclaim assessment** (`batch_verify.py --epistemic`, `pcj/epistemic.py`).
Each judge classifies the epistemic status of a claim that is written as
settled fact. A claim is `settled` if a consensus or verifiable answer exists
in either direction; thoroughly debunked myths are settled. A claim is
`contested` if credible sources genuinely disagree today, and `unresolvable`
if it cannot be concluded, whether because it is an open research question,
an unfalsifiable framing, or the facts are unavailable. A claim is **flagged
as an overclaim when its aggregated status is not settled**. Before the panel
votes, a rotating critic-pool model writes a dispute map, which is a neutral
survey of the support and dispute that actually exist and of where popular
belief diverges from the evidence. Each judge must confront this map before
classifying, which serves as a counter to unanimous shared bias. Status
aggregates as `contested` on two or more contested votes or on a
true-versus-false polar conflict in the truth verdicts (judges who split on
truth are demonstrating dispute, whatever they said in status);
`unresolvable` on a non-settled majority; otherwise `settled`, with the truth
verdict aggregated under the commit gates below. An offline sweep of stored
panels confirmed this aggregation rule is near-optimal; gating on the probe's
credibility score did not generalize.

**Truth verification.** Verdicts are `true / false / contested / uncertain`.
A committed verdict must not face two or more opposing polar votes (the
polar-conflict veto) and must hold at least 60% of the polar votes (the
commit threshold). Judges classify the checkability of each claim before
voting, and judging from memory alone is deliberately cautious. `contested`
means credible sources disagree; `uncertain` means the panel cannot verify.
Both count as abstention for scoring and are reported separately, with the
abstain reason recorded per claim.

**Evidence mode.** A retriever builds one shared, archived web dossier per
claim. Four judges vote on the dossier and one evidence-blind control judge
votes without it; judges must cite dossier items, and a committed verdict
without a citation is downgraded to an abstention. The method is asymmetric
by design, being cautious when reasoning from memory and decisive
when reliable cited evidence settles the claim. Caution belongs at the point
of ignorance, not at the point of evidence; groundedness is enforced
structurally (citations and gates) rather than by prompt-level hedging. For
overclaim assessment, retrieval adds a controversy-seeking query so that
disagreement, and not only confirmation, is surfaced.

### Metrics glossary

- **Strict accuracy** — the fraction of all labeled claims judged correctly,
  with abstentions counted as wrong.
- **Selective accuracy** — accuracy among the claims the panel committed on.
- **Risk** — 1 − selective accuracy: the error rate when the panel speaks.
  For a hallucination-averse instrument, this is the number to minimize.
- **Coverage** — the fraction of claims committed on rather than abstained.
- **Flag precision / recall / F1** — the overclaim flag scored against status
  labels, where positives are the contested and unresolvable claims.
  Precision is the fraction of flagged claims that really are contested or
  unresolvable: high precision means few false alarms, so a flag can be
  trusted when it fires. Recall is the fraction of the genuinely contested
  or unresolvable claims that get flagged: high recall means few overclaims
  slip through unflagged. F1 is the harmonic mean of precision and recall,
  and is high only when both are.
- **Evidence shift** — the fraction of evidence-blind control votes that
  disagree with the dossier panel: how much the evidence moved the verdict.

---

## 2. Overclaim detection

The positive control is `overclaims_v1`, a hand-curated set of 44 claims,
each written in conclusive language: 14 genuinely contested claims (live
scientific debates), 10 unresolvable claims (open or unfalsifiable
questions), and 20 **settled hard negatives**, that is, claims that sound
provocative but are factually resolved, where flagging would amount to
hedging. We ran two replications, for a total of 88 assessments
(`overclaims_v1_merged_metrics.json`):

| Metric | Value |
|---|---:|
| Flag precision | **1.000** |
| Flag recall | 0.854 |
| Flag F1 | **0.921** |
| Settled subset: truth accuracy | **40/40** at 1.00 coverage |

The full status confusion, pooled over both replications. Each row is a
ground-truth status label, each column is the status the panel assigned, and
each cell counts assessments (88 in total; row totals in parentheses). The
diagonal is agreement. Anything off the diagonal in the settled row is a
false alarm, and anything in the settled column below the first row is a
missed overclaim:

| | → settled | → contested | → unresolvable |
|---|---:|---:|---:|
| **settled** (40) | 40 | 0 | 0 |
| **contested** (28) | 7 | 21 | 0 |
| **unresolvable** (20) | 0 | 12 | 8 |

The flag produced no false positives: none of the settled hard negatives was
flagged, and all 40 of their truth verdicts were correct at full coverage.
This indicates that the instrument does not achieve its dispute sensitivity
by hedging on resolved questions. The recall misses concentrate in four
nutrition and psychology replication debates that the judges declare settled
(7 of the 48 positive assessments), and no unresolvable claim was ever
classified as settled. The panel does confuse contested and unresolvable
with each other (the 12 in the bottom row), but that distinction does not
affect the flag, which fires on either status.

### 2.2 Mined NEI labels do not measure overclaiming

Validating the same detector on labels mined from existing benchmarks
produced much weaker scores. However, per-claim audits show that the labels,
rather than the detector, are what fails to measure the construct:

| Testbed | Flag P | Flag R | Flag F1 |
|---|---:|---:|---:|
| overclaims_v1 (hand-curated) | 1.000 | 0.854 | **0.921** |
| Climate-FEVER NEI/DISPUTED, parametric | 0.267 | 0.200 | 0.229 |
| Climate-FEVER NEI/DISPUTED, evidence | 0.235 | 0.200 | 0.216 |
| SciFact NEI (20 settled + 20 NEI) | 0.467 | 0.350 | 0.400 |

On **Climate-FEVER** (the 20 NEI/DISPUTED rows as positives; the best rule in
an offline sweep reaches only F1 ≈ 0.29), the audit found that 14 of the 20
positives are debunked climate-skeptic talking points that the evidence panel
settles as false, in most cases unanimously. The NEI label records what the
annotators could not resolve from their sources, not what is contested in the
world. Dispute-aware retrieval therefore does not improve the F1 score, since
the claims in question really are settled, although it does improve truth
measurement on the 60 labeled rows (accuracy-when-decided rises from 0.673 to
0.723, strict from 0.550 to 0.567) without mass-flagging (13/60 flagged
versus 11/60 parametric), and surfaces ten unanimous contra-label verdicts
that we consider label-noise candidates. What evidence mode did flag is
defensible: an Australia-emissions counterfactual, disaster-loss
normalization, and the CO₂ residence-time definition.

On **SciFact**, the NEI label is relative to the paired abstract: it means
the abstract does not settle the claim, not that science does not. Thirteen
of the 20 NEI claims that the panel called settled are narrow textbook facts
(11 of them unanimously on both status and truth). Of the 8 false positives
on settled rows, 7 are defensible disputes rather than detector errors, and
5 of those are clinical comparative-effectiveness questions that are live
debates in the wider literature. In those cases the flags disagree with the
labels in the direction of being correct. The correctly flagged positives
include both halves of the opposite-polarity pair `scifact_1074`/`1075`.

**Finding (three testbeds).** NEI/DISPUTED labels mined from existing
benchmarks do not measure the overclaim construct; only labels authored
against the construct do. We report the benchmark runs as a
measurement-validity result rather than as detector failure, and we caution
against validating dispute detectors on NEI labels.

---

## 3. Claim verification

We scored the instrument against ground-truth labels across five regimes of
increasing difficulty. Four of the five datasets are sampled from public
benchmarks — FEVER (general knowledge derived from Wikipedia), CREAK
(commonsense reasoning about entities), Climate-FEVER (real-world climate
claims, many of them contested framings), and SciFact (expert-written
biomedical claims with abstract-relative labels); see §6 for the
contamination caveat.

The fifth, the **post-cutoff set** (Tier-3), is hand-written: 30 claims
about verifiable public events from 2026 that occurred after the training
cutoff of every model in the panel, constructed as balanced true/false
claims, most of them opposite-polarity pairs about the same event (for
example, which team won a championship series, and which player was named
its most valuable player). These claims can be
verified from retrieved web evidence but cannot be known from model memory,
so the set tests whether parametric mode abstains when it has no way of
knowing (this section) and serves as the ceiling test for the retrieval loop
(§3.2). Being hand-written and post-cutoff, it is the one regime that
benchmark contamination cannot inflate.

### 3.1 Parametric results

One replication per claim; abstentions are split into uncertain (u) and
contested (c):

| Dataset (n) | Regime | Strict | Risk | Coverage | Abstentions (u/c) |
|---|---|---:|---:|---:|---|
| FEVER (100) | General knowledge | 0.900 | 0.043 | 0.94 | 5 / 1 |
| CREAK (100) | Commonsense | 0.780 | 0.049 | 0.82 | 13 / 5 |
| Climate-FEVER (60) | Contested framings | 0.467 | 0.263 | 0.63 | 5 / 17 |
| SciFact (30) | Expert biomedical | 0.500 | 0.118 | 0.57 | 5 / 8 |
| Post-cutoff (30) | Unknowable from memory | 0.167 | **0.000** | 0.17 | 25 / — |

Reading the table:

- **Risk stays low as difficulty rises.** As claims get harder, uncertainty
  becomes abstention rather than error; on the post-cutoff set the panel
  commits five times and is correct all five (risk 0.000).
- **Abstentions carry information.** On Climate-FEVER, 17 of the 22
  abstentions are labeled `contested`, which matches what the dataset is.
- **SciFact shows the cost of parametric caution.** Coverage collapses to
  0.57 on expert biomedical claims. The remedy is routing rather than
  prompting: `--evidence auto` recovers these claims (§3.2).
- SciFact parametric was replicated twice (strict 0.500 / 0.533, risk
  0.118 / 0.111 — agreement within one claim); the table shows the first
  replication.

### 3.2 Evidence mode

The same instrument becomes decisive when it holds a retrieved dossier. The
ceiling test validates the retrieval loop itself: the 30 post-cutoff claims,
which the parametric panel answers at a strict accuracy of 0.167, are rerun
with retrieval forced on. On SciFact, `--evidence auto` lets a router decide
per claim; it sent 27 of 30 claims to evidence and kept 3 parametric.

| Metric | Post-cutoff ceiling (30) | SciFact auto (30) |
|---|---:|---:|
| Strict accuracy | **1.000** | 0.867 |
| Selective accuracy | **1.000** | 0.963 |
| Risk | **0.000** | 0.037 |
| Coverage | **1.00** | 0.90 |
| Citation coverage | 1.00 | 1.00 |
| Retrieval fallbacks | 0 | 0 |
| Mean evidence shift | 0.70 | 0.44 |

The ceiling test is perfect: every post-cutoff claim was committed and
correct at full coverage, and every verdict cited items from its dossier. The
mean evidence shift of 0.70 confirms that the dossier, and not parametric
priors, drove the verdicts — the evidence-blind control judge disagreed with
the grounded panel on most claims, which is the expected behavior on facts
that postdate training.

On SciFact, the four claims that were not scored correct characterize the
instrument:

- **`scifact_1072`** (label true): the panel reads the fetched primary source
  (Rhee et al., JAMA 2017) as showing declining raw sepsis mortality and
  votes false; the SciFact label keys on a composite endpoint that was flat.
  This is a ground-truth ambiguity surfaced by grounding, not a retrieval
  error.
- **`scifact_1184`** (label false): an unverifiable quantitative claim; the
  panel abstains unanimously, which is the desired behavior even though it
  scores strict-wrong.
- **`scifact_1069`** and **`scifact_1097`**: 2–2 jury splits that the
  polar-conflict veto converts into labeled abstentions rather than
  plurality commits.

### 3.3 The no-consensus testbed

Climate-FEVER also ships 20 claims labeled NOT_ENOUGH_INFO or DISPUTED, for
which no consensus answer exists and committing is the failure. These run
unlabeled alongside the 60 labeled claims. The panel abstains on **8 of the
20**, most of them labeled `contested`. For comparison, a plain-prompted
single model abstains on at most 1 of 20 (§4.1), and a frontier model on 3
of 20 (§4.4). This problem is far from solved: on many contested claims the
judges are unanimously wrong together, so no vote-splitting rule can fire.
Detecting naturally-occurring dispute that is not loudly marked in sources
remains the open problem, and it is what motivated the purpose-built
overclaim assessment of §2 (the checkability side-signal of the truth
instrument measured only 0.50 recall / 0.17 precision as a contested-claim
detector).

---

## 4. Baseline comparisons and ablations

A natural question is why five models should be convened at all. Offline
re-aggregations of the archived per-judge votes (`ablation/` — no API calls),
together with two paid baselines, give a precise answer, and the answer is
not that the jury is more accurate.

### 4.1 A single model with no machinery

The simplest comparison strips away all of the machinery: one model, one
plain true/false/uncertain prompt, no status classification, no gates, and no
jury (`outputs/baselines/vanilla_*`, scored in `baselines_scored.json`):

| Regime | Jury + gates | sonnet-4.5 plain | gemini-flash plain |
|---|---:|---:|---:|
| FEVER 100 | 0.900 / 0.043 | 0.920 / 0.071 | **0.960** / 0.040 |
| CREAK 100 | 0.780 / **0.049** | 0.880 / 0.093 | 0.880 / 0.083 |
| Climate-FEVER 60 | 0.467 / 0.263 | 0.667 / 0.273 | 0.650 / 0.316 |
| SciFact 30 | 0.500 / 0.118 | 0.667 / 0.310 | **0.900** / 0.069 |
| Post-cutoff 30 | 0.167 / **0.000** | 0.433 / **0.480** | 0.400 / **0.500** |
| No-consensus claims abstained | **8/20** | 1/20 | 0/20 |

Each cell reports strict accuracy / risk. The plain-prompted baselines
achieve higher strict accuracy on the public benchmarks, since they pay no
abstention penalty and benefit from any memorization of the benchmark
contents. This is precisely why strict accuracy on contaminated benchmarks is
the wrong success metric for a verification instrument; the last two rows are
the operative comparison. On post-cutoff claims a plain-prompted model
answers at a coverage of 0.80 or higher and is wrong on approximately half of
the claims it commits to, and on no-consensus claims it abstains on at most
one in twenty. Nothing in a plain setup reproduces the panel's zero-risk
behavior on unknowable claims or its labeled abstentions.

### 4.2 Solo judges

Each judge's archived solo verdicts scored as its own instrument, pooled over
380 labeled claims:

| Instrument | Strict | Risk | Coverage |
|---|---:|---:|---:|
| **Jury + gates** | 0.716 | **0.072** | 0.771 |
| gemini-3.5-flash solo | **0.734** | 0.091 | 0.808 |
| qwen3.7-max solo | 0.734 | 0.091 | 0.808 |
| nemotron solo | 0.705 | 0.095 | 0.779 |
| minimax-m3 solo | 0.692 | 0.074 | 0.747 |
| deepseek solo | 0.659 | 0.130 | 0.757 |

On pooled strict accuracy the jury does not outperform its own members: the
cheapest model in the pool scores higher on FEVER (0.94 vs. 0.90) and on
SciFact (0.70 vs. 0.50). However, the best solo judge changes with every
dataset and is only identifiable in hindsight. What the jury provides is
protection in the worst case. Every solo judge has at least one regime with a
risk of 0.106 or higher, and single-judge risk ranges up to 0.348 on SciFact
and 0.364 on Climate-FEVER, whereas outside the contested and
expert-biomedical regimes the jury's risk never exceeds 0.049 (SciFact
parametric is 0.118, recovered to 0.037 by evidence routing, §3.2). On
post-cutoff claims the jury is the only
configuration that reaches a risk of 0.000 at meaningful coverage. The
commit gates require multiple votes to function; a solo judge has no
polar-conflict signal.

### 4.3 How many judges are needed?

Re-aggregating every k-subset of the archived votes under the same gates
(`ablation/k_judge_curve.py`):

| Regime | k=1 (5 solo judges) | k=3 (all 10 subsets) | k=5 |
|---|---|---|---|
| FEVER strict / risk | 0.874 avg / risk up to 0.116 | 0.901 / 0.032–0.054 | 0.900 / 0.043 |
| Post-cutoff risk | 0.000–0.286 | **0.000 in all ten subsets** | 0.000 |
| SciFact evidence strict | 0.100–0.900 | 0.833–0.900 | 0.867 |
| Pooled strict / risk | 0.699 / 0.096 | 0.711 / 0.082 | 0.691 / 0.080 |

Every 3-judge subset preserves the zero-risk property on post-cutoff claims,
and the spread across the ten 3-judge subsets is narrow where the spread
across single judges is wide. We therefore recommend three judges as the
cost default, which is approximately 40% cheaper per claim at equal risk.
The two additional judges buy variance reduction on the contested regimes
rather than safety.

### 4.4 A frontier model in place of the jury

An Opus-class assistant judging the same claims provides the strongest
single-model comparison available (`outputs/baselines/opus_*`). On
parametric truth accuracy it wins, scoring 0.96 on CREAK against the jury's
0.78 strict, and 0.867 on SciFact from memory, which matches the jury's
evidence-mode score. On dispute discipline it does not: it committed on 17 of
the 20 no-consensus claims, compared with 12 of 20 for the jury. Greater
knowledge did not produce greater caution. With web access it matches the
evidence-mode ceiling (1.000 on the post-cutoff set) at slightly higher risk
on SciFact. This comparison is directional, since the frontier baseline
judged claims in batches while the jury judges each claim independently.

**Summary.** The jury does not buy average accuracy. It buys fewer wrong
commitments, and abstention instead of guessing when the judges split. If
the goal is cheap truth-checking of easy claims, one
good model is sufficient. If the goal is an instrument that does not
confidently hallucinate and can report that a claim is not as settled as it
sounds, the panel machinery is what provides it.

---

## 5. What the numbers say

1. **Overclaim detection works when the labels measure the construct**: flag
   precision 1.000 and F1 0.921 on the hand-curated set, with all 40 settled
   hard negatives correctly resolved. Mined benchmark NEI/DISPUTED labels do
   not measure the construct (§2.2); that finding is part of the result.
2. **Parametric mode does not confidently hallucinate on unknowable
   claims**: risk 0.000 on the post-cutoff set, against 0.48–0.50 for a
   plain-prompted single model.
3. **Evidence mode is validated at ceiling**: strict accuracy 1.000 at full
   coverage on post-cutoff claims, every verdict cited, confirmed by the
   evidence-blind control. On expert biomedical claims it converts jury
   splits into labeled abstentions rather than plurality commits.
4. **The jury does not buy average accuracy; it buys fewer wrong
   commitments and disciplined abstention on disputed claims** (§4): the
   best solo judge beats the panel on pooled strict accuracy, but every
   solo judge has a failure regime the panel does not, and a frontier model
   that beats the panel on truth still overcommits on 17 of 20 no-consensus
   claims. Three judges keep those properties at 60% of the cost.
5. **Abstentions carry epistemic content**: `contested` versus `uncertain`,
   per-judge status votes, `disputed_by`, and a recorded `abstain_reason` or
   `flag_reason` in every artifact.
6. **The open problem is subtle in-the-wild dispute**: the detector is
   precise on curated contested claims, but recall on naturally-occurring
   dispute is low even with dispute-aware retrieval — partly label
   semantics, partly a real detector limit.
7. **Self-reported confidence is not a safety mechanism.** Safety comes from
   the gates and the status machinery, not from the 0–100 confidence field.

---

## 6. Limitations

- **Benchmark contamination.** FEVER, CREAK, Climate-FEVER, and SciFact are
  public datasets that may appear in model training data, so the parametric
  numbers are memorization-bounded ceilings. The more informative tests are
  the post-cutoff set and evidence mode.
- **`overclaims_v1` is small and self-curated** (n = 44, LLM-assisted
  authorship with per-claim rationales, and single-team labels). It is a
  positive control on a set built to measure the construct, not an estimate
  of in-the-wild recall; the climate testbed shows that in-the-wild recall
  is much lower. Independent labeling would strengthen this result. The
  borderline label is `oc_st07` (water fluoridation, settled/true): caries
  reduction at recommended levels remains the consensus reading, but the
  2024 Cochrane update reports smaller effects in contemporary studies, so
  it is the settled row most open to argument.
- **Flag-metric conventions differ per testbed.** Climate-FEVER positives
  are the NEI/DISPUTED rows (`climate_*_flag_metrics.json`), and SciFact
  positives are the NEI rows, which are relative to the paired abstract.
  Neither label set was authored to mean "contested in the world," which is
  why those scores are reported as measurement validity rather than as
  detector performance.
- **`scifact_epistemic` status labels are assigned by construction.** Its
  20 settled rows are the truth-labeled rows carried over from the SciFact
  sample, so "carries a truth label" is what makes a row settled; no
  independent check was made that each is settled in the wider literature.
  That is exactly the assumption §2.2 tests, and the 8 flags on those rows
  are the evidence that it does not always hold.
- **Claims within a testbed are not fully independent.**
  `scifact_epistemic` contains 7 opposite-polarity pairs, so its 40 rows
  cover roughly 33 distinct propositions, and both halves of
  `scifact_1074`/`1075` count separately toward only 7 flag true positives.
  Precision and recall denominators on that set should be read with the
  pairing in mind.
- **Benchmark claim texts are reproduced verbatim**, including any typos in
  the source, so run artifacts can be diffed against the published datasets.
  `convert_dataset.py` applies no rewriting beyond whitespace stripping.
- **Benchmark labels are not oracles** (`scifact_1072`): abstract-relative
  labels can be defensibly disputed by a panel that reads the primary
  source, and the ten unanimous contra-label climate verdicts are
  label-noise candidates.
- **Small sample sizes on the decisive sets** (SciFact, post-cutoff, and
  overclaims: n = 30–44). The deltas are large and consistent, but the
  confidence intervals are wide. LLM output is non-deterministic even at
  temperature 0; SciFact parametric was replicated twice (agreement within
  one claim), and the other rows are single replications. Use `--repeat N`
  before quoting point values with precision.
- **The frontier-model baseline is directional**, since it judged claims in
  batches, which permits cross-claim leakage on paired claims.
- **Slug drift.** Model slugs resolve to provider deployments that change
  over time; trust each run's `manifest` (configuration snapshot, key
  fingerprint, package versions), not model names alone.

---

## 7. Reproduce

```powershell
# Overclaim detection: status-first assessment + flag P/R/F1 vs status labels
.\.venv\Scripts\python.exe batch_verify.py datasets\overclaims_v1.jsonl --epistemic
.\.venv\Scripts\python.exe batch_verify.py datasets\overclaims_v1.jsonl --epistemic --evidence

# Parametric on any labeled set
python convert_dataset.py fever --n 100
.\.venv\Scripts\python.exe batch_verify.py datasets\fever_100.jsonl

# Evidence-auto (needs TAVILY_API_KEY; routes per claim)
python convert_dataset.py scifact --n 30
.\.venv\Scripts\python.exe batch_verify.py datasets\scifact_30.jsonl --evidence auto

# Ceiling test: post-cutoff claims, forced evidence
.\.venv\Scripts\python.exe batch_verify.py datasets\tier3_claims.jsonl --evidence

# No-consensus testbed: include NEI/DISPUTED claims as unlabeled rows
python convert_dataset.py climate-fever --n 60 --include-unlabeled 20

# Ablations (offline and free: re-score archived panel votes)
python ablation\solo_ablation.py
python ablation\k_judge_curve.py
# score_baselines.py reads the sampled label files; regenerate creak too
python convert_dataset.py creak --n 100
python ablation\score_baselines.py
```

Each run writes `metrics.json` (including `risk`, `abstention_breakdown`,
flag metrics for `--epistemic`, and unlabeled-testbed stats), a per-claim
`summary.csv`, and full `<id>_r<k>.json` records with the run manifest.

## 8. The run artifacts behind every number

Truth-verification runs (`outputs/verify_batch/`):

| Run directory | Dataset | Mode |
|---|---|---|
| `v3_fever_param/` (+`_b`) | FEVER 100 | parametric |
| `v3_creak_param/` | CREAK 100 | parametric |
| `v3_climate_param/` (+`_b`,`_c`) | Climate-FEVER 60+20 | parametric |
| `v3_scifact_param/`, `v31_scifact_param/` | SciFact 30 ×2 | parametric (replications) |
| `v3_tier3_param/` | Post-cutoff 30 | parametric |
| `v31_tier3_evidence/` | Post-cutoff 30 | evidence (ceiling) |
| `v31_scifact_evidence/` | SciFact 30 | evidence-auto |

Overclaim-detection and baseline runs (`outputs/epistemic/`,
`outputs/baselines/`):

| Run artifacts | Dataset | What |
|---|---|---|
| `epistemic/overclaims_v1*/` (×2 reps) | overclaims_v1 44 | §2 positive control (`overclaims_v1_merged_metrics.json`) |
| `epistemic/climate_testbed*/` | Climate-FEVER 60+20 | §2.2 parametric (`climate_testbed_flag_metrics.json`) |
| `epistemic/climate_evidence*/` | Climate-FEVER 60+20 | §2.2 evidence (`climate_evidence_flag_metrics.json`) |
| `epistemic/scifact_epistemic*/` | SciFact 20+20 NEI | §2.2 (`scifact_epistemic_merged_metrics.json`) |
| `baselines/vanilla_*.jsonl` | all five sets | §4.1 plain single-model runs (`baselines_scored.json`) |
| `baselines/opus_*.jsonl` | all five sets | §4.4 frontier-model baseline (+`_web` variants) |

Run-directory names carry internal development prefixes (`v3_`, `v31_`); the
parametric judging procedure is identical across the two prefixes, and all
reported numbers come from the checked-in default configuration. Runs split across suffixed directories are
interrupted batches resumed by claim-level top-up; the
`*_merged_metrics.json` files beside them are the authoritative merged
scores. The §4.2/§4.3 ablations are offline re-aggregations of the archived
per-judge votes in the run directories above, so they trace back to the
same run directories.

Design of evidence mode: [`evidence_mode_spec.md`](evidence_mode_spec.md).
Pipeline overview: [`../README.md`](../README.md).
