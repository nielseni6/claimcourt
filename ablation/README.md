# Ablation & baseline scripts

The scripts behind `docs/validation_results.md` §8 (and the site's Ablations
section). The first three are **offline** — they re-score archived per-judge
votes from `outputs/verify_batch/` and cost nothing; the last two call the
OpenRouter API.

Run everything from the repo root.

| Script | What | API cost |
|---|---|---|
| `solo_ablation.py` | each judge's archived solo verdicts scored as its own instrument vs the panel (§8.1) | none |
| `k_judge_curve.py` | every k-subset of the judge roster re-aggregated under the v3 gates (§8.2) | none |
| `flag_metrics.py` | overclaim-flag P/R/F1 for the Climate-FEVER epistemic runs, testbed convention (§7.2) | none |
| `vanilla_baseline.py` | plain single-model "true/false/uncertain" baseline, no machinery (§8.4); resumable, JSON-retry ladder | ~340 claims × 1 call per model |
| `score_baselines.py` | scores `outputs/baselines/*.jsonl` against dataset labels; writes `outputs/baselines/baselines_scored.json` | none |

The frontier-model (`opus_*.jsonl`) baselines were produced interactively by
an Opus-class assistant judging the claim files in `outputs/baselines/claims_*.jsonl`
(batched — see the §8.3 leakage caveat) and are scored by `score_baselines.py`
like any other baseline file.
