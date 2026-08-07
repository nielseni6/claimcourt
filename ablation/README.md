# Ablation & baseline scripts

The scripts behind the baseline and ablation results in
`docs/validation_results.md` §4 and §2.2 (and the site's Ablations section).
Four are **offline**: they re-score archived run artifacts under `outputs/`
(`verify_batch/`, `epistemic/`, `baselines/`) and cost nothing. Only
`vanilla_baseline.py` calls the OpenRouter API.

Run everything from the repo root.

| Script | What | API cost |
|---|---|---|
| `solo_ablation.py` | each judge's archived solo verdicts scored as its own instrument vs the panel (§4.2) | none |
| `k_judge_curve.py` | every k-subset of the judge roster re-aggregated under the v3 gates (§4.3) | none |
| `flag_metrics.py` | overclaim-flag P/R/F1 for the Climate-FEVER epistemic runs, testbed convention (§2.2) | none |
| `vanilla_baseline.py` | plain single-model "true/false/uncertain" baseline, no machinery (§4.1); resumable, JSON-retry ladder | ~340 claims × 1 call per model |
| `score_baselines.py` | scores `outputs/baselines/*.jsonl` against dataset labels; writes `outputs/baselines/baselines_scored.json` | none |

`score_baselines.py` reads the sampled label files in `datasets/` (fever_100,
creak_100, climate-fever_60, scifact_30). Only the hand-curated sets ship
with the repo; regenerate the rest with `convert_dataset.py` at the default
seed, as shown in the §7 reproduce block.

The frontier-model (`opus_*.jsonl`) baselines were produced interactively by
an Opus-class assistant judging the claim files in
`outputs/baselines/claims_*.jsonl` in batches (see the batching caveat in
§4.4) and are scored by `score_baselines.py` like any other baseline file.
