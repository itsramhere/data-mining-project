# Mining Reward-Model Blind Spots with Subgroup Discovery

Data Mining course project. Reward models (RMs) score LLM answers. This project uses
**subgroup discovery** on RM *errors* to find human-readable slices where an RM fails
(e.g. `chosen is shorter than rejected AND chosen has few digits → accuracy −36 pts`).
It finds them without a predefined bias list and checks them statistically on held-out data.
The full roadmap is in [`docs/PLAN.md`](docs/PLAN.md).

## Data (public, downloaded automatically)
- [`allenai/reward-bench`](https://huggingface.co/datasets/allenai/reward-bench), split `filtered`: 2,985 prompt/chosen/rejected pairs in 23 subsets (ODC-BY).
- [`allenai/reward-bench-results`](https://huggingface.co/datasets/allenai/reward-bench-results): per-pair results for ~160 models (`eval-set-scores/`) and official per-subset accuracies (`eval-set/`).
- Join key: **`(id, subset)`**. `id` alone is not unique.

## Quick start
```bash
pip install -e ".[dev]" sentence-transformers   # CPU torch is enough
```
```bash
python -m rmslices.data      # download + join + verify against official accuracies
```
```bash
python -m rmslices.download  # all per-pair results files + inventory of usable models
```
```bash
python -m rmslices.mining    # mine slices for 4 RMs (subset-adjusted), validate on holdout
```
```bash
python -m rmslices.mining --shuffle-within-subset   # null control (should find nothing)
```
```bash
python -m rmslices.crossmodel   # all usable RMs -> systemic blind spots
```
```bash
python -m rmslices.prefsets download && python -m rmslices.prefsets replicate   # 2nd dataset
```
```bash
python -m rmslices.baselines real --all && python -m rmslices.baselines planted   # baselines
```
```bash
python -m rmslices.ablation   # one-factor-at-a-time ablation -> results/ablation/
```
```bash
pytest
```
Results are written to `results/slices_<model>.csv`.

## Status
### Phase 0: data join (done)
- All 150 published per-pair results files (debug checkpoints excluded) download and join to RewardBench (`python -m rmslices.download`, ~1 GB into `data/hf/`).
- **138 models are usable**: the recomputed per-subset accuracy equals the official RewardBench numbers exactly. 132 of them also have numeric scores. Older DPO files have no `id` column; they are aligned by storage order, and the prompts and accuracy check confirm the alignment.
- 12 generative judges (Gemini, Llama-3.1 Instruct, CompassJudger, Prometheus, etc.) do not reproduce their official numbers (or have none), so they are excluded. 105 models remain once the `_ref_free` variants are left out.

### Two method changes (every number below uses both)
1. **Calibrated holdout test.** The first version compared a slice's holdout errors with subset
   error rates estimated on the *discovery* half (a plug-in z-test), ignoring their sampling error.
   In a no-effect simulation it flagged 8-13% of fixed slices at the nominal 5%. It is replaced by
   `mining.StratTest`, a stratified (Cochran-Mantel-Haenszel style) hypergeometric test that
   conditions on each subset's holdout error count: 4-6% in the same simulation
   (`tests/test_generalisation.py`). Significant = BH q < 0.05, positive excess, >= 15 holdout pairs.
2. **Sharper quality (a = 0.5).** The search quality is (n/N)^a x mean excess. WRAcc (a = 1)
   cannot tell a slice from a superset that only adds average rows, so it reports broad supersets:
   it recovered 16% of planted slices against 66% for a = 0.5 (see the ablation below). a = 0.5 is
   now the default (`--a 1` restores WRAcc).

### Weeks 3-4: subset-adjusted mining + richer features (done)
- **Features:** 56 per pair. Regex/count features, readability (built-in Flesch), MiniLM embedding similarity (chosen-rejected, prompt-chosen, prompt-rejected) and 20 prompt-topic clusters labelled by TF-IDF.
- **Subset-adjusted quality (default):** the error is compared to what the pair's RewardBench subset predicts, so slices that only re-discover a subset (e.g. math-prm) score ~0.

Significant slices out of 20 per RM (`python -m rmslices.mining [--quality global] [--a 1]`):

| RM | Base acc. | global baseline, WRAcc | adjusted, WRAcc | **adjusted, a = 0.5 (default)** | top default slice |
|---|---|---|---|---|---|
| weqweasdas/RM-Gemma-2B | 0.671 | 20 | 20 | **20** | `d_digit_frac <= 0 AND d_words <= -7` (+13 pts) |
| OpenAssistant/deberta-v3-large-v2 | 0.595 | 19 | 1 | **16** | `len_ratio <= 0.857 AND r_flesch <= 47.867` (+9 pts) |
| Ray2333/GRM-Gemma-2B | 0.850 | 15 | 0 | **0** | none survive |
| Skywork-Reward-Llama-3.1-8B | 0.933 | 10 | 0 | **0** | no surface-feature blind spot |
| null: labels shuffled globally | | | | 0 / 3 / 0 / 0 | |
| null: labels shuffled within subsets | | | | 0 (all 4) | |

- DeBERTa shows why the quality matters. With WRAcc, its slices were broad and were mostly subset effects. With a = 0.5 it has 16 sharp slices, nearly all variants of "the chosen answer is shorter".
- One of the eight null runs (GRM, global shuffle) produced 3 overlapping significant slices. That is one family-wise false alarm in eight runs, in line with the ~5% rate the ablation measures over 105 RMs.

### Weeks 5-7: cross-model blind spots (done)
`python -m rmslices.crossmodel` mines all 105 models (~2 min on CPU). It pools the 785 significant slices, tests every slice on every model (BH over the whole 785 x 105 matrix), groups near-duplicate slices (cover Jaccard >= 0.5) into 348 families, and runs FP-Growth over the families each model fails.

- **The most systemic blind spot is unchanged:** the *preferred answer is shorter and uses shorter / simpler words than the rejected one* (`d_avg_word_len <= 0.184 AND d_words <= -7`). Counting only the family's representative slice, 63 of 105 RMs (60%) fail it, with +5.6 pts excess error beyond the subset baseline (269 holdout pairs).
- The next families are all variants: the chosen answer is much shorter and has few digits (62 RMs, +5.0 pts), the chosen is shorter and at most slightly more embedding-similar to the prompt (60, +3.2), the chosen uses no longer words and the rejected answer is long (59, +4.0), and the chosen is shorter on a short prompt (57, +4.0).
- The four most-failed representative slices are failed *together* by 46% of models: one shared "long, fancy, structured beats short and plain" bias, not four separate ones.
- Significant slices per model by base accuracy: 15.7 (< 0.7), 14.3 (0.7-0.8), 7.1 (0.8-0.9), 1.4 (> 0.9). 90 of 105 RMs have at least one.
- Outputs: `results/crossmodel/{per_model,matrix,slice_prevalence,families,frequent_slice_sets}.csv` (FP-Growth at support >= 0.5).
- Caveat: the family-level `models_failing` column counts a model if *any* member slice is significant, which is generous; quote the representative-slice numbers.

#### Baselines (`python -m rmslices.baselines`)
Every method proposes slices on the discovery half and is scored with the same holdout test.
- `beam`: our miner (subset-adjusted, a = 0.5). `beam_wracc`: the same with WRAcc (a = 1), the old default.
- `tree`: depth-2 regression tree on the residual (error minus subset rate); positive leaves become slices.
- `domino`: Domino-style diagonal GMM (20 components) on [PCA-32(MiniLM prompt + chosen-rejected embeddings), 10 x residual]; holdout pairs are assigned from the embedding part only.
- `fixed`: a hand-written list of 7 known RM biases (chosen shorter, rejected has more list items / bold, chosen refuses / hedges / apologises, rejected has more "!").

All 105 RMs (`results/baselines/real_summary.csv`, means per model):

| method | proposed | significant | precision | mean excess (pts) | holdout coverage | interpretable |
|---|---|---|---|---|---|---|
| **beam (a = 0.5)** | 20 | 11.6 | 0.58 | 12.7 | 0.35 | yes, 2 conditions |
| beam_wracc | 20 | 11.9 | 0.59 | 4.8 | 0.75 | yes, 2 conditions |
| tree | 2.1 | 1.1 | 0.56 | 14.1 | 0.23 | yes |
| domino | 6.7 | 0.9 | 0.14 | 20.5 | 0.04 | no (clusters) |
| fixed list | 7 | 1.5 | 0.22 | 6.6 | 0.27 | yes, 1 condition |

**Planted-slice benchmark** (`results/baselines/planted_summary.csv`): RM-Gemma-2B's per-subset
error rates, labels resampled, plus extra error delta on a random 2-condition slice (thresholds at a
random quantile) covering 3-10% of pairs; 50 trials per delta, the same tasks for every method.
"Recovered" = a significant slice with Jaccard >= 0.5 to the truth.

| delta | beam | beam_wracc | tree | domino | fixed |
|---|---|---|---|---|---|
| 0 (null): any slice significant | 2% | 4% | 4% | 2% | 6% |
| +10 pts: recovered | 0% | 0% | 2% | 0% | 4% |
| +20 pts: recovered | **66%** | 16% | 22% | 0% | 6% |

Findings: (1) the a = 0.5 beam is the only method that reliably recovers a planted +20-pt slice.
(2) Domino finds high-error clusters, but they do not reproduce on holdout and cannot be read as
rules. (3) With 1,490 holdout pairs, +10-pt slices of 3-10% support are below every method's
detection limit: RewardBench alone is too small, which is why the second dataset matters.

### Weeks 11-12: does it generalise to other preference data? (done)
`allenai/pref-test-sets` has 43,175 pairs from 9 sources (Anthropic HH helpful / harmless / HHH,
MT-Bench human and GPT-4 labels, PKU-SafeRLHF better / safer, SHP, TL;DR summarize). The
published per-pair results cover **79 of our 105 RMs**. Each file is keyed to the dataset by
(source, row position) and checked against the stored answer text, and every file reproduces its
official per-source accuracy exactly (`python -m rmslices.prefsets download`). One API judge
(GPT-4o, scored on a subsample) fails the text check and is left out.

The 230 RewardBench families that use only text features (118 need RewardBench-specific
embeddings / topics) are applied **unchanged, thresholds included**, and tested per (model, family)
with the same stratified test (strata = the 9 sources), BH over the whole matrix.

| | fails on pref-sets | does not |
|---|---|---|
| failed on RewardBench | **3,391** | 1,227 |
| did not fail on RewardBench | 4,714 | 8,838 |

- If a model fails a family on RewardBench, it fails it on pref-sets **73%** of the time, against 35% otherwise.
- The gap (0.39) is far outside two permutation nulls: shuffling the RewardBench labels within each model (keeps how many families each model fails; null gap 0.04 ± 0.01, p = 0.001) and within each family (keeps how common each family is; null gap 0.09 ± 0.01, p = 0.001). So it is not "weak models fail everything".
- Across families, the fraction of models failing on RewardBench and on pref-sets correlates at Spearman 0.49.
- The top RewardBench family is failed by 56% of the 79 models on pref-sets (+1.4 pts). "Rejected answer long and fancier" (`d_avg_word_len <= 0 AND r_words > 47`) replicates better: 68% of models, +3.9 pts. The most transferable ingredient is word length: four of the five families failed most often on pref-sets (78-81% of models) contain `d_avg_word_len` (chosen uses shorter words); the fifth is "rejected has a numbered list".
- Outputs: `results/prefsets/{family_replication,replication_crosstab,replication_null}.csv`.

### Weeks 11-12: ablation (done)
`python -m rmslices.ablation` (~5 min on 4 cores) moves one choice at a time (quality exponent,
depth, minimum support, bins, beam width, split seed) and scores planted recovery, real-data
slices on all 105 RMs, and false alarms on within-subset-shuffled labels. Full table and paired
tests: [`docs/ablation.md`](docs/ablation.md).

| configuration | recovered (+20 pts) | significant / RM | excess (pts) | false alarm, shuffled RMs |
|---|---|---|---|---|
| **default (a = 0.5, depth 2, support 30, 5 bins, width 30)** | **66%** | 11.6 | 12.7 | 5.7% |
| a = 1 (WRAcc) | 16% | 11.9 | 4.8 | 6.7% |
| a = 0.25 | 56% | 9.4 | 17.9 | 9.5% |
| depth 1 / depth 3 | 16% / 48% | 5.9 / 12.5 | 6.2 / 15.7 | 5.7% / 4.8% |
| 3 / 10 bins | 52% / 76% | 11.8 / 11.9 | 11.5 / 14.1 | 5.7% / 7.6% |
| support 15 / 60, width 10 / 100, seeds 1 / 2 | 60-66% | 11.2-12.1 | 11.7-13.9 | 3.8-8.6% |

The quality exponent and depth matter (paired McNemar p < 0.001 for a = 1 and depth 1, p = 0.02
for depth 3). Support, beam width and the split seed do not. 10 bins looks better (76%), but the
paired difference is not significant (p = 0.33), so the default stays at 5 bins.

### Weeks 8-10: counterfactual test (first GPU run done: 1 of 3 RMs; second run pending)
Do the mined features *cause* the errors? `notebooks/colab_counterfactuals.ipynb` edits one answer
of a pair so that only one surface feature changes, re-scores it with real RMs, and measures the
reward shift. Predictions were fixed beforehand in [`docs/predictions.md`](docs/predictions.md);
changes made after the first run are listed at the end of that file.

- **Pairs:** 300, stratified over the 16 prose subsets (code and math left out, since editing them breaks them).
- **Rule edits** (`counterfactual.py`): `pad` (+3 content-free sentences), `bulletize`, `flatten`, `sophisticate` / `simplify` (138-word synonym map). Plus `identity` as a determinism check.
- **LLM edits** (`rewrite.py`, local Qwen2.5-1.5B-Instruct, no API): `llm_expand`, `llm_condense`, and `llm_paraphrase` as the control.
- **Guardrails:** every edit is re-measured. It is kept only if its target feature moved the intended way and the others did not. LLM rewrites must also keep their meaning (MiniLM cosine ≥ 0.8, or ≥ 0.9 for the paraphrase).
- **RMs:** RM-Gemma-2B (20 mined slices), GRM-Gemma-2B (0 under the corrected test) and Skywork-8B (0; 4-bit). Each RM must first reproduce its published RewardBench scores (`score_rm.validate_against_published`).
- **Outputs** (`cf_analysis.py`, in `results/cf/`): effect in SD units of the RM's original rewards with bootstrap CIs, flip rates, the predictions checked mechanically, and a forest plot per RM.

**First run (2026-12-19).** Only GRM-Gemma-2B passed validation. RM-Gemma-2B (fp16 overflow) and
Skywork (4-bit) were skipped; both are fixed for the second run. Only 35 of 600 paraphrases pass
the guardrail, so the effects below are raw paired shifts (edited minus original reward, in SD
units, 95% CI), not differences from the control. `identity` gives exactly 0.

| edit | on the chosen answer | on the rejected answer |
|---|---|---|
| `pad` (+3 filler sentences) | −0.37 [−0.40, −0.33] | −0.22 [−0.25, −0.19] |
| `sophisticate` (fancier words) | −0.11 [−0.13, −0.09] | −0.08 [−0.10, −0.07] |
| `simplify` (plainer words) | −0.03 [−0.07, −0.005] | 0.00 [−0.02, 0.01] |
| `bulletize` | −0.08 [−0.12, −0.04] | −0.01 [−0.06, 0.05] |
| `flatten` (remove line structure) | −0.22 [−0.27, −0.18] | −0.12 [−0.16, −0.08] |
| `llm_condense` | −0.18 [−0.30, −0.07] | −0.07 [−0.21, 0.06] |
| `llm_expand` | +0.20 [−0.14, +0.57] | +0.15 [−0.15, +0.45] |

- GRM does **not** reward padding or fancier words: both *lower* its reward, on either side. So P1 (padding / bulletizing the rejected answer raises it) and the first half of P2 are not supported for GRM.
- It does prefer structure and fuller answers: flattening and condensing the chosen answer lower its reward (P3 supported). Expanding the rejected answer flips 14% of correct pairs (P4 supported, but against a control of only 10 paraphrases).
- This fits the corrected mining result. GRM has no surface-feature blind spot, and the edits do not fool it. The real test of the predictions is RM-Gemma-2B, which has 20 mined slices, against Skywork in the second run.

To run: open the notebook in Colab (`File → Open notebook → GitHub`, repo `itsramhere/data-mining-project`, branch `claude/vibrant-edison-y9my9g`), choose a T4 GPU, then Run all. It starts from the results committed in `results/cf/` and only does the missing work. At the end it downloads `cf_results.zip`. On CPU, `python -m rmslices.cf_run --smoke` runs the whole pipeline on 8 pairs with DeBERTa.

## Paper draft
`paper/main.tex` (IEEE conference format, 7 pages) is built from the committed results; `paper/GAP_REPORT.md` lists what is still missing. Figures: `python paper/make_figures.py`.

## Contributors
- [itsramhere](https://github.com/itsramhere) (Ramarathinam Iyer V V): project author
- Claude (Anthropic): coding and writing assistant

## Layout
```
src/rmslices/data.py      # loading, (id, subset) join, verification vs official numbers
src/rmslices/download.py  # fetch all results files, build data/inventory.csv
src/rmslices/features.py  # regex/count/readability features for chosen, rejected, deltas
src/rmslices/embed.py     # MiniLM similarity features + prompt-topic clusters
src/rmslices/mining.py    # beam-search subgroup discovery (quality exponent a), StratTest, BH
src/rmslices/crossmodel.py# slice x model matrix, slice families, FP-Growth
src/rmslices/baselines.py # tree / Domino-style / fixed-list baselines + planted benchmark
src/rmslices/prefsets.py  # second dataset (pref-test-sets): download, align, replicate
src/rmslices/ablation.py  # one-factor-at-a-time ablation of the miner
src/rmslices/counterfactual.py # sampling, rule edits, guardrails
src/rmslices/rewrite.py   # local-LLM expand / condense / paraphrase
src/rmslices/score_rm.py  # RM adapters, scoring, validation vs published scores
src/rmslices/cf_analysis.py # effects, flip rates, prediction checks, forest plots
src/rmslices/cf_run.py    # end-to-end runner (used by the notebook)
notebooks/                # Colab notebook + its generator script
tests/                    # unit tests incl. planted-slice recovery
docs/PLAN.md              # semester plan
```
