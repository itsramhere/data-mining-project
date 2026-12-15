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
pytest
```
Results are written to `results/slices_<model>.csv`.

## Status
### Phase 0: data join (done)
- All 150 published per-pair results files (debug checkpoints excluded) download and join to RewardBench (`python -m rmslices.download`, ~1 GB into `data/hf/`).
- **138 models are usable**: the recomputed per-subset accuracy equals the official RewardBench numbers exactly. 132 of them also have numeric scores. Older DPO files have no `id` column; they are aligned by storage order, and the prompts and accuracy check confirm the alignment.
- 12 generative judges (Gemini, Llama-3.1 Instruct, CompassJudger, Prometheus, etc.) do not reproduce their official numbers (or have none), so they are excluded. 105 models remain once the `_ref_free` variants are left out.

### Correction to the holdout test (affects every number below)
The first version compared a slice's holdout errors with subset error rates estimated on the
*discovery* half (a plug-in z-test). That ignores the sampling error of those rates, so for large
slices it is anti-conservative: in a simulation with no real effect it flagged 8-13% of fixed
slices at the nominal 5%. The test is now `mining.StratTest`, a stratified (Cochran-Mantel-Haenszel
style) hypergeometric test that conditions on each subset's holdout error count. The same
simulation gives 4-6% (`tests/test_generalisation.py::test_strat_test_calibrated_under_null`),
and the planted benchmark's no-effect runs (delta = 0) dropped from 10-22% to 4% "any slice
significant". All results below were re-run with it. The main casualty is GRM-Gemma-2B: its
holdout error rates happen to run above its discovery rates in several subsets (hep-cpp 27% vs
13%), and the old test credited that shift to its large slices.

### Weeks 3-4: subset-adjusted mining + richer features (done)
- **Features:** 70 per pair. Regex/count features, readability (built-in Flesch), MiniLM embedding similarity (chosen-rejected, prompt-chosen, prompt-rejected) and 20 prompt-topic clusters labelled by TF-IDF.
- **Subset-adjusted quality (default):** the error is compared to what the pair's RewardBench subset predicts, so slices that only re-discover a subset (e.g. math-prm) score ~0. The holdout test is the stratified test above, with BH correction.

| RM | Base acc. | Significant slices: plain WRAcc | Significant slices: subset-adjusted | Note |
|---|---|---|---|---|
| weqweasdas/RM-Gemma-2B | 0.671 | 20/20 | **20/20** | e.g. `c_lines <= 1 AND r_lines > 1` |
| Ray2333/GRM-Gemma-2B | 0.850 | 15/20 | 0/20 | was 19/20 under the old test (see above) |
| OpenAssistant/deberta-v3-large-v2 | 0.595 | 20/20 | 1/20 | its WRAcc "slices" were subset effects |
| Skywork-Reward-Llama-3.1-8B | 0.933 | 10/20 | 0/20 | no surface-feature blind spot |
| null: labels shuffled globally | | | 0-1/20 | |
| null: labels shuffled within subsets | | | 0/20 (all 4) | |

### Weeks 5-7: cross-model blind spots (done)
`python -m rmslices.crossmodel` mines all 105 models (~2 min on CPU). It pools the 829 significant slices, tests every slice on every model (BH over the whole 829 x 105 matrix), groups near-duplicate slices into 128 families, and runs FP-Growth over the families each model fails.

- **The most systemic blind spot is unchanged:** the *preferred answer is shorter and uses shorter / simpler words than the rejected one* (`d_avg_word_len <= 0 AND d_words <= -7`). Counting only the family's representative slice, 64 of 105 RMs (61%) fail it significantly, with +6.5 pts excess error beyond the subset baseline (216 holdout pairs). The next five families (rejected answer long, rejected uses long words, chosen much shorter with few digits, chosen more readable) are failed by 55-58% of models at the representative level.
- The four most-failed representative slices are failed *together* by 50% of models: one shared "long, fancy, structured beats short and plain" bias, not four separate ones.
- Significant slices per model by base accuracy: 15 (< 0.7), 14.8 (0.7-0.8), 8.6 (0.8-0.9), 1.5 (> 0.9).
- Outputs: `results/crossmodel/{per_model,matrix,slice_prevalence,families,frequent_slice_sets}.csv` (FP-Growth at support >= 0.5).
- Caveat: the family-level `models_failing` column counts a model if *any* member slice is significant, which is generous; quote the representative-slice numbers. Under the conditional test, very large slices (> 60% of the holdout) can be significant with ~1 pt excess, so read the excess column too.

#### Baselines (`python -m rmslices.baselines`)
Every method proposes slices on the discovery half and is scored with the same holdout test, BH,
and a minimum of 15 holdout pairs.
- `beam`: our miner (subset-adjusted WRAcc). `beam_z`: the same with generality exponent a = 0.5 (quality ∝ sqrt(n) x excess, z-score-like).
- `tree`: depth-2 regression tree on the residual (error minus subset rate); positive leaves become slices.
- `domino`: Domino-style diagonal GMM (20 components) on [PCA-32(MiniLM prompt + chosen-rejected embeddings), 10 x residual]; holdout pairs are assigned from the embedding part only.
- `fixed`: a hand-written list of 7 known RM biases (chosen shorter, rejected has more list items / bold, chosen refuses / hedges / apologises, rejected has more "!").

All 105 RMs (`results/baselines/real_summary.csv`, means per model):

| method | proposed | significant | precision | mean excess (pts) | holdout coverage | interpretable |
|---|---|---|---|---|---|---|
| beam | 20 | 11.9 | 0.59 | 4.8 | 0.75 | yes, 2 conditions |
| beam_z | 20 | 11.6 | 0.58 | **12.7** | 0.35 | yes, 2 conditions |
| tree | 2.1 | 1.1 | 0.56 | 14.1 | 0.23 | yes |
| domino | 6.7 | 0.9 | 0.14 | 20.5 | 0.04 | no (clusters) |
| fixed list | 7 | 1.5 | 0.22 | 6.6 | 0.27 | yes, 1 condition |

**Planted-slice benchmark** (`results/baselines/planted_summary.csv`): RM-Gemma-2B's per-subset
error rates, labels resampled, plus extra error delta on a random 2-condition slice covering 3-10%
of pairs; 50 trials per delta. "Recovered" = a significant slice with Jaccard >= 0.5 to the truth.

| delta | beam | beam_z | tree | domino | fixed | any slice significant when delta = 0 |
|---|---|---|---|---|---|---|
| 0 (null) | 0% | 0% | 0% | 0% | 0% | 4% (beam, beam_z, tree, fixed), 12% (domino) |
| +10 pts | 2% | 6% | 2% | 0% | 2% | |
| +20 pts | 16% | **72%** | 14% | 0% | 6% | |

Findings: (1) WRAcc ties a slice with any superset that only adds average rows, so plain `beam`
reports broad supersets of the planted slice; the a = 0.5 quality fixes this (16% → 72% recovery)
at no cost on the null. It is the better default for the paper; the main mining still uses WRAcc
until the ablation (weeks 11-12) is run. (2) Domino finds high-error clusters, but they are not
reproducible on holdout and cannot be read as rules. (3) With 1,490 holdout pairs, +10-pt slices
of 3-10% support are below the detection limit of every method: RewardBench alone is too small,
which is why the second dataset matters.

### Weeks 11-12: does it generalise to other preference data? (done)
`allenai/pref-test-sets` has 43,175 pairs from 9 sources (Anthropic HH helpful / harmless / HHH,
MT-Bench human and GPT-4 labels, PKU-SafeRLHF better / safer, SHP, TL;DR summarize). The
published per-pair results cover **79 of our 105 RMs**; each file is keyed to the dataset by
(source, row position) and checked against the stored answer text, and every file reproduces its
official per-source accuracy exactly (`python -m rmslices.prefsets download`). One API judge
(GPT-4o, scored on a subsample) fails the text check and is left out.

The 84 RewardBench families that use only text features (44 need RewardBench-specific embeddings /
topics) are applied **unchanged, thresholds included**, and tested per (model, family) with the
same stratified test (strata = the 9 sources), BH over the whole matrix.

| | fails on pref-sets | does not |
|---|---|---|
| failed on RewardBench | **1,796** | 388 |
| did not fail on RewardBench | 1,537 | 2,915 |

- If a model fails a family on RewardBench, it fails it on pref-sets **82%** of the time, against 35% otherwise.
- The gap (0.48) is far outside two permutation nulls: shuffling the RewardBench labels within each model (keeps how many families each model fails; null gap 0.03 ± 0.01, p = 0.001) and within each family (keeps how common each family is; null gap 0.09 ± 0.01, p = 0.001). So it is not "weak models fail everything".
- Across families, the fraction of models failing on RewardBench and on pref-sets correlates at Spearman 0.62.
- The top RewardBench family (chosen shorter with simpler words) is failed by 57% of the 79 models on pref-sets. Structure families replicate most strongly: `d_avg_word_len <= 0 AND r_lines > 1` (rejected multi-line) is failed by 79% of models, +7.7 pts.
- Outputs: `results/prefsets/{family_replication,replication_crosstab,replication_null}.csv`.

### Weeks 8-10: counterfactual test (built; waiting for the GPU run)
Do the mined features *cause* the errors? `notebooks/colab_counterfactuals.ipynb` edits one answer
of a pair so that only one surface feature changes, re-scores it with real RMs, and compares the
shift with a paraphrase control. Predictions were fixed beforehand in [`docs/predictions.md`](docs/predictions.md).

- **Pairs:** 300, stratified over the 16 prose subsets (code and math left out, since editing them breaks them).
- **Rule edits** (`counterfactual.py`): `pad` (+3 content-free sentences), `bulletize`, `flatten`, `sophisticate` / `simplify` (138-word synonym map). Plus `identity` as a determinism check.
- **LLM edits** (`rewrite.py`, local Qwen2.5-1.5B-Instruct, no API): `llm_expand`, `llm_condense`, and `llm_paraphrase` as the control.
- **Guardrails:** every edit is re-measured. It is kept only if its target feature moved the intended way and the others did not. LLM rewrites must also keep their meaning (MiniLM cosine ≥ 0.8, or ≥ 0.9 for the paraphrase).
- **RMs:** RM-Gemma-2B and GRM-Gemma-2B (many mined slices); Skywork-8B as a negative control (no slices, 4-bit). Each RM must first reproduce its published RewardBench scores (`score_rm.validate_against_published`). DeBERTa passes on CPU: r = 0.999, 100% agreement on non-tied pairs.
- **Outputs** (`cf_analysis.py`): effect in SD units vs the control with bootstrap CIs, flip rates, the predictions checked mechanically, and a forest plot per RM.

To run: open the notebook in Colab (`File → Open notebook → GitHub`, repo `itsramhere/data-mining-project`, branch `claude/vibrant-edison-y9my9g`), choose a T4 GPU, then Run all. At the end it downloads `cf_results.zip`. On CPU, `python -m rmslices.cf_run --smoke` runs the whole pipeline on 8 pairs with DeBERTa.

## Layout
```
src/rmslices/data.py      # loading, (id, subset) join, verification vs official numbers
src/rmslices/download.py  # fetch all results files, build data/inventory.csv
src/rmslices/features.py  # regex/count/readability features for chosen, rejected, deltas
src/rmslices/embed.py     # MiniLM similarity features + prompt-topic clusters
src/rmslices/mining.py    # beam-search subgroup discovery, stratified holdout test (StratTest), BH
src/rmslices/crossmodel.py# slice x model matrix, slice families, FP-Growth
src/rmslices/baselines.py # tree / Domino-style / fixed-list baselines + planted benchmark
src/rmslices/prefsets.py  # second dataset (pref-test-sets): download, align, replicate
src/rmslices/counterfactual.py # sampling, rule edits, guardrails
src/rmslices/rewrite.py   # local-LLM expand / condense / paraphrase
src/rmslices/score_rm.py  # RM adapters, scoring, validation vs published scores
src/rmslices/cf_analysis.py # effects, flip rates, prediction checks, forest plots
src/rmslices/cf_run.py    # end-to-end runner (used by the notebook)
notebooks/                # Colab notebook + its generator script
tests/                    # unit tests incl. planted-slice recovery
docs/PLAN.md              # semester plan
```
