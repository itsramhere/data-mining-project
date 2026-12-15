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
pytest
```
Results are written to `results/slices_<model>.csv`.

## Status
### Phase 0: data join (done)
- All 150 published per-pair results files (debug checkpoints excluded) download and join to RewardBench (`python -m rmslices.download`, ~1 GB into `data/hf/`).
- **138 models are usable**: the recomputed per-subset accuracy equals the official RewardBench numbers exactly. 132 of them also have numeric scores. Older DPO files have no `id` column; they are aligned by storage order, and the prompts and accuracy check confirm the alignment.
- 12 generative judges (Gemini, Llama-3.1 Instruct, CompassJudger, Prometheus, etc.) do not reproduce their official numbers (or have none), so they are excluded. 105 models remain once the `_ref_free` variants are left out.

### Weeks 3-4: subset-adjusted mining + richer features (done)
- **Features:** 70 per pair. Regex/count features, readability (built-in Flesch), MiniLM embedding similarity (chosen-rejected, prompt-chosen, prompt-rejected) and 20 prompt-topic clusters labelled by TF-IDF.
- **Subset-adjusted quality (default):** the error is compared to what the pair's RewardBench subset predicts, so slices that only re-discover a subset (e.g. math-prm) score ~0. The holdout test is a one-sided z-test against that baseline, with BH correction.

| RM | Base acc. | Significant slices: plain WRAcc | Significant slices: subset-adjusted | Top adjusted slice (excess error) |
|---|---|---|---|---|
| weqweasdas/RM-Gemma-2B | 0.671 | 20/20 | 20/20 | `c_lines <= 1 AND r_lines > 1` (+15 pts) |
| Ray2333/GRM-Gemma-2B | 0.850 | 15/20 | 19/20 | `d_avg_word_len <= 0 AND r_avg_word_len > 4.98` (+7 pts) |
| OpenAssistant/deberta-v3-large-v2 | 0.595 | 20/20 | **0/20** | its "slices" were subset effects |
| Skywork-Reward-Llama-3.1-8B | 0.933 | 10/20 | **0/20** | no surface-feature blind spot |
| null: labels shuffled globally | | | 0/20 (all 4) | |
| null: labels shuffled within subsets | | | 0/20 (all 4) | |

### Weeks 5-7 (first pass): cross-model blind spots (done)
`python -m rmslices.crossmodel` mines all 105 models (~12 min on CPU). It pools the 684 significant slices, tests every slice on every model (BH over the whole 684 x 105 matrix), groups near-duplicate slices into 136 families, and runs FP-Growth over the families each model fails.

- **The most systemic blind spot:** the *preferred answer is shorter and uses shorter / simpler words than the rejected one* (`d_words <= -7 AND d_avg_word_len <= 0`). 56 of 105 RMs (53%) fail it significantly, with +6.5 pts excess error on average beyond the subset baseline. Related families (chosen more readable, chosen single-line vs multi-line rejected) are failed by 50-67% of models.
- FP-Growth finds that these length / word-sophistication / readability families co-occur in ~46% of models. It is one shared "verbose and fancy beats short and plain" bias, not four separate ones.
- Weak and mid-strength RMs (accuracy < 0.9) each have ~10 significant slices. The strongest 13 (> 0.9) have ~5.5.
- Outputs: `results/crossmodel/{per_model,matrix,slice_prevalence,families,frequent_slice_sets}.csv`.

Caveats to address next: the family-level "fails" counts a model if any member slice is significant, which is generous; the representative-slice numbers above are the conservative ones. Slices come from text features only, so whether the features *cause* the errors is left to the counterfactual phase (weeks 8-10).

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
src/rmslices/mining.py    # beam-search subgroup discovery (WRAcc / subset-adjusted) + holdout/BH
src/rmslices/crossmodel.py# slice x model matrix, slice families, FP-Growth
src/rmslices/counterfactual.py # sampling, rule edits, guardrails
src/rmslices/rewrite.py   # local-LLM expand / condense / paraphrase
src/rmslices/score_rm.py  # RM adapters, scoring, validation vs published scores
src/rmslices/cf_analysis.py # effects, flip rates, prediction checks, forest plots
src/rmslices/cf_run.py    # end-to-end runner (used by the notebook)
notebooks/                # Colab notebook + its generator script
tests/                    # unit tests incl. planted-slice recovery
docs/PLAN.md              # semester plan
```
