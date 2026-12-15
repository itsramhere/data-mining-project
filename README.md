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
pip install -e ".[dev]"
```
```bash
python -m rmslices.data      # download + join + verify against official accuracies
```
```bash
python -m rmslices.mining    # kill test: mine slices, validate on holdout
```
```bash
python -m rmslices.mining --shuffle-labels   # null control (should find nothing)
```
```bash
pytest
```
Results are written to `results/slices_<model>.csv`.

## Status
**Phase 0 (data join): done.** For 6 RMs, our recomputed per-subset accuracy matches the
official RewardBench numbers exactly (max difference 0.0).

**Kill test (week 2): passed for weak and mid-strength RMs.** Setup: depth ≤ 2, 50/50 discovery/holdout split stratified by subset, one-sided binomial test, BH at q < 0.05.

| RM | Base acc. | Significant slices (holdout) | Biggest accuracy drop | Excess error beyond subset mix |
|---|---|---|---|---|
| weqweasdas/RM-Gemma-2B | 0.671 | 20/20 | −36 pts (`d_words <= -7 AND c_digit_frac <= 0.045`) | +12 pts |
| OpenAssistant/deberta-v3-large-v2 | 0.595 | 20/20 | −35 pts (mostly math-prm) | ≈ 0 to +5 pts |
| Ray2333/GRM-Gemma-2B | 0.850 | 3/20 | −5 pts | +4 pts |
| Skywork-Reward-Llama-3.1-8B | 0.933 | 6/20 | −5 pts | ≈ +1 pt |
| *any of the above, labels shuffled* | | **0/20** | | |

Takeaways for the next phase:
1. A plain WRAcc search largely **re-discovers benchmark subsets** (e.g. math-prm). The
   "excess vs subset mix" column shows this. The next step is a subset-conditioned quality
   function (error relative to the slice's subset-expected error) or mining within subsets.
2. A real length/format bias survives this control for weaker RMs: slices where the
   *chosen answer is shorter* lose up to 12 points beyond what their subset mix predicts.
3. Strong RMs (Skywork) have only small slices on these surface features. The plan's
   embedding/topic features and the `raw` split are the next levers.

## Layout
```
src/rmslices/data.py      # loading, (id, subset) join, verification vs official numbers
src/rmslices/features.py  # regex/count features for chosen, rejected and their deltas
src/rmslices/mining.py    # beam-search subgroup discovery + holdout/BH validation
tests/                    # unit tests incl. planted-slice recovery
docs/PLAN.md              # semester plan
```
