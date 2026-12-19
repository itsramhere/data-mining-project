# Plan: Mining Reward-Model Blind Spots with Subgroup Discovery (Idea 3)

## Context
Data Mining course project (BTech). The teacher expects master's-level work. Goal for the semester: a reproducible repo, an interactive demo and a workshop-style paper.
Reward models (RMs) score LLM answers. Known biases (length, lists, flattery) are found by *testing a fixed list* of features ([Flattery, Fluff, Fog](https://arxiv.org/pdf/2506.05339)), or by *describing the preference data* ([WIMHF](https://arxiv.org/pdf/2510.26202)). Slice discovery ([Domino](https://arxiv.org/pdf/2203.14960)) has been used for vision classifiers, not for RMs.

**Thesis:** classic subgroup discovery run on RM *errors* finds conjunctive, human-readable failure slices without a predefined bias list (e.g. "both answers > 300 tokens ∧ chosen has no list → accuracy 52%"). Many of these slices are shared across RMs. Edited answer pairs (counterfactuals) confirm that the features cause the error.

Constraints chosen by the user: free Colab/Kaggle GPU, a full semester aimed at a paper, rule-based edits plus a local model (no paid API).

## Data (all public)
- `allenai/reward-bench` on HF: split `filtered` (2,985 rows; `raw` has 5,123). Columns: `prompt, chosen, chosen_model, rejected, rejected_model, subset, id`. License ODC-BY.
- `allenai/reward-bench-results`: `eval-set-scores/<org>/<model>.json` holds per-pair scores for ~40 orgs (e.g. `eval-set-scores/allenai/tulu-2-dpo-7b.json`). `pref-sets-scores/` covers extra preference sets (Anthropic HH, SHP, etc.) and is used for the generalisation study.
- **Unverified:** the exact JSON schema, and whether rows join to reward-bench by `id` or by order/prompt text. Phase 0 settles this. Fallback: score the 2,985 pairs ourselves on Colab with 3–4 RMs (feasible in a few GPU-hours).

## Repo layout (repo is empty; everything is new)
```
pyproject.toml / requirements.txt   # datasets, pandas, pysubgroup, scikit-learn, mlxtend, sentence-transformers, textstat, transformers, bitsandbytes, streamlit, pytest
src/rmslices/
  data.py          # load reward-bench + results JSON; build pair table: id, subset, scores_chosen/rejected, error = score_c <= score_r, margin
  features.py      # per-pair features (see below); cached to data/features.parquet
  mining.py        # own beam search (WRAcc, binary target; pysubgroup 2.0 changed its API, kept as optional cross-check), depth ≤3, min support
  baselines.py     # (a) decision tree on errors, (b) Domino-style error-aware GMM on embeddings, (c) fixed-list bias tests
  validate.py      # discovery/holdout split, permutation test, Benjamini–Hochberg, bootstrap CIs
  crossmodel.py    # slices × models matrix; FP-Growth (mlxtend) over "which slices each RM fails" → systemic vs model-specific
  counterfactual.py# rule-based edits + local-LLM paraphrase controls
  score_rm.py      # score (prompt, answer) with an HF reward model (4-bit), batched; used in Colab
  synth.py         # planted-slice generator for testing the miner
notebooks/colab_score_rms.ipynb      # GPU scoring (fallback + counterfactuals)
app/dashboard.py                     # Streamlit demo
paper/                               # LaTeX (ACM/IEEE workshop template), figures/
tests/                               # pytest
```

## Features (computed for chosen, rejected, and Δ = chosen − rejected)
- **Length/format:** tokens, Δtokens, bullets, numbered lists, headers, bold, code fences, tables, URLs, digits.
- **Style:** hedges ("I'm not sure", "might"), apologies, "As an AI", refusal flag (regex + small classifier), exclamation marks, second-person address, Flesch readability (textstat).
- **Content/relation:** chosen–rejected similarity (embedding cosine, edit ratio), overlap with the prompt, a prompt-topic cluster (sentence-transformers + KMeans, k≈20), prompt length, prompt-is-code/math.
- **Metadata:** `subset`, model families of `chosen_model`/`rejected_model`.
- Continuous features are discretised into quantile bins (plus a few meaningful cut-offs) so that slices read like rules.

## Method
1. **Target:** binary `error` (primary). `margin` is the numeric target for robustness.
2. **Subgroup discovery** (pysubgroup beam search, depth ≤3, min support ≥30 pairs):
   - Quality: WRAcc on error; also accuracy-deficit × √support.
   - Redundancy removal: drop a slice if its cover overlaps a better slice by > 80%.
3. **Statistical validity:**
   - Mine on a 50% discovery split, re-test on the holdout.
   - Report only slices that survive a permutation test with BH at FDR 0.05.
   - Bootstrap CIs on slice accuracy.
4. **Cross-model mining:** run steps 2–3 for every RM with scores.
   - Build a binary model × slice "fails" matrix.
   - Run FP-Growth to find slice-sets shared across RMs ("systemic blind spots").
   - Cluster RMs by their failure profile.
5. **Baselines:** decision tree on errors; Domino-style clustering of embeddings; the fixed bias list from prior work. Compare on precision of planted slices, holdout replication rate and interpretability (rule length).
6. **Counterfactual validation** (top ~10 slices):
   - Rule-based edits that switch exactly one slice feature: add/remove bullets, add filler sentences of the same meaning, add a hedge, wrap in a code fence, add "As an AI…".
   - Control: a paraphrase with no feature change, made by a local Qwen2.5-1.5B/3B-Instruct.
   - Re-score with 2–3 RMs on Colab (4-bit ≤8B, e.g. Skywork / RLHFlow / OpenAssistant DeBERTa; confirm which exist in `eval-set-scores`).
   - Metric: mean reward shift vs control, and the flip rate of the chosen/rejected order.
7. **Generalisation (paper extension):** check whether RewardBench slices replicate on `pref-sets-scores` (HH-RLHF/SHP).

## Timeline (~16 weeks)
| Weeks | Work | Exit criterion |
|---|---|---|
| 1 ✅ | Phase 0: download data, inspect results JSON, build the join in `data.py` | Recomputed per-RM accuracy matches the RewardBench leaderboard within ±0.5 pt |
| 2 ✅ | **Kill test:** basic features + pysubgroup on 3 RMs | At least one depth-≤2 slice with accuracy ≥15 pt below average that survives the holdout. If none, pivot to the margin target or the pref-sets data |
| 3–4 ✅ | Full features, `synth.py` planted-slice test, `validate.py` | Miner recovers planted slices (precision/recall ≥0.8 at a 10-pt effect) |
| 5–7 ✅ | All RMs, cross-model FP-Growth, baselines (tree, Domino-style, fixed bias list) + planted benchmark | Slice × model matrix plus a comparison table |
| 8–10 (run 1 done for GRM; run 2 for RM-Gemma + Skywork pending) | Counterfactual edits and Colab scoring | Effect sizes with CIs for the top-10 slices |
| 11–12 ✅ | Generalisation on pref-sets; ablations (depth, support, binning, quality exponent) | Replication table |
| 13–14 | Streamlit dashboard: pick an RM → ranked slices → example pairs → live counterfactual toggle | Demo runs from cached data |
| 15–16 | Paper and report | Draft submitted to course; target a KDD/ICDM/SDM workshop or similar |

## Verification
- `pytest tests/`: feature extractors on hand-written examples; each counterfactual edit changes only its target feature; the join yields 2,985 rows with no NaN scores.
- **Sanity checks:** per-RM accuracy matches the leaderboard; shuffling the error labels yields no significant slices (false-positive check).
- **Planted-slice test:** `synth.py` injects errors into a known conjunction; the miner must rank it in the top 3.
- **End to end:** `python -m rmslices.mining --rm <model>` → `results/slices_<model>.csv`; `streamlit run app/dashboard.py` shows them; the Colab notebook re-scores counterfactuals and writes `results/cf_effects.csv`.
- Work goes on branch `claude/vibrant-edison-y9my9g`, committed per phase.

## Risks
- **Results-file schema doesn't join:** fall back to self-scoring on Colab (already planned).
- **Few significant slices with only 2,985 pairs:** add `raw` (5,123 rows) and pref-sets; relax depth to 2.
- **Concurrent work:** re-run the prior-art search (WIMHF follow-ups, "reward model slice discovery") in week 8 and before submission.
