# Paper draft: gap report

Build: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`.
Figures: `python paper/make_figures.py` from the repo root (they are read from `results/`).
Format: IEEE conference template (IEEEtran). It is the default because no venue was chosen.
Length: 7 pages including references. Check the target venue's page limit and blind-review rules.

## Red [TODO] markers in `main.tex`
| Marker | Where | What is needed |
|---|---|---|
| author names / affiliation / email | title block | Yours. Remove them if the venue is double-blind |
| repository URL | end of Introduction | Link to the repo, or delete it under double-blind review |
| acknowledgments | before References | Optional |
| pending second Colab run (x2) | Sec. V-F | RM-Gemma-2B and Skywork results. They decide P1–P5 for the RM that has 20 mined slices |

No `[CITE]` markers remain. Each of the 33 references was checked this session against arXiv, Crossref, OpenAlex or JMLR.
Preprints are cited as arXiv. Several have since appeared at venues (for example RewardBench, Domino and GRM). Add those venues only after checking them on the venue's own page.

## Assumptions and hedged statements to confirm
- **Why RM-Gemma-2B failed validation.** The paper says we "suspect" fp16 overflow. This is not yet confirmed: the fp32 rerun should show whether it fixes the mismatch.
- **"Facets of a single preference."** Sec. V-D says this is one reading of why the top 4 slices are failed together, and that the mining does not show it.
- **Why 195 of 230 families are failed more often on pref-test-sets.** Fig. 2's caption gives one possible reason: the larger dataset gives the test more power. It is offered as a hedge and was not tested.
- **"Generic LLM-rewrite effect"** for `llm_condense` on the rejected answer. This is an interpretation, not a tested result.
- **The (n/N)^a family.** It is attributed to the Atzmueller survey. Check that the survey states the family before submitting; I only read its metadata.

## Inconsistencies found in the repo (the paper follows the result files)
1. **Feature count.** README says 70 features per pair. The feature table `data/features_emb.parquet` has **56** (58 columns minus id and subset). The paper uses 56.
2. **DeBERTa's top slice.** README lists `d_words <= -7 AND r_digit_frac <= 0.018` (+9 pts). The top row of `results/slices_..deberta.._adjusted.csv` is `len_ratio <= 0.857 AND r_flesch <= 47.867` (+9.2 pts). The paper does not name either.
3. **The fifth most-failed family.** README calls it "chosen more readable and shorter (57 RMs, +4.5)". In `slice_prevalence.csv`, the fifth representative is `len_ratio <= 0.857 AND prompt_words <= 17` (57 RMs, +4.0 pts). `d_flesch > 0 AND d_words <= 0` is +4.5 pts, but that figure is at family level. The paper names only the top four.
4. **Paraphrases kept.** README says 35 of 600. That is the count at the revised ±20% tolerance. The committed first-run effects use the original ±10% tolerance: 21 kept (11 chosen, 10 rejected). The paper reports 21 and states the change.
5. **Family-level and representative-level counts.** `families.csv` counts a model if *any* member slice fails (top family: 78 RMs). The representative slice alone gives 63. The paper uses 63 in the text. Fig. 2's x-axis is family-level, as `family_replication.csv` is, and its caption says so.

## Likely reviewer objections
1. **"The causal claim rests on the one RM that has no slices."** The second Colab run answers this. If RM-Gemma-2B's effects are also null, say that the slices are correlational.
2. **"The paraphrase control is too small, so LLM-edit effects cannot be told apart from rewriting noise."** A larger or length-controllable rewriter would fix it. Otherwise, drop the LLM edits from the claims and keep only the rule edits.
3. **"Surface features only; the slices may reflect how RewardBench was built (for example, which subsets pair long rejected answers with short chosen ones)."** The subset adjustment and the pref-test-sets replication partly answer this. A per-source breakdown of the replication would help further.
