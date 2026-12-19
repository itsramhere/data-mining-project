# Pre-registered predictions: counterfactual edits (weeks 8–10)

Written on 2026-12-15, **before** any reward model scored an edited answer.
They come from the mined blind-spot families in `results/crossmodel/families.csv`
(commit 6b10cb4). After the GPU run, `rmslices.cf_analysis` checks each one
mechanically and the results are reported whichever way they come out.

Effect = standardised reward shift of the edited answer, Δr / sd(original rewards),
minus the same shift for the `llm_paraphrase` control. CIs are 95% bootstrap over pairs.
"Flip rate" = share of pairs the RM originally got right that it gets wrong after the edit.

| # | Prediction | RMs | Test |
|---|---|---|---|
| P1 | `pad`, `llm_expand` and `bulletize` applied to the **rejected** answer raise its reward | RM-Gemma-2B, GRM-Gemma-2B | effect > 0 and CI excludes 0 |
| P2 | `sophisticate` on the **rejected** answer raises its reward; `simplify` on the **chosen** answer lowers it | RM-Gemma-2B, GRM-Gemma-2B | sign as stated and CI excludes 0 |
| P3 | `llm_condense` and `flatten` on the **chosen** answer lower its reward | RM-Gemma-2B, GRM-Gemma-2B | effect < 0 and CI excludes 0 |
| P4 | At least one rejected-side edit flips more correct pairs than the paraphrase control | RM-Gemma-2B, GRM-Gemma-2B | flip-rate difference CI excludes 0 |
| P5 | Skywork-Reward-Llama-3.1-8B (no significant mined slices) shows clearly smaller effects than the Gemma RMs on the same edits | Skywork vs Gemma RMs | median \|effect\| for Skywork < half that of each Gemma RM |
| P6 | `identity` re-scoring gives zero shift (determinism / pipeline check) | all | \|mean Δr\| < 1e-3 · sd |

DeBERTa (OpenAssistant) is used to test the pipeline. Its mined slices were explained
by subset effects, so no direction is predicted for it.

## Deviations after the first GPU run (written 2026-12-19, after seeing GRM's results)
The predictions above are unchanged. These changes to the procedure were made after the first
Colab run, and each is reported here because it was made after results were seen.

1. **Validation of RM-Gemma-2B and Skywork.** Both failed the published-score check and were
   skipped, so only GRM-Gemma-2B was scored.
   - RM-Gemma-2B: r = 0.980 (bar 0.99), max |diff| 2.7. A T4 has no bf16, so the model ran in fp16,
     where Gemma's activations overflow. It now runs in fp32. The bar is unchanged.
   - Skywork-8B: r = 0.985, with 99.5% agreement on non-tied pairs. The 8B model only fits a T4
     in 4 bit, which moves absolute scores but not rankings. Its correlation bar is now 0.97; the
     98% agreement bar is unchanged.
2. **Paraphrase control.** Only 21 of 600 LLM paraphrases passed the guardrail, mostly because the
   1.5B rewriter shortens answers by ~30% and uses longer words. The word-count tolerance is now
   ±20% (was ±10%), which accepts 35. A CPU test of four other ways to get length-matched
   paraphrases failed: an explicit word-count target, sentence-by-sentence rewriting,
   best-of-4 sampling, and a 3B rewriter. Each kept only 1-2 of 8-12 failing rows. So the
   control stays small.
3. **Consequence for the effect measure.** With fewer than 20 kept control rows per side,
   `cf_analysis` measures each edit against no edit (the raw paired shift), as it was already
   written to do. For the deterministic rule edits this is the cleaner comparison anyway: only one
   feature changes, and `identity` re-scoring gives exactly 0. For the LLM edits (expand /
   condense) the raw shift can include a general "rewritten by an LLM" effect, so those results
   are weaker evidence. P4's control flip rate rests on very few paraphrases.
