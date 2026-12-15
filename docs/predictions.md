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
