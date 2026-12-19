"""End-to-end counterfactual run (used by the Colab notebook; also runs on CPU with --smoke).

    python -m rmslices.cf_run                     # N=300, Qwen2.5-1.5B rewriter, 3 RMs (GPU)
    python -m rmslices.cf_run --smoke             # N=8, Qwen2.5-0.5B, DeBERTa only (CPU, ~15 min)

Steps (each resumable; outputs in --out, default results/cf/):
  1. sample prose pairs + rule edits            -> edits_rule.parquet
  2. LLM rewrites (expand/condense/paraphrase)  -> rewrites.parquet
  3. merged edit table                          -> edits.parquet, edit_summary.csv
  4. per RM: validate vs published scores, then score every kept row
                                                -> validation.csv, scores_<rm>.parquet
  5. analysis                                   -> cf_effects.csv, cf_predictions.csv, *.png
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import pandas as pd

from .cf_analysis import RESULTS, run as analyse
from .counterfactual import edit_summary, make_rule_edits, sample_pairs
from .data import load_bench

DEFAULT_RMS = ["weqweasdas/RM-Gemma-2B", "Ray2333/GRM-Gemma-2B-rewardmodel-ft",
               "Skywork/Skywork-Reward-Llama-3.1-8B"]


def tag(model: str) -> str:
    return model.replace("/", "__")


def step_edits(out: Path, n: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample = sample_pairs(load_bench(), n, seed)
    sample.to_parquet(out / "sample.parquet")
    rule = make_rule_edits(sample)
    rule.to_parquet(out / "edits_rule.parquet")
    print(f"sample: {len(sample)} pairs; rule edits: {int(rule['kept'].sum())}/{len(rule)} rows kept")
    return sample, rule


def step_rewrites(out: Path, sample: pd.DataFrame, rewriter_name: str, batch_size: int) -> pd.DataFrame:
    from .rewrite import Rewriter, make_llm_edits, recheck

    cache = out / "rewrites.parquet"
    done = pd.read_parquet(cache) if cache.exists() else None
    if done is not None and len(done) == 3 * 2 * len(sample):  # all cached: no need to load the LLM
        llm = done
    else:
        rw = Rewriter(rewriter_name)
        llm = make_llm_edits(sample, rw, cache, batch_size=batch_size)
        del rw
    llm = recheck(llm, sample)  # current guardrails (paraphrase tolerance changed after run 1)
    llm.to_parquet(cache)
    _free()
    return llm


def step_merge(out: Path, rule: pd.DataFrame, llm: pd.DataFrame | None) -> pd.DataFrame:
    cols = ["id", "subset", "side", "edit", "prompt", "text", "kept", "reason"]
    edits = pd.concat([rule[cols]] + ([llm[cols]] if llm is not None and len(llm) else []), ignore_index=True)
    edits["kept"] = edits["kept"].astype(bool)
    edits.to_parquet(out / "edits.parquet")
    summ = edit_summary(edits)
    summ.to_csv(out / "edit_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))
    return edits


def step_score(out: Path, edits: pd.DataFrame, rms: list[str], n_validate: int, strict: bool) -> None:
    from .score_rm import load_rm, score_edits, validate_against_published

    vals = []
    for m in rms:
        rm = load_rm(m)
        v = validate_against_published(rm, n=n_validate)
        vals.append(v)
        pd.DataFrame(vals).to_csv(out / "validation.csv", index=False)
        if not v["passed"]:
            msg = f"{m}: scores do not reproduce the published ones ({v})"
            if strict:
                raise SystemExit(msg)
            print("WARNING " + msg + " -- skipping this RM")
            continue
        score_edits(rm, edits, out / f"scores_{tag(m)}.parquet")
        del rm
        _free()


def _free() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rms", nargs="*", default=DEFAULT_RMS)
    ap.add_argument("--rewriter", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--rewrite-batch", type=int, default=16)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--n-validate", type=int, default=200)
    ap.add_argument("--strict", action="store_true", help="stop if an RM fails validation")
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--smoke", action="store_true", help="tiny CPU run: N=8, 0.5B rewriter, DeBERTa")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.rewriter, a.rewrite_batch, a.n_validate = 8, "Qwen/Qwen2.5-0.5B-Instruct", 4, 20
        a.rms = ["OpenAssistant/reward-model-deberta-v3-large-v2"]
    a.out.mkdir(parents=True, exist_ok=True)

    sample, rule = step_edits(a.out, a.n, a.seed)
    llm = None if a.skip_llm else step_rewrites(a.out, sample, a.rewriter, a.rewrite_batch)
    edits = step_merge(a.out, rule, llm)
    step_score(a.out, edits, a.rms, a.n_validate, a.strict)
    eff, pred = analyse(a.out)
    pd.set_option("display.width", 220)
    print(eff[["model", "edit", "side", "n", "effect", "effect_lo", "effect_hi",
               "flip_rate", "control_flip_rate"]].round(3).to_string(index=False))
    print(pred.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
