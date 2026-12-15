"""Load RewardBench pairs and per-pair reward-model results, joined on (id, subset).

Sources (public, Hugging Face):
  - allenai/reward-bench, split "filtered": prompt / chosen / rejected / subset / id
  - allenai/reward-bench-results:
      eval-set-scores/<org>/<model>.json  per-pair results (and scores for classifier RMs)
      eval-set/<org>/<model>.json         official per-subset accuracies (ground truth for checks)

Note: `id` alone is not unique in the filtered split; (id, subset) is.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_REPO = "allenai/reward-bench-results"
BENCH_REPO = "allenai/reward-bench"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
KEY = ["id", "subset"]

# Default set: classifier RMs of different sizes/families that store numeric scores.
DEFAULT_MODELS = [
    "OpenAssistant/reward-model-deberta-v3-large-v2",
    "weqweasdas/RM-Gemma-2B",
    "Ray2333/GRM-Gemma-2B-rewardmodel-ft",
    "internlm/internlm2-7b-reward",
    "sfairXC/FsfairX-LLaMA3-RM-v0.1",
    "Skywork/Skywork-Reward-Llama-3.1-8B",
]


def _download(path_in_repo: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(RESULTS_REPO, path_in_repo, repo_type="dataset", local_dir=DATA_DIR / "hf")
    )


def load_bench(split: str = "filtered") -> pd.DataFrame:
    """RewardBench pairs, one row per (id, subset)."""
    cache = DATA_DIR / f"reward_bench_{split}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from datasets import load_dataset

    df = load_dataset(BENCH_REPO, split=split).to_pandas()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df


def _scalar(x):
    """Scores are stored as floats or 1-element lists depending on the model."""
    if isinstance(x, (list, tuple)):
        return float(x[0]) if len(x) else np.nan
    return np.nan if x is None else float(x)


def load_model_results(model: str) -> pd.DataFrame:
    """Per-pair results for one model: id, subset, correct (0/1), score_chosen, score_rejected, margin."""
    d = json.loads(_download(f"eval-set-scores/{model}.json").read_text())
    out = pd.DataFrame({"id": d["id"], "subset": d["subset"], "correct": d["results"]})
    if "scores_chosen" in d:
        out["score_chosen"] = [_scalar(v) for v in d["scores_chosen"]]
        out["score_rejected"] = [_scalar(v) for v in d["scores_rejected"]]
        out["margin"] = out["score_chosen"] - out["score_rejected"]
    out["correct"] = out["correct"].astype(int)
    out["error"] = 1 - out["correct"]
    out["model"] = model
    if out.duplicated(KEY).any():
        raise ValueError(f"{model}: duplicate (id, subset) keys in results file")
    return out


def load_official_subset_acc(model: str) -> dict[str, float]:
    d = json.loads(_download(f"eval-set/{model}.json").read_text())
    return {k: v for k, v in d.items() if isinstance(v, float)}


def build_pairs(models: list[str], split: str = "filtered") -> pd.DataFrame:
    """Long table: one row per (pair, model) with text + label columns."""
    bench = load_bench(split)
    frames = []
    for m in models:
        r = load_model_results(m)
        j = bench.merge(r, on=KEY, how="inner", validate="one_to_one")
        if len(j) != len(bench):
            raise ValueError(f"{m}: joined {len(j)} of {len(bench)} pairs")
        frames.append(j)
    return pd.concat(frames, ignore_index=True)


def check_against_official(pairs: pd.DataFrame, tol: float = 1e-9) -> pd.DataFrame:
    """Recompute per-subset accuracy and compare with the official eval-set numbers."""
    rows = []
    for m, g in pairs.groupby("model"):
        off = load_official_subset_acc(m)
        mine = g.groupby("subset")["correct"].mean()
        for sub, acc in mine.items():
            rows.append({"model": m, "subset": sub, "ours": acc, "official": off.get(sub, np.nan)})
    res = pd.DataFrame(rows)
    res["abs_diff"] = (res["ours"] - res["official"]).abs()
    res["match"] = res["abs_diff"] <= tol
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Download RewardBench + per-pair RM results and verify the join.")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--out", default=str(DATA_DIR / "pairs.parquet"))
    args = ap.parse_args()

    pairs = build_pairs(args.models)
    pairs.to_parquet(args.out)
    chk = check_against_official(pairs)
    print(f"pairs: {pairs['id'].nunique()} unique ids x {pairs['model'].nunique()} models -> {len(pairs)} rows")
    print(chk.groupby("model")[["match", "abs_diff"]].agg({"match": "mean", "abs_diff": "max"}).to_string())
    print("overall accuracy:\n" + pairs.groupby("model")["correct"].mean().round(4).to_string())
    if not chk["match"].all():
        raise SystemExit("MISMATCH against official per-subset accuracy")
    print(f"OK: all per-subset accuracies match official numbers. Saved {args.out}")


if __name__ == "__main__":
    main()
