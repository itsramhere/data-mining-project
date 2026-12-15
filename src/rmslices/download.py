"""Download every per-pair results file in reward-bench-results/eval-set-scores and build
an inventory of usable models (data/inventory.csv).

A model is usable if its per-pair results join to all filtered RewardBench pairs and the
recomputed per-subset accuracy equals the official eval-set number. Classifier RMs also
store numeric scores (margins); generative judges store only 0/1 results; DPO files have
no id column and are aligned by order (see data._ids_from_reference_order).
Debug checkpoints (paths under net/nfs..., my_model/) are skipped.

    python -m rmslices.download            # all files (~1 GB, into data/hf/)
    python -m rmslices.download --limit 5  # quick try
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .data import DATA_DIR, KEY, RESULTS_REPO, load_bench, load_model_results, load_official_subset_acc

PREFIX = "eval-set-scores/"
SKIP = ("eval-set-scores/net/", "eval-set-scores/my_model/")


def list_score_files() -> list[str]:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(RESULTS_REPO, repo_type="dataset")
    return sorted(f for f in files if f.startswith(PREFIX) and f.endswith(".json") and not f.startswith(SKIP))


def _fetch(path: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(RESULTS_REPO, path, repo_type="dataset", local_dir=DATA_DIR / "hf")


def _check(model: str, bench: pd.DataFrame) -> dict:
    row = {"model": model, "ref_free": model.endswith("_ref_free")}
    try:
        r = load_model_results(model)
        j = bench[KEY].merge(r, on=KEY, how="inner", validate="one_to_one")
        if len(j) != len(bench):
            raise ValueError(f"joined {len(j)}/{len(bench)}")
        mine = j.groupby("subset")["correct"].mean()
        try:
            off = load_official_subset_acc(model)
            max_diff = max(abs(mine[s] - off[s]) for s in mine.index if s in off)
        except Exception:  # official file missing
            max_diff = float("nan")
        row.update(has_scores="margin" in r, accuracy=j["correct"].mean(),
                   max_diff_vs_official=max_diff, usable=bool(max_diff <= 1e-9), reason="")
        if not row["usable"]:
            row["reason"] = "no official file" if pd.isna(max_diff) else "accuracy mismatch"
    except Exception as e:  # noqa: BLE001
        row.update(usable=False, reason=str(e)[:120])
    return row


def inventory(paths: list[str]) -> pd.DataFrame:
    bench = load_bench()
    return pd.DataFrame([_check(p[len(PREFIX):-5], bench) for p in paths])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    paths = list_score_files()[: args.limit]
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(_fetch, paths))
    inv = inventory(paths)
    out = DATA_DIR / "inventory.csv"
    inv.to_csv(out, index=False)
    print(inv.groupby(["usable", "has_scores"], dropna=False).size().to_string())
    bad = inv[~inv["usable"]]
    if len(bad):
        print("not usable:\n" + bad[["model", "reason"]].to_string(index=False))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
