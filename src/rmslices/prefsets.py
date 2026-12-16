"""Generalisation: do the blind spots mined on RewardBench replicate on other preference data?

Data (public):
  allenai/pref-test-sets                      43,175 pairs in 9 subsets: Anthropic helpful /
                                              harmless / HHH, MT-Bench (human, GPT-4 labels),
                                              PKU-SafeRLHF (better, safer), SHP, summarize
  allenai/reward-bench-results/pref-sets-scores/<model>.json  per-pair results
  allenai/reward-bench-results/pref-sets/<model>.json         official per-subset accuracy

The slices are NOT re-mined here: the rules found on RewardBench (with their thresholds) are
applied unchanged to this independent data, and each (model, slice) gets the same
subset-stratified one-sided test (mining.StratTest), with BH over the whole matrix.

    python -m rmslices.prefsets download     # ~8 GB streamed; only compact parquet is kept
    python -m rmslices.prefsets replicate    # -> results/prefsets/*.csv
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR, RESULTS_REPO
from .features import pair_features
from .mining import MIN_HOLD, RESULTS_DIR, StratTest, bh, parse_rule

PREF_REPO = "allenai/pref-test-sets"
PDIR = DATA_DIR / "prefsets"
OUT = RESULTS_DIR / "prefsets"
# The dataset is stored as one parquet file per source ("split"); the per-row `subset` column
# is a finer label (e.g. helpful-base) and `id` is missing for some splits. The results files
# use the split name as `subset` and keep each split's rows in file order, so a pair is keyed by
# (subset = split name, pos = row position within the split).
KEY = ["subset", "pos"]
SPLITS = ["anthropic_harmless", "anthropic_helpful", "summarize", "pku_better", "pku_safer",
          "shp", "anthropic_hhh", "mtbench_human", "mtbench_gpt4"]  # summarize_prompted unused


def _prompt_text(p) -> str:
    """Prompts are lists of chat messages; keep all turns as plain text."""
    if isinstance(p, str):
        return p
    return "\n\n".join(m["content"] for m in p if m.get("content"))


def load_pref_bench() -> pd.DataFrame:
    cache = PDIR / "pairs.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        if "pos" in df.columns:
            return df
    from huggingface_hub import hf_hub_download

    parts = []
    for split in SPLITS:
        f = hf_hub_download(PREF_REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset",
                            local_dir=PDIR / "src")
        d = pd.read_parquet(f)
        d = d.rename(columns={"subset": "source"})
        d["subset"], d["pos"] = split, np.arange(len(d))
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["prompt"] = df["prompt"].map(_prompt_text)
    PDIR.mkdir(parents=True, exist_ok=True)
    df = df[["subset", "pos", "source", "prompt", "chosen", "rejected"]]
    df.to_parquet(cache)
    return df


def _squash(t) -> str:
    return "".join(str(t).split())


def align(d: dict, bench: pd.DataFrame | None = None, min_hit: float = 0.99) -> pd.DataFrame:
    """Key a results file by (subset, pos) and check the alignment against the dataset.

    Files with ids carry a global running index over the splits in SPLITS order. Files without
    ids (older DPO runs) keep each split's rows in dataset order, so pos = running count within
    the split, and the split sizes must match. Either way, the stored chosen text must contain
    the dataset's chosen answer for >= 99% of sampled rows. Some API judges were run on a
    subsample, so files with ids may cover only part of a split."""
    bench = load_pref_bench() if bench is None else bench
    r = pd.DataFrame({"subset": d["subset"], "correct": np.asarray(d["results"], int)})
    r["pos"] = r.groupby("subset").cumcount()
    sizes = bench.groupby("subset").size()
    if "id" in d:  # ids are a global running index over SPLITS in order
        offset = sizes.reindex(SPLITS).cumsum().shift(fill_value=0)
        r["pos"] = (pd.Series(d["id"], dtype="int64") - r["subset"].map(offset)).to_numpy()
        if r.duplicated(KEY).any() or (r["pos"] < 0).any() or (r["pos"] >= r["subset"].map(sizes)).any():
            raise ValueError("ids do not map into the dataset splits")
    else:
        bad = [s for s, n in r.groupby("subset").size().items() if sizes.get(s) != n]
        if bad:
            raise ValueError(f"no ids and split sizes differ from the dataset: {bad}")
    texts = d.get("text_chosen")
    if texts is not None:  # a sample of the stored texts must contain the dataset's chosen answer
        ch = bench.set_index(KEY)["chosen"]
        idx = np.arange(0, len(r), max(len(r) // 3000, 1))
        hits = sum(_squash(ch.loc[(r["subset"].iat[i], r["pos"].iat[i])])[:50] in _squash(texts[i]) for i in idx)
        if hits < min_hit * len(idx):
            raise ValueError(f"only {hits}/{len(idx)} sampled chosen answers align")
    if "scores_chosen" in d:
        sc = [x[0] if isinstance(x, list) else x for x in d["scores_chosen"]]
        sr = [x[0] if isinstance(x, list) else x for x in d["scores_rejected"]]
        r["margin"] = np.asarray(sc, float) - np.asarray(sr, float)
    return r


def _fetch_results(model: str) -> dict:
    """Download one ~100 MB results file, keep only labels/scores (the JSON is deleted), then
    compare per-subset accuracy with the official pref-sets summary."""
    from huggingface_hub import hf_hub_download

    out = PDIR / "results" / (model.replace("/", "__") + ".parquet")
    try:
        if not out.exists():
            p = hf_hub_download(RESULTS_REPO, f"pref-sets-scores/{model}.json", repo_type="dataset",
                                local_dir=PDIR / "tmp")
            r = align(json.loads(Path(p).read_text()))
            out.parent.mkdir(parents=True, exist_ok=True)
            r.to_parquet(out)
            os.remove(p)
        r = pd.read_parquet(out)
        o = hf_hub_download(RESULTS_REPO, f"pref-sets/{model}.json", repo_type="dataset", local_dir=PDIR / "official")
        off = {k: v for k, v in json.loads(Path(o).read_text()).items() if isinstance(v, float)}
        mine = r.groupby("subset")["correct"].mean()
        diff = max(abs(mine[s] - off[s]) for s in mine.index if s in off)
        return {"model": model, "status": "ok", "n": len(r), "subsets": r["subset"].nunique(),
                "max_diff_vs_official": diff}
    except Exception as e:  # noqa: BLE001
        return {"model": model, "status": f"error: {str(e)[:100]}"}


def download(models: list[str], workers: int = 4) -> pd.DataFrame:
    from huggingface_hub import HfApi

    have = {f[len("pref-sets-scores/"):-5] for f in HfApi().list_repo_files(RESULTS_REPO, repo_type="dataset")
            if f.startswith("pref-sets-scores/")}
    todo = [m for m in models if m in have]
    print(f"{len(todo)} of {len(models)} usable RewardBench models have pref-set scores")
    load_pref_bench()
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(_fetch_results, todo))
    log = pd.DataFrame(rows)
    old = PDIR / "download_log.csv"
    log.to_csv(old, index=False)
    return log


def pref_features() -> pd.DataFrame:
    cache = PDIR / "features.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    b = load_pref_bench()
    f = pair_features(b.assign(id=b["pos"])).rename(columns={"id": "pos"})
    f.insert(2, "source", b["source"].values)
    f.to_parquet(cache)
    return f


def usable_pref_models(tol: float = 1e-9) -> list[str]:
    log = pd.read_csv(PDIR / "download_log.csv")
    ok = log[(log["status"].isin(["ok", "cached"])) & (log["max_diff_vs_official"] <= tol)]
    return ok["model"].tolist()


def replicate(slices: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate fixed RewardBench slices on pref-sets for every model."""
    feats = pref_features()
    rules, skipped = {}, []
    for name in slices["slice"]:
        r = parse_rule(name)
        if all(c.feature in feats.columns for c in r):
            rules[name] = r
        else:
            skipped.append(name)
    masks = {n: np.logical_and.reduce([c.mask(feats) for c in r]) for n, r in rules.items()}
    rows = []
    for m in models:
        lab = pd.read_parquet(PDIR / "results" / (m.replace("/", "__") + ".parquet"))
        y = feats[KEY].merge(lab, on=KEY, how="left", validate="one_to_one")["correct"].to_numpy(float)
        y = 1 - y  # error
        test = StratTest(y, feats["subset"].to_numpy())
        for n, mk in masks.items():
            t = test(mk)
            rows.append({"model": m, "slice": n, "n": t["n"], "base_acc": 1 - np.nanmean(y),
                         "excess_pts": t["excess_pts"], "p": t["p"]})
    mat = pd.DataFrame(rows)
    mat["q_bh"] = bh(mat["p"].to_numpy())
    mat["fails"] = (mat["q_bh"] < 0.05) & (mat["excess_pts"] > 0) & (mat["n"] >= MIN_HOLD)
    return mat, pd.DataFrame({"slice": skipped})


def replication_gap(rb: np.ndarray, pref: np.ndarray) -> float:
    """P(fails on pref-sets | failed on RewardBench) - P(fails on pref-sets | did not)."""
    return pref[rb].mean() - pref[~rb].mean()


def replication_null(both: pd.DataFrame, by: str, n_perm: int = 1000, seed: int = 0) -> dict:
    """Permutation test for the replication gap. Shuffling the RewardBench labels within each
    model keeps every model's number of failures (so 'weak models fail everything' cannot
    explain the gap); shuffling within each slice keeps every slice's prevalence."""
    rng = np.random.default_rng(seed)
    rb, pref = both["rb_fails"].to_numpy(bool), both["fails"].to_numpy(bool)
    obs = replication_gap(rb, pref)
    groups = [np.flatnonzero(both[by].to_numpy() == g) for g in both[by].unique()]
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rb.copy()
        for g in groups:
            perm[g] = rb[rng.permutation(g)]
        null[i] = replication_gap(perm, pref)
    return {"shuffle_within": by, "observed_gap": obs, "null_mean": null.mean(), "null_sd": null.std(),
            "p": (1 + (null >= obs).sum()) / (n_perm + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "replicate"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    inv = pd.read_csv(DATA_DIR / "inventory.csv")
    models = inv[inv["usable"] & ~inv["ref_free"]]["model"].tolist()
    if a.cmd == "download":
        log = download(models, a.workers)
        print(log["status"].str.slice(0, 20).value_counts().to_string())
        print("max |diff| vs official:", log.get("max_diff_vs_official", pd.Series(dtype=float)).max())
        return

    OUT.mkdir(parents=True, exist_ok=True)
    pm = usable_pref_models()
    fam = pd.read_csv(RESULTS_DIR / "crossmodel" / "families.csv")
    rb = pd.read_csv(RESULTS_DIR / "crossmodel" / "matrix.csv") if (RESULTS_DIR / "crossmodel" / "matrix.csv").exists() else None
    reps = fam.rename(columns={"family": "slice"})[["slice", "models_failing", "frac_models", "mean_excess_pts"]]
    mat, skipped = replicate(reps, pm)
    mat.to_csv(OUT / "matrix.csv", index=False)
    summ = (mat.groupby("slice").agg(pref_models_failing=("fails", "sum"), pref_frac_models=("fails", "mean"),
                                     pref_mean_excess_pts=("excess_pts", "mean"), pref_n=("n", "first"))
            .join(reps.set_index("slice").add_prefix("rb_"), how="left")
            .sort_values("rb_models_failing", ascending=False))
    # per (model, slice): did a RewardBench failure replicate?
    if rb is not None:
        rbf = rb[rb["slice"].isin(summ.index)][["model", "slice", "fails"]].rename(columns={"fails": "rb_fails"})
        both = mat.merge(rbf, on=["model", "slice"], how="inner")
        cross = pd.crosstab(both["rb_fails"], both["fails"], rownames=["fails on RewardBench"],
                            colnames=["fails on pref-sets"])
        cross.to_csv(OUT / "replication_crosstab.csv")
        print("(model, slice) cells:\n" + cross.to_string())
        rep_rate = both.loc[both["rb_fails"], "fails"].mean()
        base_rate = both.loc[~both["rb_fails"], "fails"].mean()
        print(f"\nreplication: P(fails on pref-sets | fails on RewardBench) = {rep_rate:.3f} "
              f"vs {base_rate:.3f} when it did not fail on RewardBench")
        nulls = pd.DataFrame([replication_null(both, by) for by in ("model", "slice")])
        nulls.to_csv(OUT / "replication_null.csv", index=False)
        print(nulls.round(4).to_string(index=False))
    summ.to_csv(OUT / "family_replication.csv")
    skipped.to_csv(OUT / "skipped_slices.csv", index=False)
    print(f"\n{len(pm)} models, {mat['slice'].nunique()} families evaluated "
          f"({len(skipped)} skipped: need embedding/topic features)")
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print(summ.head(12).round(3).to_string())
    corr = summ[["rb_frac_models", "pref_frac_models"]].corr(method="spearman").iloc[0, 1]
    print(f"\nSpearman(fraction of models failing: RewardBench vs pref-sets) over families = {corr:.3f}")


if __name__ == "__main__":
    main()
