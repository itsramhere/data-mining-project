"""Cross-model analysis: which blind spots are systemic and which are model-specific?

1. Mine subset-adjusted slices for every usable model (data/inventory.csv).
2. Pool the significant slices of all models into one candidate set.
3. Evaluate every candidate slice on every model's holdout split
   (excess error over the subset baseline + one-sided z-test, BH over the whole matrix).
   The split and quantile cut points depend only on the pairs, so they are identical
   for all models and slices are directly comparable.
4. Near-duplicate slices (holdout covers with Jaccard >= 0.5) are grouped into
   "blind-spot families"; each family is represented by its most widely failed slice.
5. Transactions = for each model, the set of families it significantly fails.
   FP-Growth over these transactions gives frequent family-sets ("systemic blind spots").

    python -m rmslices.crossmodel               # all usable models
    python -m rmslices.crossmodel --limit 10    # quick try
Outputs in results/crossmodel/.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import DATA_DIR, KEY, build_pairs
from .mining import RESULTS_DIR, bh, load_features, mine_model, stratified_split

OUT = RESULTS_DIR / "crossmodel"


def usable_models(include_ref_free: bool = False) -> list[str]:
    inv = pd.read_csv(DATA_DIR / "inventory.csv")
    inv = inv[inv["usable"]]
    if not include_ref_free:
        inv = inv[~inv["ref_free"]]
    return inv["model"].tolist()


def evaluate_matrix(feats: pd.DataFrame, pairs: pd.DataFrame, rules: dict[str, tuple],
                    seed: int = 0) -> pd.DataFrame:
    disc = stratified_split(feats, seed)
    Xh = feats[~disc].reset_index(drop=True)
    masks = {name: np.logical_and.reduce([c.mask(Xh) for c in r]) for name, r in rules.items()}
    rows = []
    for m, lab in pairs.groupby("model"):
        y = feats[KEY].merge(lab[KEY + ["error"]], on=KEY, how="left", validate="one_to_one")["error"].to_numpy(float)
        yd, yh = y[disc], y[~disc]
        rate = pd.Series(yd).groupby(feats.loc[disc, "subset"].values).mean()
        ph = Xh["subset"].map(rate).to_numpy()
        for name, mk in masks.items():
            n = int(mk.sum())
            exp, var = ph[mk].sum(), (ph[mk] * (1 - ph[mk])).sum()
            obs = yh[mk].sum()
            z = (obs - exp) / np.sqrt(max(var, 1e-9))
            rows.append({"model": m, "slice": name, "n_hold": n, "base_acc": 1 - y.mean(),
                         "excess_pts": 100 * (obs - exp) / max(n, 1), "p": float(norm.sf(z))})
    mat = pd.DataFrame(rows)
    mat["q_bh"] = bh(mat["p"].to_numpy())
    mat["fails"] = (mat["q_bh"] < 0.05) & (mat["excess_pts"] > 0)
    return mat


def slice_families(feats: pd.DataFrame, rules: dict[str, tuple], prev: pd.Series,
                   min_jaccard: float = 0.5, seed: int = 0) -> dict[str, str]:
    """Map each slice to a family representative (greedy, in order of prevalence)."""
    disc = stratified_split(feats, seed)
    Xh = feats[~disc].reset_index(drop=True)
    masks = {n: np.logical_and.reduce([c.mask(Xh) for c in r]) for n, r in rules.items()}
    reps: list[str] = []
    family: dict[str, str] = {}
    for name in prev.sort_values(ascending=False).index:
        m = masks[name]
        for rep in reps:
            r = masks[rep]
            if (m & r).sum() / max((m | r).sum(), 1) >= min_jaccard:
                family[name] = rep
                break
        else:
            reps.append(name)
            family[name] = name
    return family


def frequent_slice_sets(mat: pd.DataFrame, min_support: float = 0.2, max_len: int = 4) -> pd.DataFrame:
    from mlxtend.frequent_patterns import fpgrowth

    onehot = mat.pivot_table(index="model", columns="family", values="fails", aggfunc="any").fillna(False)
    onehot = onehot.loc[:, onehot.any()]
    if onehot.empty:
        return pd.DataFrame()
    fi = fpgrowth(onehot.astype(bool), min_support=min_support, use_colnames=True, max_len=max_len)
    fi["size"] = fi["itemsets"].apply(len)
    fi["itemsets"] = fi["itemsets"].apply(lambda s: " || ".join(sorted(s)))
    return fi.sort_values(["size", "support"], ascending=[False, False])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--include-ref-free", action="store_true")
    ap.add_argument("--min-support", type=float, default=0.2, help="FP-Growth support (fraction of models)")
    args = ap.parse_args()

    models = usable_models(args.include_ref_free)[: args.limit]
    feats = load_features(True)
    pairs = build_pairs(models)
    OUT.mkdir(parents=True, exist_ok=True)

    per_model, rules = [], {}
    for m, lab in pairs.groupby("model"):
        res = mine_model(feats, lab, quality="adjusted")
        n_sig = 0
        if len(res):
            sig = res[res["q_bh"] < 0.05]
            n_sig = len(sig)
            for _, r in sig.iterrows():
                rules.setdefault(r["slice"], r["_rule"])
        per_model.append({"model": m, "base_acc": 1 - lab["error"].mean(), "n_sig_slices": n_sig})
        print(f"{m:60s} acc={1 - lab['error'].mean():.3f}  significant slices={n_sig}")
    pm = pd.DataFrame(per_model)
    pm.to_csv(OUT / "per_model.csv", index=False)
    print(f"\n{len(rules)} distinct significant slices pooled from {len(pm)} models")
    if not rules:
        return

    mat = evaluate_matrix(feats, pairs, rules)
    prev = (mat.groupby("slice")
              .agg(models_failing=("fails", "sum"), frac_models=("fails", "mean"),
                   mean_excess_pts=("excess_pts", "mean"), n_hold=("n_hold", "first"))
              .sort_values("models_failing", ascending=False))
    fam = slice_families(feats, rules, prev["models_failing"])
    prev["family"] = prev.index.map(fam)
    prev.to_csv(OUT / "slice_prevalence.csv")
    mat["family"] = mat["slice"].map(fam)
    mat.to_csv(OUT / "matrix.csv", index=False)
    families = (mat.groupby(["family", "model"])["fails"].any().groupby("family")
                .agg(models_failing="sum", frac_models="mean")
                .join(prev.groupby("family").size().rename("n_member_slices"))
                .join(prev.loc[prev.index.isin(fam.values()), ["mean_excess_pts", "n_hold"]])
                .sort_values("models_failing", ascending=False))
    families.to_csv(OUT / "families.csv")
    fi = frequent_slice_sets(mat, args.min_support)
    fi.to_csv(OUT / "frequent_slice_sets.csv", index=False)

    acc_bins = pd.cut(pm["base_acc"], [0, 0.7, 0.8, 0.9, 1.0])
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print("\nsignificant slices per model, by base accuracy:")
    print(pm.groupby(acc_bins, observed=True)["n_sig_slices"].agg(["count", "mean", "median"]).round(2).to_string())
    print(f"\n{len(families)} blind-spot families from {len(prev)} slices; most widespread:")
    print(families.head(12).round(3).to_string())
    if len(fi):
        print("\nlargest frequent slice-sets (FP-Growth):")
        print(fi.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
